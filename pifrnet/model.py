"""Hybrid ResNet/PVTv2 encoder and position-guided saliency reconstruction."""
from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .attention import MSAM, PSSAM, SCAM


@dataclass
class ModelConfig:
    cnn: str = "resnet101"
    pvt: str = "pvt_v2_b2"
    channels: int = 64
    pretrained_cnn: bool = False
    pretrained_pvt: bool = False
    attention_heads: int = 4
    query_chunk: int = 128
    relative_capacity: int = 256
    checkpoint_attention: bool = True
    msam_window: int = 8
    coordinate_reduction: int = 16
    reconstruction_kernel: int = 5
    use_scam: bool = True
    use_pssam: bool = True
    use_msam: bool = True
    use_frm: bool = True

    def __post_init__(self):
        if self.cnn not in {"resnet101", "resnet50", "tiny"} or self.pvt not in {"pvt_v2_b0", "pvt_v2_b1", "pvt_v2_b2", "pvt_v2_b3", "tiny"}:
            raise ValueError("Unsupported CNN or PVT encoder")
        if min(self.attention_heads, self.query_chunk, self.relative_capacity, self.coordinate_reduction) < 1:
            raise ValueError("Attention dimensions and reduction must be positive")
        if self.channels < 8 or self.channels % self.attention_heads or self.channels % 4:
            raise ValueError("channels must be a multiple of four and the attention head count")
        if self.msam_window < 4 or self.msam_window % 4:
            raise ValueError("msam_window must be divisible by four")
        if self.reconstruction_kernel < 1 or self.reconstruction_kernel % 2 != 1:
            raise ValueError("reconstruction_kernel must be a positive odd integer")
        if (self.cnn == "tiny" and self.pretrained_cnn) or (self.pvt == "tiny" and self.pretrained_pvt):
            raise ValueError("Tiny demonstration encoders have no pretrained weights")

    def to_dict(self):
        return asdict(self)


def group_norm(channels):
    groups = min(16, channels//4)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class Conv(nn.Sequential):
    def __init__(self, cin, cout, kernel=3, stride=1):
        super().__init__(nn.Conv2d(cin, cout, kernel, stride, kernel//2, bias=False), group_norm(cout), nn.SiLU())


class LocalEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.cnn == "tiny":
            self.channels = [16, 24, 32, 64, 96]
            self.stem = Conv(3, 16, stride=2)
            self.stages = nn.ModuleList([Conv(a, b, stride=2) for a, b in zip(self.channels[:-1], self.channels[1:])])
        else:
            from torchvision.models import resnet101, resnet50, ResNet101_Weights, ResNet50_Weights
            if config.cnn == "resnet101":
                net = resnet101(weights=ResNet101_Weights.IMAGENET1K_V1 if config.pretrained_cnn else None)
            else:
                net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if config.pretrained_cnn else None)
            self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
            self.stages = nn.ModuleList([nn.Sequential(net.maxpool, net.layer1), net.layer2, net.layer3, net.layer4])
            self.channels = [64, 256, 512, 1024, 2048]

    def train(self, mode=True):
        super().train(mode)
        for layer in self.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return self

    def forward(self, x):
        x = self.stem(x)
        features = [x]
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class GlobalEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        import timm
        options = {}
        name = config.pvt
        if name == "tiny":
            name = "pvt_v2_b0"
            options = dict(depths=(1, 1, 1, 1), embed_dims=(16, 32, 64, 96), num_heads=(1, 2, 4, 4),
                           mlp_ratios=(2, 2, 2, 2), sr_ratios=(4, 2, 1, 1))
        self.pvt = timm.create_model(name, pretrained=config.pretrained_pvt, features_only=True,
                                     out_indices=(0, 1, 2, 3), **options)
        # PVTv2 supplies four stages; a trainable shallow branch supplies the fifth.
        self.shallow = Conv(3, 16 if config.pvt == "tiny" else 64, stride=2)
        self.channels = [16 if config.pvt == "tiny" else 64] + self.pvt.feature_info.channels()

    def forward(self, x):
        return [self.shallow(x), *self.pvt(x)]


class FRM(nn.Module):
    """Content-predicted, channel-shared upsampling kernels, Eqs. 21-22."""
    def __init__(self, channels, kernel=5, scale=2):
        super().__init__()
        self.kernel, self.scale = kernel, scale
        hidden = max(8, channels//4)
        self.compressor = nn.Conv2d(channels, hidden, 1)
        self.encoder = nn.Conv2d(hidden, kernel*kernel*scale*scale, kernel, padding=kernel//2)

    def weights(self, x):
        return F.pixel_shuffle(self.encoder(self.compressor(x)), self.scale).softmax(dim=1)

    def forward(self, x, target_size=None):
        batch, channels, height, width = x.shape
        k, scale = self.kernel, self.scale
        weights = self.weights(x).reshape(batch, k*k, height, scale, width, scale).permute(0, 1, 3, 5, 2, 4)
        neighborhoods = F.unfold(x, k, padding=k//2).reshape(batch, channels, k*k, height, width)
        reconstructed = torch.einsum("bckhw,bkuvhw->bchuwv", neighborhoods, weights)
        reconstructed = reconstructed.reshape(batch, channels, height*scale, width*scale)
        if target_size is not None:
            if target_size[0] > reconstructed.shape[-2] or target_size[1] > reconstructed.shape[-1]:
                raise ValueError("FRM target size exceeds the content-aware reconstruction size")
            reconstructed = reconstructed[:, :, :target_size[0], :target_size[1]]
        return reconstructed


class PIFRNet(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config
        c = cfg.channels
        self.local = LocalEncoder(cfg)
        self.global_encoder = GlobalEncoder(cfg)
        self.local_project = nn.ModuleList([nn.Conv2d(ch, c, 1) for ch in self.local.channels])
        self.global_project = nn.ModuleList([nn.Conv2d(ch, c, 1) for ch in self.global_encoder.channels])
        self.fusion = nn.ModuleList([Conv(c, c) for _ in range(5)])
        self.coordinates = nn.ModuleList([SCAM(c, cfg.coordinate_reduction) for _ in range(4)])
        self.position = nn.ModuleList([PSSAM(c, cfg.attention_heads, cfg.relative_capacity, cfg.query_chunk,
                                           cfg.checkpoint_attention) for _ in range(2)])
        self.multiscale = nn.ModuleList([MSAM(c, cfg.msam_window) for _ in range(2)])
        self.reconstruct = nn.ModuleList([FRM(c, cfg.reconstruction_kernel) for _ in range(4)])
        self.decoder = nn.ModuleList([Conv(c, c) for _ in range(4)])
        self.initial_heads = nn.ModuleList([nn.Conv2d(c, 1, 1) for _ in range(4)])
        self.prediction_guidance = nn.Conv2d(4, c, 1)
        self.refine = Conv(3*c, c)
        self.final_head = nn.Conv2d(c, 1, 1)
        self.register_buffer("mean", torch.tensor([.485, .456, .406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([.229, .224, .225])[None, :, None, None])

    def _up(self, x, size, index):
        if self.config.use_frm:
            return self.reconstruct[index](x, size)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    def forward(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or min(image.shape[-2:]) < 32:
            raise ValueError("Expected Bx3xHxW input with H,W >= 32")
        x = (image-self.mean)/self.std
        local, global_features = self.local(x), self.global_encoder(x)
        fused = []
        for i, (left, right) in enumerate(zip(local, global_features)):
            left = self.local_project[i](left)
            right = self.global_project[i](right)
            right = F.interpolate(right, size=left.shape[-2:], mode="bilinear", align_corners=False)
            feature = left + right
            if i >= 2:
                feature = feature + F.adaptive_avg_pool2d(fused[i-2], feature.shape[-2:])
            fused.append(self.fusion[i](feature))
        spatial = []
        for i in range(4):
            feature = fused[i] + F.interpolate(fused[4], size=fused[i].shape[-2:], mode="bilinear", align_corners=False)
            spatial.append(self.coordinates[i](feature) if self.config.use_scam else feature)
        decoded, initial = {}, {}
        guide = None
        for stage in (3, 2, 1, 0):
            if guide is None:
                guide = F.interpolate(fused[4], size=spatial[stage].shape[-2:], mode="bilinear", align_corners=False)
            else:
                guide = self._up(guide, spatial[stage].shape[-2:], 2-stage)
            if stage in (3, 1):
                z = spatial[stage]+guide
                if self.config.use_pssam:
                    z = self.position[0 if stage == 3 else 1](z)
            else:
                z = self.multiscale[0 if stage == 2 else 1](spatial[stage], guide) if self.config.use_msam else spatial[stage]+guide
            guide = self.decoder[stage](z)
            decoded[stage] = guide
            initial[stage] = self.initial_heads[stage](guide)
        stage_size = spatial[0].shape[-2:]
        saliency_guidance = torch.cat([F.interpolate(initial[i], size=stage_size, mode="bilinear", align_corners=False).sigmoid()
                                      for i in range(4)], dim=1)
        reconstruction = self.refine(torch.cat((spatial[0], decoded[0], self.prediction_guidance(saliency_guidance)), dim=1))
        final = self.final_head(self._up(reconstruction, image.shape[-2:], 3))
        logits = [final] + [F.interpolate(initial[i], size=image.shape[-2:], mode="bilinear", align_corners=False) for i in range(4)]
        return {"logits": final, "stages": logits}
