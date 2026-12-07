import pytest
import torch

from pifrnet import ModelConfig, PIFRNet
from pifrnet.losses import SaliencyLoss, hybrid_loss
from pifrnet.synthetic import make_scene

torch.set_num_threads(2)


@pytest.mark.parametrize("shape", [(64, 64), (65, 79)])
def test_five_predictions_and_complete_backward(shape):
    model = PIFRNet(ModelConfig(cnn="tiny", pvt="tiny", channels=16, attention_heads=2,
                                query_chunk=64, msam_window=4, reconstruction_kernel=3))
    x, target = make_scene(7, 64)
    x = torch.nn.functional.pad(x, (0, shape[1]-64, 0, shape[0]-64))
    target = torch.nn.functional.pad(target, (0, shape[1]-64, 0, shape[0]-64))
    output = model(x[None])
    assert len(output["stages"]) == 5
    assert all(y.shape == (1, 1, *shape) for y in output["stages"])
    loss = SaliencyLoss()(output, target[None])
    torch.testing.assert_close(loss["total"], torch.stack([hybrid_loss(z, target[None]) for z in output["stages"]]).mean())
    loss["total"].backward()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name


@pytest.mark.parametrize("foreground", [0., 1.])
def test_empty_or_full_target_remains_finite(foreground):
    logits = torch.randn(2, 1, 8, 8, requires_grad=True)
    loss = hybrid_loss(logits, torch.full_like(logits, foreground))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()


def test_invalid_model_settings_are_rejected():
    for options in ({"attention_heads": 0}, {"channels": 7}, {"msam_window": 6}, {"reconstruction_kernel": 4}):
        with pytest.raises(ValueError):
            ModelConfig(**options)
