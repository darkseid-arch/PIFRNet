"""Spatial coordinate, exact relative-position and multiscale attention."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class SCAM(nn.Module):
    """Axis aggregation followed by the additive coordinate gate in Eqs. 1-7."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(8, channels // reduction)
        def branch():
            return nn.Sequential(nn.Conv2d(channels, channels, 1), nn.Conv2d(channels, hidden, 1),
                                 nn.BatchNorm2d(hidden), nn.SiLU(), nn.Conv2d(hidden, channels, 1))
        self.horizontal, self.vertical = branch(), branch()

    def forward(self, x):
        gx = self.horizontal(x.mean(dim=3, keepdim=True))
        gy = self.vertical(x.mean(dim=2, keepdim=True))
        return x * (gx + gy).sigmoid()


class PSSAM(nn.Module):
    """All-pairs attention with Q/K/V relative vectors, without an NxNxC tensor.

    Pair-dependent projections are expanded algebraically. Query chunking and
    optional activation checkpointing preserve the full global receptive field.
    """
    def __init__(self, channels, heads=4, capacity=256, query_chunk=128, checkpoint_attention=True):
        super().__init__()
        if channels % heads or query_chunk < 1 or capacity < 1:
            raise ValueError("Invalid PSSAM channel/head count, chunk size or relative capacity")
        self.channels, self.heads = channels, heads
        self.capacity, self.query_chunk = capacity, query_chunk
        self.checkpoint_attention = checkpoint_attention
        self.q, self.k, self.v = [nn.Linear(channels, channels) for _ in range(3)]
        self.relative_q = nn.Parameter(torch.empty(capacity+1, channels))
        self.relative_k = nn.Parameter(torch.empty(capacity+1, channels))
        self.relative_v = nn.Parameter(torch.empty(capacity+1, channels))
        for table in (self.relative_q, self.relative_k, self.relative_v):
            nn.init.normal_(table, std=.02)

    def _heads(self, x):
        return x.reshape(x.shape[0], x.shape[1], self.heads, self.channels//self.heads).permute(0, 2, 1, 3)

    def _chunk(self, q, k, v, rq, rk, rv, distance):
        batch, heads, nq, dim = q.shape
        nk, buckets = k.shape[-2], rq.shape[-2]
        index = distance[None, None].expand(batch, heads, nq, nk)
        logits = q @ k.transpose(-1, -2)
        logits = logits + (q @ rk.transpose(-1, -2)).gather(-1, index)
        # k @ rq^T is indexed by key and distance, then gathered for each query.
        key_relative = (k @ rq.transpose(-1, -2)).transpose(-1, -2)
        logits = logits + key_relative.gather(2, index)
        pair_constant = (rq * rk).sum(-1)
        logits = logits + pair_constant[:, :, None, :].expand(batch, heads, nq, buckets).gather(-1, index)
        weights = (logits / math.sqrt(dim)).softmax(-1)
        relative_mass = weights.new_zeros(batch, heads, nq, buckets).scatter_add(-1, index, weights)
        return weights @ v + relative_mass @ rv

    def forward(self, x):
        batch, channels, height, width = x.shape
        threshold = round(width + height/5)
        if threshold > self.capacity:
            raise ValueError(f"Relative threshold {threshold} exceeds capacity {self.capacity}; increase model.relative_capacity")
        tokens = x.flatten(2).transpose(1, 2)
        q, k, v = [self._heads(layer(tokens)) for layer in (self.q, self.k, self.v)]
        projected = []
        for table, layer in ((self.relative_q, self.q), (self.relative_k, self.k), (self.relative_v, self.v)):
            value = F.linear(table[:threshold+1], layer.weight).unsqueeze(0)
            projected.append(self._heads(value))
        rq, rk, rv = projected
        yy, xx = torch.meshgrid(torch.arange(height, device=x.device), torch.arange(width, device=x.device), indexing="ij")
        positions = torch.stack((yy.flatten(), xx.flatten()), dim=1)
        outputs = []
        for start in range(0, height*width, self.query_chunk):
            stop = min(start+self.query_chunk, height*width)
            distance = (positions[start:stop, None] - positions[None]).abs().sum(-1).clamp_max(threshold)
            arguments = (q[:, :, start:stop], k, v, rq, rk, rv, distance)
            if self.training and self.checkpoint_attention and torch.is_grad_enabled():
                outputs.append(checkpoint(self._chunk, *arguments, use_reentrant=False))
            else:
                outputs.append(self._chunk(*arguments))
        return torch.cat(outputs, dim=2).transpose(1, 2).reshape(batch, height, width, channels).permute(0, 3, 1, 2)


class MSAM(nn.Module):
    """High-resolution queries attend to 4x4 and 2x2 nonoverlapping key/value patches."""
    def __init__(self, channels, window=8):
        super().__init__()
        if channels % 2 or window < 4 or window % 4:
            raise ValueError("MSAM requires even channels and a window divisible by four")
        self.channels, self.window = channels, window
        self.position = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.key_values = nn.ModuleList([nn.Conv2d(channels, channels, factor, factor) for factor in (4, 2)])
        self.output = nn.Conv2d(channels, channels, 1)

    def forward(self, spatial, guidance):
        x = spatial + guidance
        x = x + self.position(x)
        batch, channels, height, width = x.shape
        win = self.window
        ph, pw = (-height) % win, (-width) % win
        padded = F.pad(x, (0, pw, 0, ph))
        nh, nw = padded.shape[-2]//win, padded.shape[-1]//win
        tiles = padded.reshape(batch, channels, nh, win, nw, win).permute(0, 2, 4, 1, 3, 5).reshape(-1, channels, win, win)
        valid = F.pad(x.new_ones(batch, 1, height, width), (0, pw, 0, ph))
        valid = valid.reshape(batch, 1, nh, win, nw, win).permute(0, 2, 4, 1, 3, 5).reshape(-1, 1, win, win)
        queries = tiles.flatten(2).transpose(1, 2).chunk(2, dim=-1)
        results = []
        for query, layer, factor in zip(queries, self.key_values, (4, 2)):
            key, value = layer(tiles).flatten(2).transpose(1, 2).chunk(2, dim=-1)
            key_valid = F.avg_pool2d(valid, factor, factor).flatten(1) > 0
            logits = (query @ key.transpose(-1, -2)) / math.sqrt(channels//2)
            logits = logits.masked_fill(~key_valid[:, None], torch.finfo(logits.dtype).min)
            results.append(logits.softmax(-1) @ value)
        result = torch.cat(results, dim=-1).transpose(1, 2).reshape(batch, nh, nw, channels, win, win)
        result = result.permute(0, 3, 1, 4, 2, 5).reshape(batch, channels, nh*win, nw*win)
        return x + self.output(result[:, :, :height, :width])
