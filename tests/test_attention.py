import copy
import math

import pytest
import torch
from torch.nn import functional as F

from pifrnet.attention import MSAM, PSSAM, SCAM
from pifrnet.model import FRM

torch.set_num_threads(2)


def explicit_pssam(module, x):
    """Independent NxNxC calculation used only on a six-pixel test image."""
    batch, channels, height, width = x.shape
    h, d = module.heads, channels//module.heads
    tokens = x.flatten(2).transpose(1, 2)
    yy, xx = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    coordinates = torch.stack((yy.flatten(), xx.flatten()), dim=1)
    index = (coordinates[:, None]-coordinates[None]).abs().sum(-1).clamp_max(round(width+height/5))
    q = module.q(tokens[:, :, None]+module.relative_q[index])
    k = module.k(tokens[:, None, :]+module.relative_k[index])
    v = module.v(tokens[:, None, :]+module.relative_v[index])
    def heads(z):
        return z.reshape(batch, height*width, height*width, h, d).permute(0, 3, 1, 2, 4)
    q, k, v = heads(q), heads(k), heads(v)
    weight = ((q*k).sum(-1)/math.sqrt(d)).softmax(-1)
    result = (weight[..., None]*v).sum(-2).permute(0, 2, 1, 3)
    return result.reshape(batch, height, width, channels).permute(0, 3, 1, 2)


def test_chunked_pssam_matches_explicit_pairwise_values_and_gradients():
    torch.manual_seed(7)
    fast = PSSAM(8, heads=2, capacity=16, query_chunk=2, checkpoint_attention=True).double()
    reference = copy.deepcopy(fast)
    x = torch.randn(2, 8, 2, 3, dtype=torch.float64, requires_grad=True)
    other = x.detach().clone().requires_grad_()
    actual, expected = fast(x), explicit_pssam(reference, other)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, other.grad, rtol=1e-9, atol=1e-9)
    for (name, param), (_, ref) in zip(fast.named_parameters(), reference.named_parameters()):
        torch.testing.assert_close(param.grad, ref.grad, rtol=1e-9, atol=1e-9, msg=name)


def test_pssam_capacity_has_explicit_error():
    with pytest.raises(ValueError, match="exceeds capacity"):
        PSSAM(8, heads=2, capacity=1)(torch.randn(1, 8, 2, 3))


@pytest.mark.parametrize("kernel", [3, 5])
def test_frm_reassembly_matches_direct_weighted_neighborhoods(kernel):
    torch.manual_seed(3)
    module = FRM(4, kernel=kernel).double()
    x = torch.randn(1, 4, 3, 4, dtype=torch.float64, requires_grad=True)
    weights = module.weights(x)
    torch.testing.assert_close(weights.sum(1), torch.ones(1, 6, 8, dtype=torch.float64))
    actual = module(x)
    padding = kernel//2
    padded = F.pad(x, (padding, padding, padding, padding))
    expected = torch.empty_like(actual)
    for row in range(6):
        for col in range(8):
            patch = padded[:, :, row//2:row//2+kernel, col//2:col//2+kernel].reshape(1, 4, kernel*kernel)
            expected[:, :, row, col] = (patch*weights[:, None, :, row, col]).sum(-1)
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert x.grad.abs().sum() > 0 and module.encoder.weight.grad.abs().sum() > 0


def test_scam_axis_weights_and_msam_padding_are_finite():
    x = torch.randn(2, 16, 7, 9, requires_grad=True)
    position = SCAM(16)(x)
    result = MSAM(16, window=8)(position, x*.5)
    assert result.shape == x.shape and torch.isfinite(result).all()
    result.square().mean().backward()
    assert torch.isfinite(x.grad).all()
