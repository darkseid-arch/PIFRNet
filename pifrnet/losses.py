"""Five-stage mean BCE + soft IoU supervision (paper Eqs. 23-25)."""
import torch
from torch import nn
from torch.nn import functional as F


def hybrid_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probabilities = logits.sigmoid()
    intersection = (probabilities*target).sum((1, 2, 3))
    union = (probabilities+target-probabilities*target).sum((1, 2, 3))
    iou = (1-(intersection+1e-6)/(union+1e-6)).mean()
    return bce+iou


class SaliencyLoss(nn.Module):
    def forward(self, output, target):
        if len(output["stages"]) != 5:
            raise ValueError("Expected five supervised predictions")
        if target.shape != output["logits"].shape or not torch.isfinite(target).all():
            raise ValueError("Target must match the final Bx1xHxW prediction and be finite")
        if target.min() < 0 or target.max() > 1:
            raise ValueError("Binary targets must be in [0,1]")
        stages = [hybrid_loss(logits, target) for logits in output["stages"]]
        return {"total": torch.stack(stages).mean(), "stages": stages}
