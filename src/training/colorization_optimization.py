"""Loss, optimizer, and scheduler builders for RGB reconstruction."""

import torch
from torch import nn


class _RGBReconstructionLoss(nn.Module):
    def __init__(self, loss):
        super().__init__()
        self.loss = loss

    def forward(self, prediction, target):
        if prediction.shape != target.shape:
            raise ValueError("prediction and RGB target must have matching shapes")
        if target.ndim != 4 or target.shape[1] != 3 or target.numel() == 0:
            raise ValueError("RGB reconstruction expects non-empty batches shaped (B, 3, H, W)")
        if not prediction.is_floating_point() or not target.is_floating_point():
            raise ValueError("prediction and RGB target must be floating-point tensors")

        with torch.no_grad():
            in_range = (
                (prediction.min() >= 0) & (prediction.max() <= 1)
                & (target.min() >= 0) & (target.max() <= 1)
            )
        if not in_range:
            raise ValueError("prediction and RGB target must contain finite values in [0, 1]")
        return self.loss(prediction, target)


def build_loss(name="l1"):
    """Return a mean RGB reconstruction loss given 'l1' or 'mse'."""
    if name == "l1":
        return _RGBReconstructionLoss(nn.L1Loss(reduction="mean"))
    if name == "mse":
        return _RGBReconstructionLoss(nn.MSELoss(reduction="mean"))
    raise ValueError(f"Unsupported colorization loss {name!r}. Choose 'l1' or 'mse'.")
