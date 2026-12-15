"""Loss, optimizer, and scheduler builders for RGB reconstruction."""

import math
from numbers import Integral, Real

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


_OPTIMIZERS = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam}


def _is_finite_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def build_optimizer(model, name="adamw", *, lr=0.001, weight_decay=0.0001, encoder=None, encoder_lr=None):
    """Build an optimizer for trainable parameters, optionally with an encoder group.

    Supply the model's encoder module alongside encoder_lr to give its
    trainable parameters a separate rate. The rest use lr.
    """
    if not isinstance(name, str) or name not in _OPTIMIZERS:
        raise ValueError(f"Unsupported colorization optimizer {name!r}. Choose 'adamw' or 'adam'.")
    if not _is_finite_number(lr) or lr <= 0:
        raise ValueError("lr must be finite and positive")
    if not _is_finite_number(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")

    model_parameters = list(model.parameters())
    trainable = [parameter for parameter in model_parameters if parameter.requires_grad]
    if not trainable:
        raise ValueError("Colorization model has no trainable parameters")

    parameters = trainable
    if encoder_lr is not None:
        if not _is_finite_number(encoder_lr) or encoder_lr <= 0:
            raise ValueError("encoder_lr must be finite and positive")
        if not isinstance(encoder, nn.Module) or not any(encoder is module for module in model.modules()):
            raise ValueError("encoder_lr requires an encoder module belonging to the model")
        encoder_parameters = set(encoder.parameters())
        encoder_group = [parameter for parameter in trainable if parameter in encoder_parameters]
        other_group = [parameter for parameter in trainable if parameter not in encoder_parameters]
        parameters = []
        if encoder_group:
            parameters.append({"params": encoder_group, "lr": float(encoder_lr)})
        if other_group:
            parameters.append({"params": other_group})

    return _OPTIMIZERS[name](parameters, lr=float(lr), weight_decay=float(weight_decay))


def build_scheduler(optimizer, name="reduce_on_plateau", *, factor=0.5, patience=3):
    """Build a validation-loss plateau scheduler, or return None if disabled."""
    if name is None:
        return None
    if name != "reduce_on_plateau":
        raise ValueError(f"Unsupported colorization scheduler {name!r}. Choose 'reduce_on_plateau' or None.")
    if not _is_finite_number(factor) or not 0 < factor < 1:
        raise ValueError("factor must be finite and strictly between 0 and 1")
    if isinstance(patience, bool) or not isinstance(patience, Integral) or patience < 0:
        raise ValueError("patience must be a non-negative integer")
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=float(factor), patience=int(patience), threshold=0.0,
    )
