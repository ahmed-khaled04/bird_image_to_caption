"""Reconstruction training for models that map grayscale batches to RGB."""

import math

import torch


def _reconstruction_loss(model, grayscale, rgb_target, loss_fn, split, batch_number):
    prediction = model(grayscale)
    if prediction.shape != rgb_target.shape:
        raise ValueError(
            f"{split} batch {batch_number}: prediction shape {tuple(prediction.shape)} "
            f"must match RGB target shape {tuple(rgb_target.shape)}"
        )

    loss = loss_fn(prediction, rgb_target)
    if loss.ndim != 0:
        raise ValueError(f"{split} batch {batch_number}: loss function must return a scalar batch mean")
    value = loss.item()
    if not math.isfinite(value):
        raise ValueError(f"{split} batch {batch_number}: non-finite reconstruction loss ({value})")
    return loss, value


def _run_epoch(model, loader, loss_fn, device, split, optimizer=None):
    total_loss = 0.0
    seen = 0

    for batch_number, (grayscale, rgb_target) in enumerate(loader, start=1):
        grayscale = grayscale.to(device)
        rgb_target = rgb_target.to(device)

        if optimizer is not None:
            optimizer.zero_grad()
        loss, value = _reconstruction_loss(model, grayscale, rgb_target, loss_fn, split, batch_number)
        if optimizer is not None:
            loss.backward()
            optimizer.step()

        batch_size = len(rgb_target)
        total_loss += value * batch_size
        seen += batch_size

    if seen == 0:
        raise ValueError(f"{split} loader is empty")

    return total_loss / seen


def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """Update the model and return the sample-weighted mean reconstruction loss.

    The loss function must return a scalar batch mean. The model receives raw
    grayscale batches and owns input preparation. Frozen encoders keep their
    evaluation behavior through the encoder's train() override.
    """
    model.train()
    return _run_epoch(model, loader, loss_fn, device, "Training", optimizer)


@torch.no_grad()
def validate_one_epoch(model, loader, loss_fn, device):
    """Return the sample-weighted mean reconstruction loss in evaluation mode."""
    model.eval()
    return _run_epoch(model, loader, loss_fn, device, "Validation")
