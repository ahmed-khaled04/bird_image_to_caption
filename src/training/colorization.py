"""Reconstruction training for models that map grayscale batches to RGB."""

import copy
import math
import time
from numbers import Integral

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


def fit(model, loaders, loss_fn, optimizer, device, epochs, *, seed=None, scheduler=None):
    """Train on train and select the lowest-loss epoch on validation.

    Move the model to the selected device before creating the optimizer. For
    repeatable initialization and shuffling, seed model construction and the
    loader generator separately. The optional seed here sets PyTorch's RNG
    before the first epoch.

    The returned best state is independent of the model, which retains its
    final epoch weights. Ties keep the earliest epoch.

    The optional plateau scheduler steps on validation loss. History records
    each optimizer group's learning rate after the scheduler step.
    """
    if isinstance(epochs, bool) or not isinstance(epochs, Integral) or epochs < 1:
        raise ValueError("epochs must be a positive integer")

    if scheduler is not None and scheduler.optimizer is not optimizer:
        raise ValueError("scheduler must use the same optimizer as fit")

    train_loader = loaders["train"]
    validation_loader = loaders["validation"]
    if seed is not None:
        torch.manual_seed(seed)

    history = []
    best_val_loss = math.inf
    best_epoch = None
    best_state = None

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val_loss = validate_one_epoch(model, validation_loader, loss_fn, device)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        if scheduler is not None:
            scheduler.step(val_loss)
        learning_rates = [group["lr"] for group in optimizer.param_groups]

        seconds = time.perf_counter() - start
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rates": learning_rates,
            "seconds": seconds,
        })
        print(
            f"epoch {epoch}/{epochs} | train loss {train_loss:.4f} | "
            f"val loss {val_loss:.4f} | {seconds:.2f}s"
        )

    return {
        "history": history,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "best_state": best_state,
    }
