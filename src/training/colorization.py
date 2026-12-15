"""Reconstruction training for models that map grayscale batches to RGB."""

import copy
from contextlib import nullcontext
import math
import time
from pathlib import Path
from numbers import Integral

import torch

from src.training.colorization_checkpoints import (
    ColorizationCheckpoints,
    capture_rng,
    experiment_id,
    load_colorization_checkpoint,
    restore_training,
    run_metadata,
)
from src.training.colorization_tracking import colorization_tracking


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


def fit(model, loaders, loss_fn, optimizer, device, epochs, *, seed=None, scheduler=None,
        checkpoint_dir=None, resume_from=None, run_config=None, tensorboard_dir=None):
    """Train on train and select the lowest-loss epoch on validation.

    Move the model to the selected device before creating the optimizer. For
    repeatable initialization and shuffling, seed model construction and the
    loader generator separately. The optional seed here sets PyTorch's RNG
    before the first epoch.

    The returned best state is independent of the model, which retains its
    final epoch weights. Ties keep the earliest epoch.

    The optional plateau scheduler steps on validation loss. History records
    each optimizer group's learning rate before and after the scheduler step.
    Checkpointing is enabled by a checkpoint root or a latest checkpoint to
    resume from. When tensorboard_dir is supplied, a new log directory
    includes the restored history. On resume, epochs is the total target count.
    """
    if isinstance(epochs, bool) or not isinstance(epochs, Integral) or epochs < 1:
        raise ValueError("epochs must be a positive integer")

    if scheduler is not None and scheduler.optimizer is not optimizer:
        raise ValueError("scheduler must use the same optimizer as fit")

    train_loader = loaders["train"]
    validation_loader = loaders["validation"]
    history = []
    best_val_loss = math.inf
    best_epoch = None
    best_state = None
    checkpoints = None
    start_epoch = 1

    if checkpoint_dir is not None or resume_from is not None or tensorboard_dir is not None:
        run_id = experiment_id()
        checkpoint = load_colorization_checkpoint(resume_from) if resume_from is not None else None
        if checkpoint is not None and checkpoint["kind"] != "latest":
            raise ValueError("Resume training from a latest colorization checkpoint")
        recorded_seed = checkpoint["metadata"].get("seed") if checkpoint is not None else torch.initial_seed()
        metadata = run_metadata(model, loss_fn, optimizer, scheduler, loaders, run_config,
                                seed if seed is not None else recorded_seed)
        if checkpoint is not None:
            start_epoch = checkpoint["epoch"] + 1
            if epochs < start_epoch:
                raise ValueError("epochs must be greater than the checkpoint's completed epoch")
            restore_training(checkpoint, model, optimizer, scheduler, metadata, loaders, device)
            history = checkpoint["history"]
            best_epoch = checkpoint["best_epoch"]
            best_val_loss = checkpoint["best_val_loss"]
            best_state = checkpoint["best_state"]
        if checkpoint_dir is not None or resume_from is not None:
            root = checkpoint_dir
            if root is None:
                root = Path(resume_from).expanduser().resolve().parent.parent
            checkpoints = ColorizationCheckpoints(root, run_id, target_epochs=epochs, resume_from=resume_from)
    if resume_from is None and seed is not None:
        torch.manual_seed(seed)

    log_dir = None
    tracking_context = nullcontext()
    if tensorboard_dir is not None:
        log_dir = Path(tensorboard_dir).expanduser().resolve() / run_id
        tracking_context = colorization_tracking(log_dir, metadata, epochs, history, resume_from)

    with tracking_context as tracking:
        for epoch in range(start_epoch, epochs + 1):
            start = time.perf_counter()
            learning_rates_used = [float(group["lr"]) for group in optimizer.param_groups]
            train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
            val_loss = validate_one_epoch(model, validation_loader, loss_fn, device)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

            if scheduler is not None:
                scheduler.step(val_loss)
            learning_rates = [float(group["lr"]) for group in optimizer.param_groups]

            seconds = time.perf_counter() - start
            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rates_used": learning_rates_used,
                "learning_rates": learning_rates,
                "seconds": seconds,
            })
            if checkpoints is not None:
                checkpoints.save_epoch(
                    model=model, optimizer=optimizer, scheduler=scheduler, history=history,
                    best_state=best_state, best_epoch=best_epoch, best_val_loss=best_val_loss,
                    metadata=metadata, rng=capture_rng(loaders, device),
                )
            if tracking is not None:
                tracking.log_epoch(history[-1])
                if checkpoints is not None:
                    tracking.log_checkpoints(checkpoints, epoch)
                tracking.writer.flush()
            print(
                f"epoch {epoch}/{epochs} | train loss {train_loss:.4f} | "
                f"val loss {val_loss:.4f} | {seconds:.2f}s"
            )

    result = {
        "history": history,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "best_state": best_state,
    }

    if checkpoint_dir is not None or resume_from is not None or tensorboard_dir is not None:
        result["metadata"] = metadata
    if checkpoints is not None:
        result.update(best_checkpoint_path=str(checkpoints.best), latest_checkpoint_path=str(checkpoints.latest))
    if log_dir is not None:
        result["tensorboard_dir"] = str(log_dir)
    return result
