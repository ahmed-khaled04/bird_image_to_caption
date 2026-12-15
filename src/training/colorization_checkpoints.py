"""Portable epoch-boundary checkpoints for colorization."""

from datetime import datetime, timezone
import math
import os
from pathlib import Path
import pickle
import tempfile
from uuid import uuid4

import torch


FORMAT_VERSION = 1


def experiment_id():
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"colorization_{timestamp}_{uuid4().hex}"


def _atomic_save(payload, path):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".checkpoint-", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            torch.save(payload, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class ColorizationCheckpoints:
    """Own the best and latest paths for one invocation."""

    def __init__(self, root, run_id):
        directory = Path(root).expanduser().resolve() / run_id
        directory.mkdir(parents=True, exist_ok=False)
        self.best = directory / "best.pth"
        self.latest = directory / "latest.pth"

    def save_epoch(self, *, model, optimizer, scheduler, history, best_state, best_epoch, best_val_loss,
                   metadata, rng):
        common = {
            "format_version": FORMAT_VERSION,
            "metadata": metadata,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
        }
        epoch = history[-1]["epoch"]
        _atomic_save({
            **common,
            "kind": "latest",
            "epoch": epoch,
            "model_state": model.state_dict(),
            "best_state": best_state,
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
            "history": history,
            "rng": rng,
        }, self.latest)
        if epoch == best_epoch or not self.best.exists():
            _atomic_save({
                **common,
                "kind": "best",
                "epoch": best_epoch,
                "model_state": best_state,
            }, self.best)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _valid_latest(checkpoint):
    history = checkpoint.get("history")
    if not isinstance(history, list) or len(history) != checkpoint["epoch"]:
        return False
    for epoch, row in enumerate(history, start=1):
        if not isinstance(row, dict) or row.get("epoch") != epoch:
            return False
        if not all(_finite(row.get(key)) for key in ("train_loss", "val_loss", "seconds")):
            return False
        for key in ("learning_rates_used", "learning_rates"):
            if not isinstance(row.get(key), list) or not row[key] or not all(map(_finite, row[key])):
                return False
    best = min(history, key=lambda row: row["val_loss"])
    return (
        best["epoch"] == checkpoint["best_epoch"]
        and best["val_loss"] == checkpoint["best_val_loss"]
        and all(isinstance(checkpoint.get(key), dict) for key in ("best_state", "optimizer_state", "rng"))
        and "scheduler_state" in checkpoint
        and (checkpoint["scheduler_state"] is None or isinstance(checkpoint["scheduler_state"], dict))
    )


def load_colorization_checkpoint(path):
    """Read a best or latest checkpoint on CPU using weights-only loading."""
    path = Path(path).expanduser()
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, OSError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
        if isinstance(error, FileNotFoundError):
            raise
        raise ValueError(f"{path}: could not read colorization checkpoint") from error

    if not isinstance(checkpoint, dict) or checkpoint.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported colorization checkpoint format or version")
    epoch = checkpoint.get("epoch")
    best_epoch = checkpoint.get("best_epoch")
    if (type(epoch) is not int or type(best_epoch) is not int or not 1 <= best_epoch <= epoch
            or not _finite(checkpoint.get("best_val_loss"))
            or not isinstance(checkpoint.get("metadata"), dict)
            or not isinstance(checkpoint.get("model_state"), dict)):
        raise ValueError(f"{path}: malformed colorization checkpoint")
    kind = checkpoint.get("kind")
    if kind == "best" and best_epoch == epoch:
        return checkpoint
    if kind == "latest" and _valid_latest(checkpoint):
        return checkpoint
    raise ValueError(f"{path}: malformed colorization checkpoint")
