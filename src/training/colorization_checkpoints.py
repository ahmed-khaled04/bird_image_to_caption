"""Portable epoch-boundary checkpoints for colorization."""

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import pickle
import random
import tempfile
from uuid import uuid4

import numpy as np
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

    def __init__(self, root, run_id, *, target_epochs, resume_from):
        directory = Path(root).expanduser().resolve() / run_id
        directory.mkdir(parents=True, exist_ok=False)
        self.run_id = run_id
        self.target_epochs = int(target_epochs)
        self.resume_from = str(Path(resume_from).expanduser().resolve()) if resume_from is not None else None
        self.best = directory / "best.pth"
        self.latest = directory / "latest.pth"

    def save_epoch(self, *, model, optimizer, scheduler, history, best_state, best_epoch, best_val_loss,
                   metadata, rng):
        common = {
            "format_version": FORMAT_VERSION,
            "run_id": self.run_id,
            "target_epochs": self.target_epochs,
            "resumed_from": self.resume_from,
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
    except (EOFError, IndexError, OSError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
        if isinstance(error, FileNotFoundError):
            raise
        raise ValueError(f"{path}: could not read colorization checkpoint") from error

    if (not isinstance(checkpoint, dict) or type(checkpoint.get("format_version")) is not int
            or checkpoint["format_version"] != FORMAT_VERSION):
        raise ValueError(f"{path}: unsupported colorization checkpoint format or version")
    epoch = checkpoint.get("epoch")
    best_epoch = checkpoint.get("best_epoch")
    if (type(epoch) is not int or type(best_epoch) is not int or not 1 <= best_epoch <= epoch
            or type(checkpoint.get("target_epochs")) is not int or checkpoint["target_epochs"] < epoch
            or not isinstance(checkpoint.get("run_id"), str)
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


def _class_name(instance):
    cls = type(instance)
    return f"{cls.__module__}.{cls.__qualname__}"


def _tensor_layout(state):
    return {name: [list(tensor.shape), str(tensor.dtype)] for name, tensor in state.items()}


def _scheduler_config(scheduler):
    if scheduler is None:
        return None
    if not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        raise ValueError("Colorization checkpointing supports ReduceLROnPlateau or no scheduler")
    keys = ("mode", "factor", "patience", "threshold", "threshold_mode", "cooldown", "min_lrs", "eps")
    return {"class": _class_name(scheduler), **{key: getattr(scheduler, key) for key in keys}}


def run_metadata(model, loss_fn, optimizer, scheduler, loaders, run_config, seed):
    """Describe the caller-built objects and record their original settings."""
    if run_config is not None and not isinstance(run_config, dict):
        raise ValueError("run_config must be a dictionary of JSON-compatible settings")
    config = {} if run_config is None else run_config
    named_parameters = dict(model.named_parameters())
    names = {id(parameter): name for name, parameter in named_parameters.items()}
    try:
        groups = [
            {**group, "params": [names[id(parameter)] for parameter in group["params"]]}
            for group in optimizer.param_groups
        ]
    except KeyError as error:
        raise ValueError("Optimizer contains a parameter outside the colorization model") from error
    encoder = getattr(model, "encoder", None)
    freeze = config.get("freeze")
    if isinstance(encoder, torch.nn.Module):
        freeze = getattr(encoder, "frozen", not any(parameter.requires_grad for parameter in encoder.parameters()))
    if "freeze" in config and config["freeze"] != freeze:
        raise ValueError("run_config freeze setting differs from the model encoder")

    metadata = {
        "architecture": {"class": _class_name(model), "modules": repr(model), "state": _tensor_layout(model.state_dict())},
        "trainable_parameters": [name for name, parameter in named_parameters.items() if parameter.requires_grad],
        "encoder_freeze": freeze,
        "phase_one_checkpoint": config.get("phase_one_checkpoint"),
        "run_config": config,
        "loss": {
            "class": _class_name(loss_fn),
            "module": repr(loss_fn) if isinstance(loss_fn, torch.nn.Module) else None,
            "reduction": getattr(loss_fn, "reduction", None),
        },
        "optimizer": {"class": _class_name(optimizer), "groups": groups},
        "scheduler": _scheduler_config(scheduler),
        "loaders": {
            split: {key: getattr(loaders[split], key, None)
                    for key in ("batch_size", "drop_last", "num_workers", "persistent_workers")}
            for split in ("train", "validation")
        },
        "seed": seed,
    }
    try:
        return json.loads(json.dumps(metadata, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError("Colorization run and optimizer settings must be JSON-compatible") from error


def _loader_generators(loaders):
    for split in ("train", "validation"):
        loader = loaders[split]
        for name, owner in (("loader", loader), ("sampler", getattr(loader, "sampler", None))):
            generator = getattr(owner, "generator", None)
            if isinstance(generator, torch.Generator):
                yield f"{split}.{name}", generator


def capture_rng(loaders, device):
    device = torch.device(device)
    backend = None
    if device.type == "cuda":
        backend = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        backend = torch.mps.get_rng_state()
    name, keys, position, has_gauss, cached_gauss = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, keys.tolist(), position, has_gauss, cached_gauss),
        "torch": torch.get_rng_state(),
        "backend_type": device.type,
        "backend": backend,
        "loaders": {name: generator.get_state() for name, generator in _loader_generators(loaders)},
    }


def _restore_rng(state, loaders, device):
    device = torch.device(device)
    generators = dict(_loader_generators(loaders))
    if generators.keys() != state["loaders"].keys():
        raise ValueError("DataLoader generators differ from the checkpoint")
    for name, generator in generators.items():
        generator.set_state(state["loaders"][name])
    random.setstate(state["python"])
    name, keys, position, has_gauss, cached_gauss = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gauss))
    torch.set_rng_state(state["torch"])
    if state["backend_type"] == device.type:
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["backend"], device)
        elif device.type == "mps":
            torch.mps.set_rng_state(state["backend"])


def restore_training(checkpoint, model, optimizer, scheduler, metadata, loaders, device):
    """Restore into prebuilt objects on the selected device."""
    saved = checkpoint["metadata"]
    for key, current in metadata.items():
        if key not in saved or saved[key] != current:
            raise ValueError(f"Incompatible colorization checkpoint setting: {key}")

    try:
        for key in ("model_state", "best_state"):
            if _tensor_layout(checkpoint[key]) != metadata["architecture"]["state"]:
                raise ValueError(f"{key} does not match the colorization architecture")
        optimizer_state = checkpoint["optimizer_state"]
        for group, original in zip(optimizer_state["param_groups"], metadata["optimizer"]["groups"], strict=True):
            if len(group["params"]) != len(original["params"]):
                raise ValueError("Optimizer group sizes differ from the checkpoint metadata")
        scheduler_state = checkpoint["scheduler_state"]
        if scheduler is not None:
            current_state = scheduler.state_dict()
            settings = metadata["scheduler"].keys() - {"class"}
            if (not isinstance(scheduler_state, dict) or scheduler_state.keys() != current_state.keys()
                    or any(scheduler_state[key] != current_state[key] for key in settings)):
                raise ValueError("Malformed scheduler state")
        elif scheduler_state is not None:
            raise ValueError("Unexpected scheduler state")

        model.load_state_dict(checkpoint["model_state"], strict=True)
        optimizer.load_state_dict(optimizer_state)
        if scheduler is not None:
            scheduler.load_state_dict(scheduler_state)
        _restore_rng(checkpoint["rng"], loaders, device)
    except (AttributeError, IndexError, KeyError, OverflowError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"Could not restore colorization checkpoint: {error}") from error
