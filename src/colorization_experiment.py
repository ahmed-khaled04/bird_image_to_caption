"""Build and run a colorization experiment using the COL-01 to COL-06 components."""

import hashlib
from importlib import import_module
import json
from pathlib import Path
import random

from datasets import Dataset, load_from_disk
import numpy as np
import torch

from src.colorization_config import DEVICES, resolve_settings
from src.data.loaders import build_colorization_dataloaders
from src.experiment import pick_device
from src.models.colorization_encoder import ColorizationEncoder, PHASE_ONE_RUN
from src.training.colorization import fit
from src.training.colorization_checkpoints import load_colorization_checkpoint
from src.training.colorization_optimization import build_loss, build_optimizer, build_scheduler


class ColorizationModelUnavailable(ValueError):
    """The production decoder and complete model have not been integrated."""


def resolve_device(name):
    if name not in DEVICES:
        raise ValueError(f"Unknown colorization device {name!r}; choose from {DEVICES}")
    if name == "auto":
        return pick_device()
    if (name == "cuda" and not torch.cuda.is_available()) or (
        name == "mps" and not torch.backends.mps.is_available()
    ):
        raise ValueError(f"Requested device {name} is unavailable; use --device auto or --device cpu")
    return torch.device(name)


def production_model_factory():
    """Find the adapter for Member 2's complete grayscale-to-RGB model."""
    module_name = "src.models.colorization_model"
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise
        module = None
    factory = getattr(module, "build_colorization_model", None)
    if not callable(factory):
        raise ColorizationModelUnavailable(
            "Production colorization model unavailable. Member 2's complete model and decoder must "
            "be integrated through src.models.colorization_model.build_colorization_model. "
            "See docs/colorization_training_cli.md."
        )
    return factory


def _load_training_splits(data_dir, limit):
    splits = {}
    dataset_config = {}
    for name in ("train", "validation"):
        path = Path(data_dir) / name
        if not path.is_dir():
            raise ValueError(f"Missing processed {name} split at {path}. Run the clean command with validation enabled.")
        split = load_from_disk(str(path))
        if not isinstance(split, Dataset) or len(split) == 0 or "image" not in split.column_names:
            raise ValueError(f"{path} must contain a non-empty dataset with an image column")
        if limit is not None:
            split = split.select(range(min(limit, len(split))))
        splits[name] = split
        dataset_config[name] = {"samples": len(split), "fingerprint": split._fingerprint}
    return splits, dataset_config


def _resume_settings(config_path, overrides, resume_from):
    checkpoint = load_colorization_checkpoint(resume_from)
    if checkpoint["kind"] != "latest":
        raise ValueError("Resume training from a latest colorization checkpoint")
    run_config = checkpoint["metadata"].get("run_config")
    if not isinstance(run_config, dict) or not isinstance(run_config.get("cli_settings"), dict):
        raise ValueError("Resume requires a latest checkpoint from colorization-train with CLI settings")
    settings = resolve_settings(
        config_path, overrides, saved=run_config["cli_settings"], target_epochs=checkpoint["target_epochs"],
    )
    if settings["epochs"] <= checkpoint["epoch"]:
        raise ValueError(f"epochs must be greater than the checkpoint's completed epoch ({checkpoint['epoch']})")
    return settings


def run_colorization_experiment(*, config_path=None, overrides=None, resume_from=None, model_factory=None):
    """Train or continue a colorization experiment and publish its experiment summary."""
    if resume_from is None:
        settings = resolve_settings(config_path, overrides)
    else:
        resume_from = Path(resume_from).expanduser().resolve()
        settings = _resume_settings(config_path, overrides, resume_from)
    if settings["checkpoint_dir"] == settings["log_dir"]:
        raise ValueError("checkpoint_dir and log_dir must be different directories")

    if model_factory is None:
        model_factory = production_model_factory()
    device = resolve_device(settings["device"])
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    checkpoint_path = Path(settings["phase_one_checkpoint"])
    encoder = ColorizationEncoder(checkpoint_path, freeze=settings["freeze"])
    model = model_factory(encoder, image_size=settings["image_size"])
    if not isinstance(model, torch.nn.Module) or getattr(model, "encoder", None) is not encoder:
        raise ValueError("The colorization model must be a torch module exposing the supplied encoder as model.encoder")
    model.to(device)

    splits, dataset_config = _load_training_splits(settings["data_dir"], settings["limit"])
    loaders = build_colorization_dataloaders(
        splits, image_size=settings["image_size"], batch_size=settings["batch_size"],
        num_workers=settings["num_workers"], seed=seed, augment=settings["augment"],
    )
    loss = build_loss(settings["loss"])
    optimizer = build_optimizer(
        model, settings["optimizer"], lr=settings["lr"], weight_decay=settings["weight_decay"],
        encoder=encoder, encoder_lr=settings["encoder_lr"],
    )
    scheduler = build_scheduler(optimizer, settings["scheduler"], factor=settings["factor"], patience=settings["patience"])
    with checkpoint_path.open("rb") as checkpoint:
        digest = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    epochs = settings.pop("epochs")
    run_config = {
        "cli_settings": settings,
        "freeze": settings["freeze"],
        "dataset": dataset_config,
        "phase_one_checkpoint": {"path": str(checkpoint_path), "run": PHASE_ONE_RUN, "sha256": digest},
    }
    trained = fit(
        model, loaders, loss, optimizer, device, epochs, seed=seed, scheduler=scheduler,
        checkpoint_dir=settings["checkpoint_dir"], tensorboard_dir=settings["log_dir"], run_config=run_config,
        resume_from=resume_from,
    )
    summary = {
        "settings": {**settings, "epochs": epochs},
        "device": str(device),
        "resumed_from": str(resume_from) if resume_from is not None else None,
        "metadata": trained["metadata"],
        "history": trained["history"],
        "best_epoch": trained["best_epoch"],
        "best_val_loss": trained["best_val_loss"],
        "best_checkpoint_path": trained["best_checkpoint_path"],
        "latest_checkpoint_path": trained["latest_checkpoint_path"],
        "tensorboard_dir": trained["tensorboard_dir"],
    }
    summary_path = Path(trained["latest_checkpoint_path"]).with_name("summary.json")
    temporary = summary_path.with_suffix(".json.tmp")
    try:
        temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(summary_path)
    finally:
        temporary.unlink(missing_ok=True)
    return {**summary, "summary_path": str(summary_path)}
