"""Build and run a colorization experiment using the COL-01 to COL-06 components."""

import hashlib
from importlib import import_module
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


def run_colorization_experiment(*, config_path=None, overrides=None, model_factory=None):
    """Resolve settings, construct the production model, and train on train/validation."""
    settings = resolve_settings(config_path, overrides)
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
    return fit(
        model, loaders, loss, optimizer, device, epochs, seed=seed, scheduler=scheduler,
        checkpoint_dir=settings["checkpoint_dir"], tensorboard_dir=settings["log_dir"], run_config=run_config,
    )
