"""Settings and arguments shared by the colorization training command."""

import math
from pathlib import Path
from sys import float_info

import yaml

from src.models.colorization_encoder import PHASE_ONE_CHECKPOINT
from src.training.checkpoints import PROJECT_ROOT, MODELS_DIR
from src.training.tracking import LOGS_DIR


DEVICES = ("auto", "cpu", "cuda", "mps")
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "colorization.yaml"
DEFAULTS = {
    "data_dir": PROJECT_ROOT / "data" / "processed",
    "phase_one_checkpoint": PHASE_ONE_CHECKPOINT,
    "device": "auto",
    "epochs": 10,
    "batch_size": 32,
    "image_size": 224,
    "num_workers": 0,
    "seed": 42,
    "checkpoint_dir": MODELS_DIR / "colorization",
    "log_dir": LOGS_DIR / "colorization",
    "limit": None,
    "freeze": True,
    "augment": True,
    "loss": "l1",
    "optimizer": "adamw",
    "lr": 0.001,
    "weight_decay": 0.0001,
    "encoder_lr": None,
    "scheduler": "reduce_on_plateau",
    "factor": 0.5,
    "patience": 3,
}
PATH_KEYS = ("data_dir", "phase_one_checkpoint", "checkpoint_dir", "log_dir")


def add_colorization_arguments(command):
    command.add_argument("--config", type=Path, help="YAML settings (fresh runs default to configs/colorization.yaml)")
    command.add_argument("--data-dir", help="Processed dataset directory saved by the clean command")
    command.add_argument("--phase-one-checkpoint", help="Selected Phase 1 EfficientNet-B0 classifier checkpoint")
    command.add_argument("--device", choices=DEVICES, help="Training device (auto prefers CUDA, then MPS, then CPU)")
    command.add_argument("--epochs", type=int, help="Total target epoch count, including completed epochs on resume")
    command.add_argument("--batch-size", type=int, help="Images per batch")
    command.add_argument("--image-size", type=int, help="Side length of the square training images")
    command.add_argument("--num-workers", type=int, help="DataLoader workers per split")
    command.add_argument("--seed", type=int, help="Random seed for initialization and data loading")
    command.add_argument("--checkpoint-dir", help="Root for best/latest checkpoints and experiment summaries")
    command.add_argument("--log-dir", help="TensorBoard log root")
    command.add_argument("--resume", type=Path, help="A latest.pth checkpoint from a previous CLI run")
    command.add_argument("--limit", type=int, help="Train using at most the first N images per train/validation split")


def read_settings(config_path, *, use_default):
    if config_path is None:
        if not use_default or not DEFAULT_CONFIG.exists():
            return {}
        config_path = DEFAULT_CONFIG
    path = Path(config_path).expanduser()
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML: {error}") from error
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ValueError(f"{path}: expected a YAML mapping of colorization settings")
    return values


def validate_settings(values):
    """Validate a complete settings mapping and normalize it for checkpoint comparison."""
    settings = dict(values)
    unknown = settings.keys() - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown colorization setting(s): {', '.join(sorted(map(str, unknown)))}")
    for key in PATH_KEYS:
        value = settings[key]
        if not isinstance(value, (str, Path)) or not str(value).strip() or "\0" in str(value):
            raise ValueError(f"{key} must be a non-empty path")
        settings[key] = str(Path(value).expanduser().resolve())

    for key in ("epochs", "batch_size", "image_size", "limit"):
        value = settings[key]
        if key == "limit" and value is None:
            continue
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("num_workers", "seed", "patience"):
        value = settings[key]
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a non-negative integer")
    if settings["seed"] > 2**32 - 1:
        raise ValueError("seed must be at most 4294967295 (the NumPy seed limit)")

    for key in ("freeze", "augment"):
        if type(settings[key]) is not bool:
            raise ValueError(f"{key} must be true or false")
    for key, choices in (
        ("device", DEVICES), ("loss", ("l1", "mse")), ("optimizer", ("adamw", "adam")),
        ("scheduler", ("reduce_on_plateau", None)),
    ):
        if settings[key] not in choices:
            raise ValueError(f"{key} must be one of {choices}")

    for key in ("lr", "encoder_lr", "weight_decay", "factor"):
        value = settings[key]
        if key == "encoder_lr" and value is None:
            continue
        if type(value) not in (int, float) or abs(value) > float_info.max or not math.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
        if value < 0 or (key != "weight_decay" and value == 0) or (key == "factor" and value >= 1):
            constraints = {"weight_decay": "non-negative", "factor": "strictly between 0 and 1"}
            raise ValueError(f"{key} must be {constraints.get(key, 'positive')}")
        settings[key] = float(value)
    return settings


def resolve_settings(config_path=None, overrides=None, *, saved=None, target_epochs=None):
    """Apply CLI overrides over YAML, then defaults or the resumed experiment."""
    overrides = {} if overrides is None else overrides
    supplied = {**read_settings(config_path, use_default=saved is None), **overrides}
    if saved is None:
        return validate_settings({**DEFAULTS, **supplied})
    if not isinstance(saved, dict) or saved.keys() != DEFAULTS.keys() - {"epochs"}:
        raise ValueError("Resume requires a latest checkpoint from colorization-train with complete CLI settings")
    original = validate_settings({**saved, "epochs": target_epochs})
    resolved = validate_settings({**original, **supplied})
    changes = [key for key in saved if resolved[key] != original[key]]
    if changes:
        raise ValueError(f"Incompatible resume settings: {', '.join(sorted(changes))}. Only epochs may change.")
    return resolved
