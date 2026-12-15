"""Load the selected Phase 1 EfficientNet-B0 backbone for colorization."""
from pathlib import Path

import torch

from src.models.pretrained import EfficientNetEncoder, PretrainedEncoder
from src.training.checkpoint_refs import read_checkpoint
from src.training.checkpoints import MODELS_DIR, restore_classifier


PHASE_ONE_RUN = "efficientnet_b0_tuned_20"
PHASE_ONE_CHECKPOINT = MODELS_DIR / (
    "efficientnet_b0_efficientnet_b0_tuned_20_20261101T171838097211Z_"
    "447a2e7fc69a4f978c0f84a57505b2f3_best.pth"
)


def load_colorization_backbone(checkpoint_path: str | Path = PHASE_ONE_CHECKPOINT) -> EfficientNetEncoder:
    """Validate the selected CUB classifier checkpoint and keep its trained spatial backbone."""
    path = Path(checkpoint_path).expanduser()
    try:
        checkpoint = read_checkpoint(path)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Colorization checkpoint missing at {path}. Download {PHASE_ONE_CHECKPOINT.name} "
            "from the trained-models Google Drive folder linked in the README."
        ) from error

    run = checkpoint["run"]
    if (not isinstance(run, dict) or run.get("name") != PHASE_ONE_RUN
            or run.get("encoder") != "efficientnet_b0"
            or run.get("architecture", "BirdClassifier") != "BirdClassifier"):
        raise ValueError(f"{path}: expected the {PHASE_ONE_RUN} EfficientNet-B0 BirdClassifier checkpoint")

    state = checkpoint["state_dict"]
    head = state.get("fc.weight") if isinstance(state, dict) else None
    if not isinstance(head, torch.Tensor) or head.shape != (200, 1280):
        raise ValueError(f"{path}: expected an EfficientNet-B0 classifier head for 200 CUB classes")

    try:
        classifier, _ = restore_classifier(checkpoint)
    except (KeyError, TypeError, ValueError, RuntimeError) as error:
        raise ValueError(f"{path}: incompatible EfficientNet-B0 classifier checkpoint: {error}") from error
    return classifier.encoder


class ColorizationEncoder(PretrainedEncoder):
    """Expose five trained EfficientNet-B0 feature maps, finest to coarsest.

    The caller supplies a prepared tensor of shape (B, 3, H, W). At 224×224
    the maps have 16, 24, 40, 112, and 1280 channels at 112, 56, 28, 14, and
    7 pixels per side. Use out_channels and strides to configure a decoder.
    """

    def __init__(self, checkpoint_path: str | Path = PHASE_ONE_CHECKPOINT, *, freeze: bool = True):
        backbone = load_colorization_backbone(checkpoint_path)
        super().__init__(list(backbone.stages), list(backbone.out_channels), freeze=freeze)
        if not freeze:
            self.requires_grad_(True)
            self.train()

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"ColorizationEncoder expects (B, 3, H, W), got {tuple(x.shape)}")
        return super().forward(x)
