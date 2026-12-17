"""The Milestone 1 encoder, frozen, as the image side of the captioning model.

The classifier from Milestone 1 is encoder -> pooling -> 200-class layer. Captioning keeps only the encoder
and reads its last feature map as a grid of image regions, one vector per region:

    image (B, 3, 224, 224) --encoder--> last map (B, D, 7, 7) --flatten the grid--> features (B, 49, D)

D is 1280 for EfficientNet-B0. This (B, N, D) tensor is what every caption decoder takes: the RNN decoders
average the N regions, the attention decoders and the Transformer look at each region separately.

The encoder is frozen: its weights get no gradient and it stays in eval mode, so only the decoder learns and
BatchNorm keeps the statistics it had at the end of Milestone 1.
"""
from pathlib import Path

import torch
from torch import nn


class FrozenCaptionEncoder(nn.Module):
    """Wraps any encoder from src.models (it returns a list of maps and exposes out_channels).

    feature_dim: D, the size of each region vector; pass it to build_decoder.
    """

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.feature_dim = encoder.out_channels[-1]
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        """Always eval mode: model.train() on a model that contains this encoder must not switch BatchNorm
        back to batch statistics (requires_grad=False alone does not stop that)."""
        return super().train(False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images (B, 3, H, W), normalized like Milestone 1 -> region features (B, N, D), N = (H/32) * (W/32).

        no_grad: nothing upstream of the decoder needs a gradient, so autograd keeps no activations here.
        """
        last = self.encoder(images)[-1]          # (B, D, h, w): the coarsest map, stride 32
        return last.flatten(2).transpose(1, 2)   # (B, h*w, D): row by row, one vector per region

    @classmethod
    def from_checkpoint(cls, path, expected_encoder: str = None, device="cpu") -> "FrozenCaptionEncoder":
        """Load a Milestone 1 classifier checkpoint (.pth from save_checkpoint) and keep its encoder.

        expected_encoder: the config's `encoder` value; a checkpoint of another architecture raises an error
        instead of giving features of the wrong size. The pooling and 200-class layer are dropped.
        """
        from src.training.checkpoints import load_checkpoint  # imports the factory, so not at module level

        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"encoder checkpoint not found: {path} (copy the Milestone 1 .pth into models/)")
        classifier, run = load_checkpoint(path)
        if expected_encoder is not None and run["encoder"] != expected_encoder:
            raise ValueError(f"{path.name} holds a '{run['encoder']}' encoder, the config asks for '{expected_encoder}'")
        wrapper = cls(classifier.encoder).to(device)
        # Recorded in caption checkpoints, so a trained decoder can be paired with the encoder it was trained on.
        wrapper.checkpoint_config = {"encoder": run["encoder"], "encoder_checkpoint": str(path)}
        return wrapper
