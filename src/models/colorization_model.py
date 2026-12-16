"""Complete grayscale-to-RGB colorization model: pretrained encoder plus U-Net decoder (COL-11)."""
import torch
from torch import nn

from src.data.transforms import prepare_colorization_input
from src.models.colorization_decoder import ColorizationDecoder
from src.models.pretrained import PretrainedEncoder


class ColorizationModel(nn.Module):
    """Colorize a grayscale batch: (B, 1, H, W) floats in [0, 1] -> (B, 3, H, W) floats in [0, 1].

    The encoder is exposed as `self.encoder` (the exact instance supplied) so the optimizer can give it its own
    learning rate. A frozen encoder (`PretrainedEncoder(freeze=True)`) stays in eval mode when this model's
    `.train()` is called, so its BatchNorm statistics never change, and it builds no autograd graph.
    The output has the same height and width as the input, whatever they are. `image_size` is the configured
    training size; it is stored for reference and does not restrict the input size.
    """

    def __init__(self, encoder: PretrainedEncoder, decoder: ColorizationDecoder | None = None, *,
                 image_size: int | None = None):
        super().__init__()
        if image_size is not None and (isinstance(image_size, bool) or not isinstance(image_size, int)
                                       or image_size <= 0):
            raise ValueError(f"image_size must be a positive integer, got {image_size!r}")
        if decoder is None:
            decoder = ColorizationDecoder(encoder.out_channels, encoder.strides)
        elif list(decoder.encoder_channels) != list(encoder.out_channels):
            raise ValueError(f"decoder expects encoder channels {list(decoder.encoder_channels)}, "
                             f"but the encoder produces {list(encoder.out_channels)}")
        elif list(decoder.strides) != list(encoder.strides):
            raise ValueError(f"decoder expects strides {list(decoder.strides)}, "
                             f"but the encoder uses {list(encoder.strides)}")
        self.encoder = encoder
        self.decoder = decoder
        self.image_size = image_size

    def forward(self, grayscale: torch.Tensor) -> torch.Tensor:
        prepared = prepare_colorization_input(grayscale)
        features = self.encoder(prepared)
        return self.decoder(features, tuple(grayscale.shape[2:]))


def build_colorization_model(encoder: PretrainedEncoder, *, image_size: int) -> ColorizationModel:
    """Factory used by `production_model_factory`: wrap the supplied encoder with a default decoder."""
    return ColorizationModel(encoder, image_size=image_size)
