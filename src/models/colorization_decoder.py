"""U-Net style decoder that turns encoder feature maps into an RGB image (COL-10, COL-12).

    coarsest map ─up─┐                       (1280ch, stride 32)
    skip stride 16 ──┴─ cat ─ conv block ─up─┐
    skip stride 8  ──────────────────────────┴─ cat ─ conv block ─up─┐
    ...                                                              │
    skip stride 2  ──────────────────────────────────────────────────┴─ cat ─ conv block
    ─ up to output_size ─ conv block (final_channels) ─ 1x1 conv ─ sigmoid ─> (B, out_channels, H, W) in [0, 1]

Every upsample is bilinear to the exact spatial size of the next skip map (not a fixed 2x), so image sizes
that are not multiples of the total stride still line up. The last upsample goes to the requested output size.
"""
from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two conv3x3-BatchNorm-ReLU layers (convs have no bias because BatchNorm follows)."""
    layers = []
    for channels in (in_channels, out_channels):
        layers += [nn.Conv2d(channels, out_channels, 3, padding=1, bias=False),
                   nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


def _check_positive_ints(name: str, values: Sequence[int]) -> list[int]:
    values = list(values)
    if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in values):
        raise ValueError(f"{name} must be positive integers, got {values}")
    return values


class ColorizationDecoder(nn.Module):
    """Decode encoder feature maps (finest to coarsest) into an image with values in [0, 1].

    encoder_channels and strides describe the maps the encoder returns (strides strictly increasing); the
    decoder has one up-stage per skip map, so decoder_channels needs len(encoder_channels) - 1 entries.
    Uses BatchNorm, so in train mode a batch of 1 fails with PyTorch's usual error; use eval mode or batch >= 2.
    """

    def __init__(self, encoder_channels: Sequence[int], strides: Sequence[int], *,
                 decoder_channels: Sequence[int] = (256, 128, 64, 32), final_channels: int = 16,
                 out_channels: int = 3):
        super().__init__()
        encoder_channels = _check_positive_ints("encoder_channels", encoder_channels)
        strides = _check_positive_ints("strides", strides)
        decoder_channels = _check_positive_ints("decoder_channels", decoder_channels)
        _check_positive_ints("final_channels", [final_channels])
        _check_positive_ints("out_channels", [out_channels])
        if len(encoder_channels) < 2:
            raise ValueError(f"need at least 2 encoder maps, got {len(encoder_channels)}")
        if len(strides) != len(encoder_channels):
            raise ValueError(f"strides ({len(strides)}) and encoder_channels ({len(encoder_channels)}) "
                             "must have the same length")
        if any(a >= b for a, b in zip(strides, strides[1:])):
            raise ValueError(f"strides must be strictly increasing (finest to coarsest), got {strides}")
        if len(decoder_channels) != len(encoder_channels) - 1:
            raise ValueError(f"decoder_channels needs {len(encoder_channels) - 1} entries "
                             f"(one per skip map), got {len(decoder_channels)}")
        self.encoder_channels = encoder_channels
        self.strides = strides
        self.out_channels = out_channels

        blocks, in_channels = [], encoder_channels[-1]
        for skip_channels, channels in zip(reversed(encoder_channels[:-1]), decoder_channels):
            blocks.append(conv_block(in_channels + skip_channels, channels))
            in_channels = channels
        self.blocks = nn.ModuleList(blocks)
        self.final_block = conv_block(in_channels, final_channels)
        self.head = nn.Conv2d(final_channels, out_channels, 1)

    def forward(self, features: list[torch.Tensor], output_size: tuple[int, int]) -> torch.Tensor:
        """features: encoder maps finest->coarsest. Returns (B, out_channels, H, W) floats in [0, 1], H, W = output_size."""
        if len(features) != len(self.encoder_channels):
            raise ValueError(f"expected {len(self.encoder_channels)} feature maps, got {len(features)}")
        for i, (feature, channels) in enumerate(zip(features, self.encoder_channels)):
            if feature.ndim != 4:
                raise ValueError(f"feature map {i} must be (B, C, H, W), got {tuple(feature.shape)}")
            if feature.shape[1] != channels:
                raise ValueError(f"feature map {i} should have {channels} channels, got {feature.shape[1]}")
            if feature.shape[0] != features[0].shape[0]:
                raise ValueError(f"feature map {i} has batch {feature.shape[0]}, expected {features[0].shape[0]}")
        try:
            height, width = output_size
        except (TypeError, ValueError):
            raise ValueError(f"output_size must be (height, width), got {output_size!r}") from None
        if not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in (height, width)):
            raise ValueError(f"output_size must be positive integers, got {output_size!r}")

        x = features[-1]
        for block, skip in zip(self.blocks, reversed(features[:-1])):
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        x = F.interpolate(x, size=(height, width), mode="bilinear", align_corners=False)
        return torch.sigmoid(self.head(self.final_block(x)))
