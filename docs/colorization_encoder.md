# Colorization encoder

COL-02 reuses the EfficientNet-B0 backbone from the selected Phase 1 bird
classifier, `efficientnet_b0_tuned_20`. The backbone turns an image into feature
maps that retain where visual details occur. The decoder can use the finer maps
as skip connections and the coarsest map as its starting point.

## Checkpoint and usage

Download the exact `efficientnet_b0_efficientnet_b0_tuned_20_20261101T171838097211Z_447a2e7fc69a4f978c0f84a57505b2f3_best.pth`
file from the [Best Model folder in Google Drive](https://drive.google.com/drive/folders/1wZ60LQHVWJgJtRCqEhJtcy2EJCAfM6gC)
and place it under `models/`. Pass `checkpoint_path` for a relocated copy.
The loader checks the run and architecture, then strictly restores the full
classifier before extracting its trained stages. The colorization forward pass
contains only those stages. This preserves the spatial grid that global average
pooling would collapse before the classification layer.

```python
import torch
from src.models.colorization_encoder import ColorizationEncoder

encoder = ColorizationEncoder(freeze=True)
images = torch.zeros(1, 3, 224, 224)  # example tensor for an interface check
with torch.inference_mode():
    features = encoder(images)
```

Use `freeze=True` to keep weights and BatchNorm running statistics fixed, even
when a parent model enters training mode. Use `freeze=False` to let the training
optimizer fine-tune the backbone from the same checkpoint. The caller handles
input preparation, including grayscale conversion to three channels and the
Phase 1 normalization, in COL-03.

## Decoder interface

`encoder(images)` returns a list ordered from finest to coarsest. The table
gives the shapes for a 224 × 224 input. The `out_channels` and `strides`
attributes expose the same stage order in code.

| List index | Channels | Stride | Tensor shape |
| --- | ---: | ---: | --- |
| 0 | 16 | 2 | `(B, 16, 112, 112)` |
| 1 | 24 | 4 | `(B, 24, 56, 56)` |
| 2 | 40 | 8 | `(B, 40, 28, 28)` |
| 3 | 112 | 16 | `(B, 112, 14, 14)` |
| 4 | 1280 | 32 | `(B, 1280, 7, 7)` |
