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

## DataLoader to encoder

`build_colorization_dataloaders` applies the split's spatial transform before
creating each aligned pair. It yields a float32 grayscale batch `(B, 1, H, W)`
and a float32 RGB target `(B, 3, H, W)`, both in `[0, 1]`.

EfficientNet-B0's first convolution has weights for three input channels.
`prepare_colorization_input` repeats each grayscale value across three channels
and applies `(value - mean) / std` with the same per-channel ImageNet statistics
used in Phase 1. The repeated values are identical before normalization. The
different channel statistics put them on the scale the encoder was trained with.
The result is `(B, 3, H, W)` on the input's device and with its floating-point
dtype. Preparation leaves image geometry intact.

```python
from src.data.loaders import build_colorization_dataloaders
from src.data.transforms import prepare_colorization_input
from src.models.colorization_encoder import ColorizationEncoder

# splits is the prepared CUB DatasetDict.
loaders = build_colorization_dataloaders(splits, image_size=224)
encoder = ColorizationEncoder(freeze=True).to(device)

grayscale, rgb_target = next(iter(loaders["train"]))
features = encoder(prepare_colorization_input(grayscale.to(device)))
rgb_target = rgb_target.to(device)  # Keep [0, 1] RGB values for the colorization loss.
```

Use the same preparation during evaluation and inference. For standalone
inference, resize and crop as needed before supplying a batched grayscale
tensor in `[0, 1]`. Match the encoder device and input dtype.

Use `freeze=True` to keep weights and BatchNorm running statistics fixed even
when a parent model enters training mode. For fine-tuning, construct the encoder
with `freeze=False`, include its parameters in the optimizer, and keep autograd
enabled during the training forward pass. For evaluation or inference, use
`encoder.eval()` with `torch.inference_mode()`.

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

## Training integration

The complete model's `forward(grayscale)` accepts the loader's raw
`(B, 1, H, W)` float32 batch. It calls `prepare_colorization_input` once,
extracts encoder features once, and runs decoder reconstruction once to return
`(B, 3, H, W)` RGB predictions against targets in `[0, 1]`. The trainer passes
grayscale through directly and requires the prediction and target shapes to match.

Use `src.experiment.pick_device()` to select CUDA, MPS, or CPU. Seed PyTorch
before constructing the model, and pass the same seed to
`build_colorization_dataloaders` for shuffle and worker seeding. Move the
complete model to the selected device before constructing an optimizer for its
trainable parameters. Call
`src.training.colorization.fit(model, loaders, loss_fn, optimizer, device, epochs, seed=seed)`
with a loss that returns a scalar batch mean, such as `torch.nn.L1Loss()`.

The trainer reads the `train` and `validation` splits. Its history contains both
losses and elapsed seconds for each epoch. The result also includes the
one-based best epoch, its validation loss, and an independent in-memory state
dictionary. To use the selected weights, call
`model.load_state_dict(result["best_state"])`.

## Optimization settings

Use the builders in `src.training.colorization_optimization` after moving the
model to its training device. These settings are proposed for the final
colorization configuration. The builders accept Python arguments.

| Setting | Default | Supported values and purpose |
| --- | --- | --- |
| Loss name | `l1` | `l1` or `mse`, both with mean reduction over all RGB values. |
| Optimizer name | `adamw` | `adamw` or `adam`. Both adapt the update per parameter using gradient averages. |
| `lr` | `0.001` | Positive finite learning rate shared by trainable parameters by default. This matches the project's initial rate for newly trained layers. |
| `weight_decay` | `0.0001` | Non-negative finite coefficient. AdamW applies this small shrinkage directly to the weights, separately from the gradient update. Use zero to disable decay. |
| `encoder_lr` | `None` | Optional positive finite rate for the trainable parameters of the supplied `encoder` module. For fine-tuning, a smaller rate can limit changes to pretrained features. |
| Scheduler name | `reduce_on_plateau` | ReduceLROnPlateau in minimum mode. Pass `name=None` to disable it. |
| `factor` | `0.5` | A finite multiplier strictly between zero and one. The default halves each group's rate. |
| `patience` | `3` | A non-negative integer. Three stagnant epochs are tolerated, and the fourth triggers a reduction. Any strictly lower validation loss resets the count. |

L1 measures the mean absolute difference between predicted and target RGB
values. It is the baseline because its penalty grows linearly with the error,
so a few large color errors have less influence than under MSE. MSE averages
squared errors and gives large errors more influence relative to small ones.
Both losses require matching floating-point RGB tensors shaped
`(B, 3, H, W)` with values in `[0, 1]`.

```python
from src.training.colorization import fit
from src.training.colorization_optimization import build_loss, build_optimizer, build_scheduler

loss_fn = build_loss()
optimizer = build_optimizer(model)
scheduler = build_scheduler(optimizer)
result = fit(model, loaders, loss_fn, optimizer, device, epochs, seed=seed, scheduler=scheduler)
```

For a separate fine-tuning rate, pass the model's encoder module as
`encoder` and a rate such as `encoder_lr=0.0001` to `build_optimizer`.
Only parameters with `requires_grad=True` enter the optimizer. With a frozen
encoder, the remaining parameters use the base learning rate.

The scheduler steps after validation using only validation loss, which
measures reconstruction on held-out images. Each history entry includes
`learning_rates` in optimizer group order after scheduling. These values
are the rates available for the next epoch. With scheduling disabled, history
still records the current learning rates. The builders return standard
PyTorch optimizer and scheduler objects with `state_dict()` and
`load_state_dict()` methods for future checkpoint restoration. Restoration
will need matching optimizer groups in the same order and a scheduler
constructed against that optimizer.
