# Colorization training CLI

**Production integration is pending.** COL-08 provides the command, training
orchestration, and recovery. Production training requires Member 2's decoder,
complete model, and final `configs/colorization.yaml`. The current YAML is an
empty placeholder. The command reports the missing model before opening the
training data or creating run outputs. Tests supply a fixture model directly to
the orchestrator's model factory boundary.

## Start training

From the repository root, use `python -m src.cli colorization-train --help` to
list the arguments. The following training commands become usable after the
production model is wired in. Prepare the dataset with `python -m src.cli clean`
with validation enabled. Put the selected Phase 1 checkpoint in `models/` as
described in the [encoder guide](colorization_encoder.md), or pass its location.

```bash
python -m src.cli colorization-train --config configs/colorization.yaml \
  --data-dir data/processed --device auto --epochs 10 --batch-size 32

python -m src.cli colorization-train --device cpu --epochs 1 --limit 8 \
  --batch-size 4 --num-workers 0 --checkpoint-dir models/colorization-smoke \
  --log-dir outputs/tensorboard/colorization-smoke
```

`--limit` caps both the train and validation splits at their first N images
before training starts. It runs real optimizer updates and computes real
validation loss on the smaller split. Use it to check that the pipeline runs.

## Settings

Explicit CLI flags override the YAML. A fresh run uses the built-in values
for keys omitted by both. It reads `configs/colorization.yaml` by default when
the file exists. An explicitly selected config must exist. YAML settings are
a flat mapping with the keys below. Relative paths from YAML or flags resolve
from the current working directory.

| CLI flag | YAML key | Built-in value |
| --- | --- | --- |
| `--data-dir` | `data_dir` | `data/processed` |
| `--phase-one-checkpoint` | `phase_one_checkpoint` | Selected Phase 1 checkpoint under `models/` |
| `--device` | `device` | `auto`, which chooses CUDA, MPS, then CPU |
| `--epochs` | `epochs` | 10 |
| `--batch-size` | `batch_size` | 32 |
| `--image-size` | `image_size` | 224 |
| `--num-workers` | `num_workers` | 0 |
| `--seed` | `seed` | 42 |
| `--checkpoint-dir` | `checkpoint_dir` | `models/colorization` |
| `--log-dir` | `log_dir` | `outputs/tensorboard/colorization` |
| `--limit` | `limit` | `null` (all train and validation images) |

Additional YAML keys are `freeze` and `augment` (both `true`), `loss` (`l1`
or `mse`), `optimizer` (`adamw` or `adam`), `lr` (0.001), `weight_decay`
(0.0001), `encoder_lr` (`null`), `scheduler` (`reduce_on_plateau` or
`null`), `factor` (0.5), and `patience` (3). The first listed choice is the
default. Set `freeze: false` to fine-tune the encoder. With fine-tuning, an
`encoder_lr` sets a separate rate for encoder weights. The checkpoint and
TensorBoard roots must be different directories.

## Outputs and recovery

Training seeds Python, NumPy, and PyTorch, then loads the Phase 1 EfficientNet-B0
encoder (COL-02). COL-01 creates aligned grayscale/RGB batches. The complete
model prepares grayscale for EfficientNet (COL-03) before reconstructing RGB.
COL-05 builds the loss, optimizer, and scheduler. COL-04 updates weights on the
train split and selects the best epoch by validation loss. The command opens
only these two splits. COL-06 writes checkpoints each epoch and streams metrics
to TensorBoard.

Each invocation gets a unique run folder under each output root. The checkpoint
folder contains `best.pth`, `latest.pth`, and, after training finishes,
`summary.json`. The summary includes the recorded model architecture, resolved
settings, encoder freeze mode, train/validation counts and dataset fingerprints,
Phase 1 checkpoint path and SHA-256, loss history, best epoch and validation loss,
and paths to the weights and TensorBoard events. Open TensorBoard with
`tensorboard --logdir outputs/tensorboard/colorization` or use your chosen log root.

```bash
python -m src.cli colorization-train \
  --resume models/colorization/<run-id>/latest.pth --epochs 10
```

Replace `<run-id>` with the saved folder name. If the checkpoint is from epoch 4,
this command starts at epoch 5 and runs through epoch 10. Omitting `--epochs`
uses the target stored in the checkpoint. Resume restores the saved settings,
and only the target epoch count can change. An explicit config or other flag
must match the saved values. The original data and Phase 1 checkpoint must be
available at their saved paths. New checkpoints, a summary, and a TensorBoard
curve with the combined history go into new run folders under the original
output roots. Previous checkpoints and logs remain available. Recovery starts
at completed epoch boundaries. As documented in the encoder guide, exact
reproduction also depends on backend, worker RNG, and deterministic operations.

## Member 2 integration

Provide the adapter
`src.models.colorization_model.build_colorization_model(encoder, *, image_size)`
for the complete model, or update `production_model_factory()` to call the
actual interface when it lands. Use the supplied COL-02 encoder instance and
expose it as `model.encoder` for optimizer grouping and freeze metadata.
The complete model's `forward(grayscale)` must apply
`prepare_colorization_input` once, extract the encoder features, and use its
decoder to produce floating-point RGB in `[0, 1]` at the requested image size.
Finalize Member 2's YAML, reconcile its settings with the CLI, and verify a
limited-data run and continuation with the actual model before marking
production integration complete.
