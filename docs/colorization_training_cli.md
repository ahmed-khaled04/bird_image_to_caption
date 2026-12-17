# Colorization training and reproducibility

Member 1 owns data pairing, the Phase 1 encoder and preprocessing,
training and model selection, optimization, recovery and tracking, the
production run, and training orchestration. The production U-Net decoder,
complete model, decoder tests, and YAML were integrated in
[Member 2's PR #18](https://github.com/ahmed-khaled04/bird_image_to_caption/pull/18).
The [production run record](colorization_col07.md) contains the exact settings,
metrics, checksums, and final verification. See the
[contribution record](colorization_member1_contributions.md) and
[discussion guide](colorization_discussion.md) for the individual tasks.

## Prepare the data and encoder

Use the [repository setup](../README.md#setup) and run the commands from the
repository root. Reuse the prepared CUB-200-2011 splits when available. To
prepare them from the source dataset, run:

```bash
python -m src.cli clean --out-dir data/processed --val-fraction 0.15 --seed 42
```

The project cleaning pipeline builds a class-stratified validation set out of
the original training data and supports dropping duplicate training copies
identified by image EDA. Colorization takes the saved split memberships as
input. The training CLI loads only `train` and `validation`. The training
loader shuffles samples and keeps the final partial batch. Validation keeps
the saved order, keeps all images, and uses deterministic geometry.

Download the [Phase 1 classifier checkpoint](https://drive.google.com/file/d/1yKKufpnz7FRn0g3lkTdcpsADXuF8t5GA/view).
Place it under `models/` with its original basename or pass
`--phase-one-checkpoint PATH`. Verify the SHA-256 against the
[artifact record](colorization_col07.md#artifacts) with `shasum -a 256 FILE`.
The loader checks the source run and 200-class head, strictly restores the
EfficientNet-B0 classifier, and extracts its five spatial stages. The
classifier's global pooling and classification head are omitted from
colorization.

## Architecture and data flow

`ColorizationDataset` converts each photo to RGB and applies spatial geometry
once. The training geometry uses a random rotation of up to 15°, random
resized crop (scale 0.5–1.0, aspect ratio 3:4–4:3), and a random horizontal
flip. Validation resizes the shorter edge to 256 and takes a 224 × 224 center
crop at the production image size. The transformed photo supplies both the
RGB target and its PIL `L` grayscale input, so every input pixel remains
aligned with its target. A batch contains float32 grayscale
`(B, 1, H, W)` and RGB `(B, 3, H, W)` values in `[0, 1]`.

`ColorizationModel.forward` calls `prepare_colorization_input` once. It
expands luminance to three channels for EfficientNet-B0 and normalizes each
channel using the Phase 1 ImageNet mean `(0.485, 0.456, 0.406)` and standard
deviation `(0.229, 0.224, 0.225)`. The normalized input is
`(B, 3, H, W)` with the original device and dtype. The RGB target stays in
`[0, 1]`.

| Encoder stride | Feature shape at 224 × 224 |
| --- | --- |
| 2 | `(B, 16, 112, 112)` |
| 4 | `(B, 24, 56, 56)` |
| 8 | `(B, 40, 28, 28)` |
| 16 | `(B, 112, 14, 14)` |
| 32 | `(B, 1280, 7, 7)` |

The decoder starts with the coarsest map, bilinearly upsamples to the next
skip map's dimensions, concatenates the maps along channels, and applies
two convolution–BatchNorm–ReLU layers per block. The four blocks have 256,
128, 64 and 32 output channels. A final resize to `(H, W)`, a 16-channel
block, a 1 × 1 convolution and sigmoid produce an RGB prediction
`(B, 3, H, W)` in `[0, 1]`. Skip connections carry spatial detail to
the higher-resolution decoder stages.

The production model has 4,007,548 frozen encoder parameters and 4,451,059
trainable decoder parameters. The encoder reuses features learned on
ImageNet and fine-tuned on CUB. Freezing disables gradient calculation for
its parameters and keeps its modules in evaluation mode during training.
This preserves the BatchNorm running statistics as well as the weights.
The decoder is initialized from scratch. The optional fine-tuning mode
enables encoder gradients and accepts a separate `encoder_lr`.

## Training and validation

1. Seed Python, NumPy, and PyTorch, including the training DataLoader's
   generator. Build the model on the selected device before the optimizer.
2. For each training batch, clear gradients, predict RGB, check the output
   against the target, compute the mean reconstruction loss, backpropagate,
   and step the optimizer. The production optimizer contains the decoder's
   trainable parameters.
3. Switch to evaluation mode and compute the same loss on validation under
   `torch.no_grad()`. For each split, weight each batch's mean by its image
   count before dividing by the number of images, so the short batch has
   the right contribution.
4. Save a best snapshot for a strictly smaller validation loss. Exact ties
   retain the earlier epoch. Step the scheduler on validation loss and
   record the rate for the next epoch.

Mean L1 averages `abs(prediction - target)` over all RGB values. It
penalizes errors linearly. MSE is the configurable squared-error alternative
and gives larger errors more weight. AdamW uses estimates of the gradient's
first and second moments to adapt each update and applies weight decay
separately. The production initial rate is 0.001 and weight decay is 0.0001.
ReduceLROnPlateau uses min mode with threshold zero, so any strictly lower
loss resets the counter. With patience 3, the fourth consecutive epoch
without improvement halves the rate for the following epoch.

## CLI commands

The unified `train --task colorization` command dispatches to the same
entry point as `colorization-train`. Use either command's `--help` for the
full flag list. This is the production training configuration and layout.

```bash
run_root="$PWD/outputs/tensorboard/colorization-production-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$run_root"
git rev-parse HEAD > "$run_root/git_commit.txt"
set -o pipefail
python -u -m src.cli train --task colorization --config configs/colorization.yaml \
  --device mps --batch-size 32 --num-workers 0 \
  --checkpoint-dir "$run_root/checkpoints" --log-dir "$run_root/events" \
  2>&1 | tee "$run_root/train.log"
```

For a small CPU smoke run, add `--device cpu --epochs 1 --limit 8
--batch-size 4 --num-workers 0` to the training command and choose smoke
output roots. The limit uses the first N examples of each active split.
The production run used the full splits.

Explicit flags override the flat YAML. Fresh runs read
[`configs/colorization.yaml`](../configs/colorization.yaml) by default.
Its values include 30 epochs and two workers. Built-in fallbacks for
omitted keys include 10 epochs and zero workers. `--device auto` chooses
CUDA, MPS, then CPU. The built-in paths are rooted at the repository,
while relative paths supplied explicitly are resolved from the working
directory. Output roots must differ.

## Checkpoints, TensorBoard and resume

Each invocation creates unique directories for recovery and logging.
`best.pth` stores the complete selected model, including the encoder.
`latest.pth` stores the most recent completed epoch, current and best
model states, optimizer and scheduler state, epoch history, metadata,
and RNG state for Python, NumPy, PyTorch CPU, the active accelerator,
and loader/sampler generators. Each checkpoint is written via a
temporary file and atomic replacement. Latest is published first so it
can recover the run if a later write fails.

```bash
python -m src.cli train --task colorization \
  --resume /absolute/path/to/latest.pth --epochs 30
tensorboard --logdir "$run_root/events" --host 127.0.0.1 --port 6006
```

The resume example applies to a checkpoint before epoch 30. The epoch goal
is total, so resuming from epoch 12 starts at epoch 13. Omitting
`--epochs` uses the saved goal. The CLI restores saved settings and accepts a
changed epoch goal. The original data and Phase 1 checkpoint must be present
at the saved paths. Continuation writes to new run folders under the saved
roots and replays completed epochs into the new event log. A partial epoch
is repeated from the previous completed checkpoint.

Open TensorBoard at <http://localhost:6006>. The default log root is
`outputs/tensorboard/colorization`. Scalars include train and validation loss,
running best loss and epoch, epoch duration, and each parameter group's LR used
and LR for the next epoch. Text records settings, checkpoint paths and the
resume source. A successful run writes `summary.json` next to the checkpoints,
including resolved settings, the architecture, split counts and fingerprints,
Phase 1 SHA-256, full history, selected epoch and artifact paths.

## Member 2 handoff and limits

Download the selected `best.pth` and evidence ZIP from the
[artifact record](colorization_col07.md#artifacts). The merged prediction
entry point loads the whole model from the selected checkpoint.

```bash
python -m src.cli predict --task colorization --device cpu \
  --checkpoint /path/to/best.pth --image /path/to/bird.jpg --output bird_colorized.png
```

For programmatic integration, call
`src.colorization_predict.load_colorization_model(checkpoint, device)`.
It rebuilds the network, loads weights strictly, and returns the model in
evaluation mode and its configured image size. Use the deterministic resize
and crop, make a float grayscale batch in `[0, 1]`, and run the model under
`torch.inference_mode()`. The selected checkpoint contains the encoder weights
needed by this path. Held-out test PSNR, MAE and qualitative results are in
the [evaluation and failure analysis](colorization_evaluation.md).

Production training is verified on Apple MPS and checkpoint loading on CPU.
CUDA execution for this colorization run is unverified. Bitwise reproduction
depends on the software, hardware, data order, and deterministic operations.
The persisted RNG state excludes persistent-worker and custom transform
generators, so a multi-worker continuation may differ from an uninterrupted
run. Grayscale can correspond to multiple plausible colors. L1 rewards
agreement with the available RGB reference and can favor muted predictions
where the color is ambiguous. The validation results characterize the CUB
run at 224 × 224. Generalization and visual quality still require Member 2's
evaluation.
