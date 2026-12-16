# COL-07 production colorization training

## Readiness

The run started from main at `681f3217f64d69356b1e638c935da725a7cc1903`. PR #18
integrated the production U-Net and configuration, following PRs #10–#16 for
the dataset, encoder, preprocessing, training loop, optimizer and scheduler,
checkpoints, and CLI. PR #18 reported 253 passing tests, two skips, and an
eight-image-per-split production smoke run that resumed from epoch 1 to epoch 2.

The processed CUB dataset was already available locally. Only the train and
validation directories were opened. Counts and Hugging Face dataset fingerprints
from the full split loader.

| Split | Images | Fingerprint |
| --- | ---: | --- |
| Train | 5,088 | `d8abcbff3b0f2575` |
| Validation | 898 | `05b302b03bd18fbd` |

The selected Phase 1 checkpoint is `efficientnet_b0_tuned_20`, saved at
classifier epoch 18. The CLI strictly restored the 200-class EfficientNet-B0
classifier before extracting its backbone. The local SHA-256 matched the
[original Google Drive file](https://drive.google.com/file/d/1yKKufpnz7FRn0g3lkTdcpsADXuF8t5GA/view)
metadata: `2a444422f659f0a608b810f1491555972ce33f224996b3e567353402813b6ed0`.

The production model uses 4,007,548 frozen encoder parameters to extract five
feature maps from each grayscale image. The U-Net decoder upsamples those maps,
combines them with skip connections, and predicts RGB. Its 4,451,059 parameters
are trainable. The frozen encoder stays in evaluation mode so its BatchNorm
statistics are preserved during training.

## Local MPS smoke test

The Apple M5 Pro MacBook Pro has a 16-core GPU and 24 GiB of unified memory.
PyTorch 2.15.0 detected both MPS and CPU. CUDA was unavailable. MPS reported a
17.76 GiB recommended working set, and the volume had 547 GiB free at preflight.
A production smoke run at batch size 32 used 64 real images per split and
published epoch 1 in about four seconds. Resuming through the training CLI
produced epoch 2. The optimizer updated decoder weights and preserved every
encoder parameter and buffer exactly. The training loop accepted matching
RGB shapes at 224 × 224 and finite L1 losses. The resumed TensorBoard events
contained both epochs.

| Smoke epoch | Train L1 | Validation L1 |
| --- | ---: | ---: |
| 1 | 0.216291 | 0.202593 |
| 2 | 0.179327 | 0.197449 |

Smoke artifacts are under the ignored `outputs/tensorboard/col-07-mps-smoke-*`
root. The full production run has its own checkpoint and TensorBoard roots.

## Reproduce the full run

From the repository root, use the existing processed CUB data and verified
Phase 1 checkpoint in their default locations. All settings come from
`configs/colorization.yaml` except the explicit device, worker count, and
output directories. The local MPS run uses zero workers to keep image loading
in the main process. On a host with CUDA, set `device=cuda` and `workers=2`.
Use the same batch size of 32 if it fits on that host.

```bash
device=mps
workers=0
run_root="$PWD/outputs/tensorboard/col-07-production-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$run_root"
git rev-parse HEAD > "$run_root/git_commit.txt"
set -o pipefail
python -u -m src.cli colorization-train --config configs/colorization.yaml \
  --device "$device" --batch-size 32 --num-workers "$workers" \
  --checkpoint-dir "$run_root/checkpoints" --log-dir "$run_root/events" \
  2>&1 | tee "$run_root/train.log"
```

The baseline runs 30 epochs over all 5,088 training and 898 validation images.
It uses 224 × 224 images, training flips, seed 42, a frozen encoder, L1
reconstruction loss, and AdamW with learning rate 0.001 and weight decay
0.0001. ReduceLROnPlateau watches validation loss with factor 0.5 and patience
3. The lowest validation L1 selects `best.pth`. A tie retains the earlier
epoch.

Resume from the most recent published `latest.pth`. The CLI restores the
original settings and writes a new directory with the combined history under
the existing roots.

```bash
python -u -m src.cli colorization-train --resume /absolute/path/to/latest.pth --epochs 30
tensorboard --logdir "$run_root/events" --host 127.0.0.1 --port 6006
```

## Verified production results

Run `colorization_20261216T134139Z_84424354e14047ac8ff6ddae24a76b91` completed all 30 epochs on the
Apple M5 Pro GPU through MPS using PyTorch 2.15.0. The full run took
16 minutes 13.5 seconds including initialization and checkpoint writes.
Epochs took 31.5–33.0 seconds.
MPS driver memory peaked at 3.30 GiB
in one-second samples. The full run finished without interruption.

The training checkout was clean at `681f3217f64d69356b1e638c935da725a7cc1903`.
Both full-run checkpoints strictly restored the production model. The best
weights matched the selected snapshot stored in the recovery checkpoint.
In both checkpoints every frozen encoder parameter and buffer matched the
Phase 1 source exactly. The 91 colorization unit tests passed.

The best checkpoint is from **epoch 30**, with validation
L1 **0.046546394**. That value is the minimum across all
30 validation epochs. The training CLI used only the train and validation
splits. Held-out test evaluation is Member 2's task.

| Artifact | SHA-256 |
| --- | --- |
| `best.pth` | `6d31ce11b8956078eb74e02a4e41d880ec8d7c3fabaa3c6b524bafecb5ce34c0` |
| `latest.pth` | `eb43e4545a4f99cf3f8f2ee8dee18df0b5ff730a0d2ec6f34fe200ae2e080038` |
| `summary.json` | `3c3ecd1fa03219fdf7d530d5e3f5656430497028d0209c885f6a815942febbe8` |

### Member 2 handoff

The [shared Drive folder](https://drive.google.com/drive/folders/1GqKwLSrK_stsEisUMp9p3SuTVwfu-x5t) contains the verified
[`best.pth`](https://drive.google.com/file/d/1YksCsrAe7zQ8IBVPSBV9C22CKQIJ-atp/view?usp=drivesdk) and
[experiment evidence ZIP](https://drive.google.com/file/d/1ifT3Ndn-v91G1X1cfRddOx2NLWIZwA7d/view?usp=drivesdk). The ZIP includes
`summary.json`, the resolved settings, provenance, the full loss and learning
rate history in CSV, PNG curves, TensorBoard events, and memory and console logs.
The ZIP and checkpoint were verified against Google Drive's SHA-256 metadata.

Member 2 can load `best.pth` using `load_colorization_checkpoint` from
`src.training.colorization_checkpoints`. Build the production model around
the verified Phase 1 encoder, then load the returned `model_state` with
`strict=True` and switch to evaluation mode. `latest.pth` is the local
recovery checkpoint.

### Epoch history

Losses are mean absolute RGB reconstruction errors on the 0–1 channel scale.
The next learning rate is the value after the validation scheduler step.
The TensorBoard loss, learning-rate, and duration values were checked against
the saved run summary for every epoch.

| Epoch | Train L1 | Validation L1 | LR used | Next LR | Seconds |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.083029 | 0.059315 | 0.001000 | 0.001000 | 33.03 |
| 2 | 0.059859 | 0.055386 | 0.001000 | 0.001000 | 32.05 |
| 3 | 0.056857 | 0.052541 | 0.001000 | 0.001000 | 32.23 |
| 4 | 0.056204 | 0.053089 | 0.001000 | 0.001000 | 32.20 |
| 5 | 0.054847 | 0.051161 | 0.001000 | 0.001000 | 32.23 |
| 6 | 0.053907 | 0.050153 | 0.001000 | 0.001000 | 32.27 |
| 7 | 0.052683 | 0.050261 | 0.001000 | 0.001000 | 32.37 |
| 8 | 0.052019 | 0.049626 | 0.001000 | 0.001000 | 32.43 |
| 9 | 0.051507 | 0.048850 | 0.001000 | 0.001000 | 32.82 |
| 10 | 0.050942 | 0.049500 | 0.001000 | 0.001000 | 32.66 |
| 11 | 0.050085 | 0.048275 | 0.001000 | 0.001000 | 32.21 |
| 12 | 0.048983 | 0.048703 | 0.001000 | 0.001000 | 32.08 |
| 13 | 0.048115 | 0.048267 | 0.001000 | 0.001000 | 32.09 |
| 14 | 0.047523 | 0.047955 | 0.001000 | 0.001000 | 32.09 |
| 15 | 0.047130 | 0.047779 | 0.001000 | 0.001000 | 32.14 |
| 16 | 0.046839 | 0.048140 | 0.001000 | 0.001000 | 32.06 |
| 17 | 0.046823 | 0.047608 | 0.001000 | 0.001000 | 32.07 |
| 18 | 0.045992 | 0.047616 | 0.001000 | 0.001000 | 32.10 |
| 19 | 0.045691 | 0.047937 | 0.001000 | 0.001000 | 32.22 |
| 20 | 0.045403 | 0.047757 | 0.001000 | 0.001000 | 32.26 |
| 21 | 0.044820 | 0.048044 | 0.001000 | 0.000500 | 32.18 |
| 22 | 0.043276 | 0.046625 | 0.000500 | 0.000500 | 32.22 |
| 23 | 0.042998 | 0.046832 | 0.000500 | 0.000500 | 32.12 |
| 24 | 0.042730 | 0.046922 | 0.000500 | 0.000500 | 32.09 |
| 25 | 0.042319 | 0.047300 | 0.000500 | 0.000500 | 32.06 |
| 26 | 0.042340 | 0.046667 | 0.000500 | 0.000250 | 32.07 |
| 27 | 0.041417 | 0.046619 | 0.000250 | 0.000250 | 32.08 |
| 28 | 0.041240 | 0.046784 | 0.000250 | 0.000250 | 31.86 |
| 29 | 0.041067 | 0.046592 | 0.000250 | 0.000250 | 31.47 |
| 30 | 0.040885 | 0.046546 | 0.000250 | 0.000250 | 31.47 |
