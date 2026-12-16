# COL-07 production colorization training

## Readiness

The run started from main at `681f3217f64d69356b1e638c935da725a7cc1903`. PR #18
integrated the production U-Net and configuration, following PRs #10–#16 for
the dataset, encoder, preprocessing, training loop, optimizer and scheduler,
checkpoints, and CLI. PR #18 reported 253 passing tests, two skips, and an
eight-image-per-split production smoke run that resumed from epoch 1 to epoch 2.

The processed CUB dataset was already available locally. Only the train and
validation directories were opened. Counts and Hugging Face dataset fingerprints
from the full split loader:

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

Training status and checkpoint verification will be recorded after the full
run finishes.
