# Production colorization run and verification

COL-07 trained the production model. COL-09 rechecked its evidence on the current
implementation. See the [training guide](colorization_training_cli.md) for
setup, commands, architecture, and recovery.

## Run record

| Item | Recorded value |
| --- | --- |
| Training revision | [`681f3217f64d69356b1e638c935da725a7cc1903`](https://github.com/ahmed-khaled04/bird_image_to_caption/commit/681f3217f64d69356b1e638c935da725a7cc1903), clean checkout |
| Run ID | `colorization_20261216T134139Z_84424354e14047ac8ff6ddae24a76b91` |
| Train split | 5,088 images, Hugging Face fingerprint `d8abcbff3b0f2575` |
| Validation split | 898 images, fingerprint `05b302b03bd18fbd` |
| Hardware and software | Apple M5 Pro, 16-core GPU, 24 GiB unified memory, PyTorch 2.15.0 with MPS |
| Data and RNG | 224 × 224, batch size 32, zero DataLoader workers, seed 42, full splits |
| Augmentation | Training-only random rotation, resized crop, and horizontal flip |
| Optimization | Frozen encoder, mean RGB L1, AdamW at 0.001 with weight decay 0.0001, ReduceLROnPlateau in min mode with factor 0.5, patience 3, threshold 0 |
| Completed epochs | 30 of 30 |
| Selected epoch and validation L1 | **30**, **0.046546394** (stored value `0.0465463936859887`) |
| Time | 973.45 seconds total (16 min 13.5 s rounded), 31.5–33.0 seconds per epoch |
| Peak sampled MPS driver memory | 3.30 GiB at one-second sampling intervals |

The Phase 1 source is `efficientnet_b0_tuned_20`, a 200-class EfficientNet-B0
classifier saved at its epoch 18. The preceding MPS smoke run used 64 real
images per split at batch size 32. It resumed from epoch 1 to epoch 2,
preserved the encoder, and wrote both epochs to the resumed TensorBoard log.
COL-07 also recorded 91 passing colorization tests. [COL-07 PR](https://github.com/ahmed-khaled04/bird_image_to_caption/pull/19)

## Artifacts

| Artifact | SHA-256 |
| --- | --- |
| [Production `best.pth`](https://drive.google.com/file/d/1YksCsrAe7zQ8IBVPSBV9C22CKQIJ-atp/view?usp=drivesdk) | `6d31ce11b8956078eb74e02a4e41d880ec8d7c3fabaa3c6b524bafecb5ce34c0` |
| Production `latest.pth` (local recovery file) | `eb43e4545a4f99cf3f8f2ee8dee18df0b5ff730a0d2ec6f34fe200ae2e080038` |
| `summary.json` (local and in evidence ZIP) | `3c3ecd1fa03219fdf7d530d5e3f5656430497028d0209c885f6a815942febbe8` |
| [Phase 1 classifier checkpoint](https://drive.google.com/file/d/1yKKufpnz7FRn0g3lkTdcpsADXuF8t5GA/view) | `2a444422f659f0a608b810f1491555972ce33f224996b3e567353402813b6ed0` |
| [Experiment evidence ZIP](https://drive.google.com/file/d/1ifT3Ndn-v91G1X1cfRddOx2NLWIZwA7d/view?usp=drivesdk) | `3644589b9e9a04803868f2b17b2d9f8ae073407fa92a47a4101bd58cba7f5419` |

The [shared Drive folder](https://drive.google.com/drive/folders/1GqKwLSrK_stsEisUMp9p3SuTVwfu-x5t)
contains the selected checkpoint and the ZIP. The ZIP contains the
full-precision `history.csv`, `training_curves.png`, TensorBoard events, resolved
settings and history in `summary.json`, `provenance.json`, console and memory
logs, the recorded command, and the original `verify_and_export.py` verifier.
Its saved paths describe the training machine. On that checkout, call
the verifier's `verify_checkpoints(summary)` and `verify_events(summary)`
directly to recheck the artifacts. On another machine, use the checkpoints and
events at their local paths while preserving the original metadata for the
equality check.

## COL-09 audit

| Area | Verification |
| --- | --- |
| Dataset and split isolation | The saved counts and fingerprints matched the two prepared splits. All 5,986 images decoded successfully. Within each split and across the two splits, IDs, filenames, encoded-image SHA-256 and decoded RGB pixel hashes were unique. The training CLI opens only train and validation. Existing CLI tests cover a deliberately unreadable test split. |
| Pairing and grayscale | Reviewed shared geometry, PIL luminance conversion, three-channel expansion and Phase 1 normalization. Regression coverage checks pairing, dtype, range, shapes and frozen and trainable encoder integration. |
| Checkpoint provenance and freeze | Local SHA-256 values for the selected checkpoint, Phase 1 checkpoint and evidence ZIP matched Google Drive metadata for the recorded file IDs. The local latest and summary matched the original provenance, and the archived summary was byte-identical. Every encoder parameter and buffer in best and latest matched the strictly restored Phase 1 source exactly. |
| Training, loss, optimizer and scheduling | Reviewed sample-weighted means, train-only gradient updates, validation in evaluation mode, decoder-only AdamW parameter groups and the validation-driven scheduler. The decoder head differed from its initialization. |
| Selection, loading and recovery | Reran the COL-07 verifier against the saved run. All 30 epoch records matched between summary and latest. Epoch 30 was the minimum validation loss. Its best weights exactly matched the selected snapshot in latest. Both checkpoints loaded strictly and the current prediction loader produced finite `(1, 3, 224, 224)` RGB in `[0, 1]` from a synthetic grayscale batch on CPU. Recovery coverage uses the original MPS smoke evidence and the final regression suite. |
| Tracking, CLI and reproducibility | Reran the TensorBoard comparison for train/validation loss, epoch time and the used/next learning rates across all 30 epochs. Reviewed summary metadata, YAML and flag precedence, fresh and resumed settings, and the unified CLI routes. Corrected the documented augmentation and training defaults. |

The repository regression command ran 275 tests with 273 passes, including all
91 colorization tests, and two expected attention-decoder skips.

```bash
python -m unittest discover -s tests -v
```

The test split was kept out of this verification, and the full 30-epoch run
was reused.

## Reading the curves

The largest drop was early. Train L1 went from 0.083029 to 0.040885 and
validation L1 went from 0.059315 to 0.046546. Validation fluctuated as gains
got smaller. The scheduler reduced the learning rate after epochs 21 and 26,
so epochs 22 and 27 used 0.0005 and 0.00025 respectively. The final train and
validation gap is a reason to look at held-out performance and visual examples
during Member 2's evaluation. The training curve averages augmented images
while the decoder is changing, and validation uses deterministic crops and
end-of-epoch weights.
