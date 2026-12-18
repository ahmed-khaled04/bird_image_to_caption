# From Pixels to Language: bird classification, colorization and captioning

One visual encoder, three tasks on CUB-200-2011. A CNN is trained to classify 200 bird species, then reused,
frozen, to colorize grayscale photos and to write captions. The final code runs through `python -m src.cli`;
notebooks contain experiments only. The full write-up is [the report](report/main.pdf).

| Task | Final model | Test score (5,794 images) | Details |
|---|---|---|---|
| Classification | EfficientNet-B0, fine-tuned and tuned | 78.24% accuracy | [Milestone 1 results](#milestone-1-results) |
| Colorization | U-Net decoder on the frozen encoder | 24.14 dB PSNR, 0.0474 MAE | [Colorization](#colorization-training-and-handoff) |
| Captioning | GRU decoder on the frozen encoder, beam search | 0.779 CIDEr, 0.682 BLEU-4 | [Decoder comparison](#decoder-comparison-and-final-model) |

Start with [Setup](#setup), then [Train and predict for every task](#train-and-predict-for-every-task).
[Benchmarks](#benchmarks) compares the three models with published and open-source ones.

## Milestone 1 results

The final classifier is **fine-tuned EfficientNet-B0 with the tuned settings, trained for 20
epochs** (`efficientnet_b0_tuned_20`). It was chosen on validation accuracy and then scored
once on the test split:

| Test split (5,794 images) | Score |
|---|---|
| Accuracy | 78.24% |
| Top-5 accuracy | 94.67% |
| Macro precision | 79.23% |
| Macro recall | 78.32% |
| Macro F1 | 78.17% |

Its best validation accuracy is 80.96%. Evidence is in `outputs/final_test/`. All runs on the
same 898-image validation split:

| Run | Epochs | Best validation accuracy | Record |
|---|---|---|---|
| EfficientNet-B0 fine-tuned, tuned settings (**final**) | 20 | 80.96% | `outputs/tables/transfer_runs/efficientnet_b0_tuned_20.json` |
| EfficientNet-B0 fine-tuned, default settings | 20 | 80.85% | `notebooks/20-epoch-EfficientNet.ipynb` |
| EfficientNet-B0 fine-tuned, default settings | 10 | 80.62% | `outputs/tables/transfer_runs/efficientnet_b0_finetune.json` |
| EfficientNet-B0 fine-tuned, cosine learning rate | 20 | 80.29% | `notebooks/efficientnet_b0_cosine_scheduler.ipynb` |
| EfficientNet-B0 fine-tuned, tuned settings | 10 | 79.73% | `outputs/tables/transfer_runs/efficientnet_b0_tuned.json` |
| EfficientNet-B0 frozen | 10 | 77.95% | `outputs/tables/transfer_runs/efficientnet_b0_frozen.json` |
| ResNet-50 fine-tuned | 10 | 75.72% | `outputs/tables/transfer_runs/resnet50_finetune.json` |
| ResNet-18 fine-tuned | 10 | 75.72% | `outputs/tables/transfer_runs/resnet18_finetune.json` |
| ResNet-50 frozen | 10 | 63.14% | `outputs/tables/transfer_runs/resnet50_frozen.json` |
| ResNet-18 frozen | 10 | 61.80% | `outputs/tables/transfer_runs/resnet18_frozen.json` |
| Scratch CNN | 30 | 30.51% | `outputs/tables/transfer_runs/scratch.json` |

Tuning gave no clear gain: the final model is one validation image ahead of the default
settings at 20 epochs, and the same default settings scored 78.73% in a Colab rerun of the
10-epoch run (`notebooks/all_models.ipynb`), so differences of 1-2 points are within
run-to-run variation. An earlier test of the 10-epoch default run scored 77.08%
(`outputs/tables/evaluation/final_test_metrics.csv`); its weights are missing.

## Setup

Use Python 3.12. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m src.cli --help
```

On Windows, activate with `.venv\Scripts\activate` instead of the `source` line.

`requirements-tested.txt` records the exact packages in the verified Python 3.12.15 macOS
Apple Silicon environment. On a matching platform, use
`python -m pip install -r requirements-tested.txt` instead of the general requirements.
Other platforms should use the general requirements and their appropriate PyTorch build.
Training automatically chooses CUDA, then Apple MPS, then CPU. Prediction defaults to CPU;
evaluation defaults to automatic selection. Use `--device cpu` for portable evaluation.

## Colorization training and handoff

Member 1 completed the production run on Apple MPS. Epoch 30 of 30 had the
lowest validation L1, **0.046546394**. On the held-out test split it scores
**24.14 dB PSNR and 0.0474 MAE** (left gray: 22.96 dB and 0.0578); see the
[evaluation and failure analysis](docs/colorization_evaluation.md). The production training settings, checkpoint
SHA-256, Google Drive artifacts, and final verification are recorded here.
[Production run and artifacts](docs/colorization_col07.md)

From the repository root, prepare the data and install the Phase 1 checkpoint
as described in the [training and reproducibility guide](docs/colorization_training_cli.md).
The following command uses the production configuration on Apple MPS.

```bash
python -m src.cli train --task colorization --config configs/colorization.yaml --device mps --num-workers 0
tensorboard --logdir outputs/tensorboard/colorization --host 127.0.0.1 --port 6006
```

To score a checkpoint and save comparison figures:

```bash
python -m src.cli evaluate --task colorization --checkpoint /path/to/best.pth --split test
```

For one-image prediction, download the selected `best.pth` and use the
prediction command below. See the [discussion guide](docs/colorization_discussion.md)
and [Member 1 contribution record](docs/colorization_member1_contributions.md)
for the task walkthrough and PR history.

## Train and predict for every task

One `train` and one `predict` command cover the three tasks; `--task` picks the task. Both need the
cleaned data from [Prepare data and inspect it](#prepare-data-and-inspect-it) and the Milestone 1
encoder weights under `models/` (see [Recover trained weights](#recover-trained-weights)).

```bash
python -m src.cli train --task classification --config configs/transfer.yaml
python -m src.cli train --task colorization --config configs/colorization.yaml
python -m src.cli train --task caption --config configs/lstm.yaml
```

Every option after `--task` goes to that task's own training command, which stays available on its own:

| Task | Same as | Config | Options |
|---|---|---|---|
| `classification` | `python -m src.cli transfer` | `configs/transfer.yaml` (default) | [Train classifiers](#train-classifiers) |
| `colorization` | `python -m src.cli colorization-train` | `configs/colorization.yaml` (default) | [colorization guide](docs/colorization_training_cli.md) |
| `caption` | `python -m src.captioning` | required: `configs/lstm.yaml`, `gru.yaml`, `lstm_attention.yaml`, `gru_attention.yaml` or `transformer.yaml` | `train --task caption --help` |

`python -m src.cli train --task <task> --help` lists a task's options. For example, a one-epoch caption
check on 32 images is `python -m src.cli train --task caption --config configs/gru.yaml --limit 32 --epochs 1`.
`configs/cls.yaml` trains only the final classifier (see the command at its top); `configs/caption.yaml` is an
empty placeholder, so use a decoder's config for captions.

Run one trained model on one image, without loading the dataset (`FINAL_CHECKPOINT` is assigned in
[Recover trained weights](#recover-trained-weights)):

```bash
python -m src.cli predict --task classification --checkpoint "$FINAL_CHECKPOINT" --image bird.jpg
python -m src.cli predict --task caption --checkpoint models/caption_<run>_best.pth --image bird.jpg
python -m src.cli predict --task colorization --checkpoint models/colorization/<run_id>/best.pth --image bird.jpg
```

| Task | Checkpoint | Output | Task options |
|---|---|---|---|
| `classification` (default) | a classifier `.pth` | top-k species as JSON; `--output` saves it | `--top-k`, `--labels` |
| `caption` | a `caption_*_best.pth` | the caption as JSON; `--output` saves it | `--beam-size` (1 = greedy), `--max-len`, `--encoder-checkpoint` |
| `colorization` | `best.pth` or `latest.pth` of a colorization run | the colorized PNG plus a grayscale, colorized and original comparison, in `outputs/predictions/` or `--output` | none |

All three take `--device` (default `cpu`). A caption checkpoint records which Milestone 1 encoder its
decoder was trained with, so only `--checkpoint` is needed; pass `--encoder-checkpoint` if that file moved.
A colorization checkpoint holds the whole model, so it needs no other file.

## Prepare data and inspect it

The loader downloads `Multimodal-Fatima/CUB_train` and `Multimodal-Fatima/CUB_test` into
`data/hf_cache/`. The first download requires internet access and disk space for the raw
cache and processed copies. Existing cached data can be reused.

```bash
python -m src.cli eda --part summary
python -m src.cli eda --part images
python -m src.cli eda --part classes
python -m src.cli eda --part captions
python -m src.cli clean --out-dir data/processed --val-fraction 0.15 --seed 42
python -m src.cli augment --seed 0
```

Run image EDA before cleaning so `outputs/tables/duplicate_pairs.csv` identifies training
images to drop. Cleaning splits/normalizes captions, removes identified duplicate training
images, stratifies the train/validation split, and preserves the original test set.
The reviewed data has 5,088 training, 898 validation, and 5,794 test images. Training uses
RGB conversion, augmentation, and ImageNet normalization. Evaluation uses deterministic
RGB conversion, resize, center crop, and the same normalization.

Datasets are Git-ignored. Rebuild `data/processed/` with `clean` on another machine.

## Train classifiers

Train all seven settings from `configs/transfer.yaml` into a fresh output directory:

```bash
python -m src.cli transfer --config configs/transfer.yaml --data-dir data/processed --num-workers 0 --table-dir outputs/new_training/tables --fig-dir outputs/new_training/figures
```

To train only the scratch baseline and fine-tuned EfficientNet:

```bash
python -m src.cli transfer --config configs/transfer.yaml --runs scratch efficientnet_b0_finetune --data-dir data/processed --num-workers 0 --table-dir outputs/new_training/tables --fig-dir outputs/new_training/figures
```

Completed records in the chosen output directory are skipped on subsequent invocations.
Use a fresh output directory for a genuinely new experiment. The training loop keeps the
best validation epoch, saves unique weights under `models/`, and records `checkpoint_path`
and `tensorboard_dir` in the result JSON. `num-workers 0` is suitable for local execution;
GPU notebook environments can use the worker count in the configuration.

A short **real training smoke check**, using eight images per split and one epoch:

```bash
python -m src.cli transfer --config configs/smoke.yaml --limit 8 --num-workers 0 --table-dir outputs/reproducibility/smoke_training/tables --fig-dir outputs/reproducibility/smoke_training/figures --log-dir outputs/tensorboard/smoke
```

This check validates the pipeline and saves real weights; its scores are not full-dataset
results. Synthetic `--dry-run` checks do not train or save weights. Neither kind of check
counts as the required hyperparameter tuning experiments.

## Tune hyperparameters

Grid and random search each run 12 trials of 5 epochs over learning rate, weight decay, and
dropout, on the fine-tuned model chosen from the runs above. Trials are ranked on validation,
never on test. The commands below repeat the saved experiment in a fresh output directory;
`configs/tuning.yaml` defaults to ResNet-18, so `--encoder` is required. The search took about
2 hours on a Colab T4 GPU. Add `--num-workers 0` if data loader workers fail on your machine.

```bash
python -m src.cli transfer --runs efficientnet_b0_finetune --data-dir data/processed --table-dir outputs/new_training/tables --fig-dir outputs/new_training/figures
python -m src.cli tune --encoder efficientnet_b0 --data-dir data/processed --table-dir outputs/new_training/tables --fig-dir outputs/new_training/figures
python -m src.cli tune --encoder efficientnet_b0 --retrain-best --data-dir data/processed --table-dir outputs/new_training/tables --fig-dir outputs/new_training/figures
python -m src.cli tune --encoder efficientnet_b0 --retrain-best --final-epochs 20 --data-dir data/processed --table-dir outputs/new_training/tables --fig-dir outputs/new_training/figures
```

The last two commands retrain the best setting for 10 epochs (`efficientnet_b0_tuned`) and 20
epochs (`efficientnet_b0_tuned_20`). A finished search or run in the same directory is reused,
not repeated. With `--final-epochs`, the baseline table is written only if a run of the same
length exists, such as `efficientnet_b0_finetune_20.json`.

| Saved result | Grid search | Random search |
|---|---|---|
| Trials | 12 | 12 |
| Best validation accuracy | 75.84% | 77.06% |
| Found at trial | 9 | 11 |
| Total time | 57.6 min | 57.5 min |
| Best learning rate | 3e-4 | 1.92e-4 |
| Best weight decay | 1e-4 | 2.88e-3 |
| Best dropout | 0.2 | 0.361 |

The saved trials and comparison are `outputs/tables/tuning_efficientnet_b0_*.csv`, with plots in
`outputs/figures/tuning_efficientnet_b0_*.png`. The gap between the searches is 11 of 898 images,
which is too small to show that one method is better.

## Recover trained weights

Model tensors are excluded from Git. Obtain the original `.pth` files separately and place
them under `models/`.

**All trained models:** https://drive.google.com/drive/folders/1v98R4lf1ifqCZtEMccBll5pxiMRl62q6?usp=sharing

The final model is:

```bash
FINAL_CHECKPOINT="models/efficientnet_b0_efficientnet_b0_tuned_20_20261101T171838097211Z_447a2e7fc69a4f978c0f84a57505b2f3_best.pth"
```

The team's two verified **local** runs are:

```bash
SCRATCH_CHECKPOINT="models/scratch_scratch_20261031T154728232806Z_855324b0da32471da0b535be9d043dba_best.pth"
TRANSFER_CHECKPOINT="models/efficientnet_b0_efficientnet_b0_finetune_20261031T162003884412Z_9336253ff19d4132b4d5f6c5fe3343b4_best.pth"
```

Keep the names when copying them to another machine. The evaluator can resolve a recorded
absolute reference by its exact basename under `models/` or `--checkpoint-dir`. Newly
trained files have different timestamp/UUID names; use their result JSON references.

**The seven original team records in `outputs/tables/transfer_runs/` have no recovered
original checkpoints in this checkout.** Their settings and curves remain valid saved
records, but they cannot all be reevaluated without those weights. The two local runs
have different histories; do not attach their weights to the older histories.
See [the coverage audit](outputs/tracking_evidence/README.md) for every missing record,
verified checkpoint hashes, and recovery steps. See [checkpoint details](docs/checkpoints.md)
for the serialization format.

## Evaluate saved runs

Reevaluate both available local runs on the full validation split:

```bash
python -m src.cli evaluate --data-dir data/processed --runs-dir outputs/my_training/tables/transfer_runs --runs scratch efficientnet_b0_finetune --num-workers 0 --device auto --table-dir outputs/reproducibility/evaluation/tables --fig-dir outputs/reproducibility/evaluation/figures
```

For freshly trained runs, replace `--runs-dir` with `outputs/new_training/tables/transfer_runs`.
The evaluator reads each record's `checkpoint_path`, checks saved settings and any available
best-epoch/score metadata, validates class-label order, and restores the architecture with
pretrained downloads disabled. Legacy `<run-name>.pt` files are supported in `models/`,
`outputs/checkpoints/`, or `--checkpoint-dir`; ambiguous or mismatched files fail explicitly.

After selecting a model using validation, optionally add
`--test-run efficientnet_b0_finetune` to evaluate that selected model on the held-out test
split. Do not select architectures or tune using test scores. Reports include per-class
metrics, confusion matrices/pairs, comparison figures, and `provenance.json`. The verification
here repeated full validation; it did not repeat the previously saved team test evaluation.

To score the final model, put its weights under `models/` (or pass `--checkpoint-dir`) and run the
command below. The saved results in `outputs/final_test/` came from an equivalent command on Colab,
using Google Drive paths for the weights and output folders. Run the test once, after choosing the
model on validation:

```bash
python -m src.cli evaluate --data-dir data/processed --runs efficientnet_b0_tuned_20 --test-run efficientnet_b0_tuned_20 --num-workers 2 --table-dir outputs/final_test/tables --fig-dir outputs/final_test/figures
```

## Predict one image

No dataset download is needed. After assigning `TRANSFER_CHECKPOINT` above:

```bash
python -m src.cli predict --checkpoint "$TRANSFER_CHECKPOINT" --image outputs/reproducibility/validation_00000.png --top-k 5 --device cpu --output outputs/reproducibility/prediction.json
```

Replace `--image` with any local photograph. The included image is validation example 0,
a Spotted Catbird. To use the final model, assign `FINAL_CHECKPOINT` above and pass it to
`--checkpoint`. JSON output contains ranked class IDs, species, and softmax probabilities.
These probabilities are model scores, not calibrated guarantees. Class names and crop size
come from the checkpoint. Legacy weights without labels require `--labels path/to/labels.json`,
a JSON list of class names in training label-index order. Incorrect label counts/order are
rejected when checkpoint metadata is available.

## Explain predictions with Grad-CAM

After assigning both checkpoint variables above:

```bash
python -m src.cli gradcam --checkpoints "$SCRATCH_CHECKPOINT" "$TRANSFER_CHECKPOINT" --data-dir data/processed --split validation --examples 3 --max-images 100 --device cpu --out-dir outputs/reproducibility/gradcam
```

This generates three correct and three incorrect examples per model when the scanned
prefix contains them, plus a portable `comparison.html`. The verified gallery is at
[outputs/reproducibility/gradcam/comparison.html](outputs/reproducibility/gradcam/comparison.html).
The final model's heatmaps are in
[outputs/final_test/gradcam/comparison.html](outputs/final_test/gradcam/comparison.html), from an
equivalent command on Colab with `--device cuda` and Google Drive paths:

```bash
python -m src.cli gradcam --checkpoints "$FINAL_CHECKPOINT" --data-dir data/processed --split validation --examples 3 --max-images 100 --device cpu --out-dir outputs/final_test/gradcam
```

These selected examples do not measure overall accuracy. Colors are normalized independently
per image and maps explain the predicted class. Use `--device mps` or `cuda` when available.
See [Grad-CAM details](docs/grad_cam.md).

## Track and export experiments

New real training runs automatically log configurations, loss/accuracy curves, best validation
metrics, and checkpoint references. From a separate terminal:

```bash
tensorboard --logdir outputs/tensorboard --host 127.0.0.1 --port 6006
```

Open <http://localhost:6006> and inspect Scalars, HParams, and Text. Import saved historical
histories and export report evidence without retraining:

```bash
python -m src.cli tensorboard-import --runs-dir outputs/tables/transfer_runs outputs/my_training/tables/transfer_runs
python -m src.cli tracking-export --runs-dir outputs/tables/transfer_runs outputs/my_training/tables/transfer_runs --out-dir outputs/tracking_evidence
```

The exports include accuracy/loss PNGs read from actual events, run settings, raw event
exports, a run-by-run coverage CSV, and verified checkpoint metadata/hashes. All nine saved
histories have matching configuration, curves, and best metrics; two have verified local
weights and seven lack their original weights. Imported historical logs cannot recover
unrecorded information. See [tracking instructions](docs/tensorboard.md) and
[report-ready exports](outputs/tracking_evidence/README.md). That audit covers those nine records.
The TensorBoard logs for the tuning trials and tuned runs were written to Google Drive with
`--log-dir` and are not in the repository; their settings and per-epoch histories are in the
result files named above.

## Caption metrics and baselines

`src/evaluation/captioning.py` scores generated captions against all reference captions of each image
(7 to 10 per image after cleaning). `caption_scores(hypotheses, references)` returns every metric at once;
higher is better for all of them. The definitions follow the COCO caption evaluation code, which most
published captioning results use, so our scores can be compared with theirs.

| Metric | Range | What it measures |
|---|---|---|
| BLEU-1 to BLEU-4 | 0 to 1 | Share of the caption's 1- to 4-word sequences found in a reference, counted over the whole split, with a penalty for captions shorter than the references |
| ROUGE-L | 0 to 1 | Longest sequence of words shared with a reference in the same order, gaps allowed |
| CIDEr-D | 0 to 10 | Agreement with the references on 1- to 4-word sequences, where sequences used for many images (such as "this bird has") count little and specific ones (such as "red crown") count a lot |

To read a score, compare it with what simple captions get without any model:

```bash
python -m src.cli caption-baselines
```

| Test split (5,794 images) | BLEU-1 | BLEU-4 | ROUGE-L | CIDEr |
|---|---|---|---|---|
| Human: an image's first reference against its other references | 0.738 | 0.233 | 0.482 | 0.230 |
| The same caption for every image: "this bird has wings that are brown and has a white belly" | 0.874 | 0.576 | 0.706 | 0.377 |
| A random train caption | 0.697 | 0.209 | 0.477 | 0.097 |
| A random train caption of the same species | 0.766 | 0.283 | 0.522 | 0.252 |

The table is saved in `outputs/tables/captioning/caption_baselines.csv`, with the validation split too.
Many CUB captions follow one template: 63% of test images have a reference that starts with "this bird has
wings that are". A caption written to that template beats a human caption on every metric while ignoring
the image, so a high BLEU alone does not mean a good model. CIDEr resists this best: it gives a random
caption less than half the human score, where BLEU-4 puts the two almost level. Choose caption models on
CIDEr, check that they beat the constant caption, and read their example captions.

### Scoring a trained caption model

```bash
python -m src.caption_evaluate --checkpoint models/caption_<run>_best.pth              # beam 3
python -m src.caption_evaluate --checkpoint models/caption_<run>_best.pth --beam-size 1
```

This captions every validation and test image with the checkpoint's best epoch and adds one row per split to
`outputs/tables/captioning/caption_results.csv` (a rerun replaces its row, other models' rows stay), with
`distinct_captions` (share of images whose caption no other image got) and `words_used`. The captions go to
`outputs/captions/`.

### Decoder comparison and final model

```bash
python -m src.caption_compare --models-dir models --captions-dir outputs/captions
```

The LSTM, GRU and Transformer were trained on the same frozen `efficientnet_b0_tuned_20` encoder, data and
seed, for at most 20 epochs with early stopping patience 8 on validation CIDEr. The optimizer settings are
each decoder's own (`configs/`). **The GRU is the final captioning model**: of these three it has the highest
validation CIDEr with beam search (beam 3), the rule we select by. The test split is only reported.

A GRU with attention (`configs/gru_attention.yaml`) was trained afterwards. It scored slightly higher on validation
(0.775) and lower on test (0.769). That lead is within the noise of a single run, so we kept the plain GRU, which
has about half the weights. This tie-break was decided after seeing the validation scores; the report's "Final
model selection" section explains it.

| Decoder | Validation CIDEr, beam 3 | Test CIDEr, beam 3 | Test BLEU-4, beam 3 | Test ROUGE-L, beam 3 | Test CIDEr, greedy | Weights | Time per epoch (T4) |
|---|---|---|---|---|---|---|---|
| LSTM | 0.708 | 0.722 | 0.672 | 0.752 | 0.533 | 3.1 M | 20 s |
| **GRU** | **0.765** | **0.779** | **0.682** | **0.758** | 0.542 | 2.7 M | 20 s |
| Transformer | 0.748 | 0.766 | 0.680 | 0.757 | **0.573** | 3.8 M | 35 s |
| Same caption for every image | 0.366 | 0.377 | 0.576 | 0.706 | | | |

![Decoder comparison](outputs/figures/captioning/decoder_comparison.png)

- **GRU and Transformer are almost tied.** The GRU is 0.017 ahead on validation, and resampling the images
  gives a 95% interval of -0.003 to 0.041, which includes zero. On test it is 0.013 ahead (0.004 to 0.021).
  Each decoder was trained once, so another seed could change their order. The Transformer wins with greedy
  decoding. The GRU is smaller and trains faster. Both are clearly ahead of the LSTM on CIDEr.
- **Every decoder beats the constant caption**, by about two times on CIDEr.
- **Beam search makes the captions repetitive.** The GRU writes only 132 different sentences for the 5,794
  test images, nearly all of the form "this bird has wings that are ... and has a ...". Greedy captions vary
  more but score lower. The scores reward the dataset's template, so they overstate how well a caption
  describes its own bird.
- **Known failure:** for one test image (index 4678) the GRU's beam search returns an empty caption.

Training curves are in `decoder_training_curves.png`; the final model's best, worst and typical captions are in
`final_model_*.png` (all in `outputs/figures/captioning/`). The tables are `decoder_comparison.csv`,
`decoder_differences.csv` and `decoder_histories.csv` in `outputs/tables/captioning/`.
`caption_results.csv` also keeps two earlier runs that are not part of the comparison: a Transformer on
another encoder (`efficientnet_b0_finetune.pt`, which `transformer_history.csv`, `transformer_test_examples.json`
and `transformer_training_curves.png` belong to) and an LSTM with patience 4.

## Benchmarks

| Task | Ours | Compared with | Their score |
|---|---|---|---|
| Classification (test accuracy) | 78.2% | EfficientNet-B0, Anwar et al. 2021 | 78.0% |
| | | TransFG, He et al. 2022 (448x448 input) | 91.7% |
| Colorization (PSNR, 500 random test images) | 24.27 dB | Zhang et al. 2017, run on the same images | 24.12 dB (a tie) |
| | | Zhang et al. 2016, run on the same images | 22.15 dB |
| Captioning (test CIDEr) | 0.779 | AoANet, Choudhury et al. 2023 | 0.759 |
| | | BLIP-2, Choudhury et al. 2023 | 0.755 |

These comparisons are only roughly fair: image size, training data and the number of reference captions differ.
The report's "Benchmarking" section explains each difference and lists the sources;
[caption benchmarks](docs/caption_benchmarks.md) has every caption score. To repeat the colorization
comparison (it downloads the authors' weights, about 270 MB, and takes about 15 minutes on a CPU):

```bash
python -m src.colorization_benchmark
```

It writes `benchmark.csv` and `benchmark_per_image.csv` in `outputs/tables/colorization/`.

## Verification and project status

```bash
python -m unittest discover -s tests -v
```

The suite has **445 tests** for all three tasks. On Windows, 12 tests of `tests/test_caption_evaluate.py` end
with a `PermissionError` while deleting their temporary folder, because Windows locks the dataset files that are
still open; their checks pass. All three final models were also run on a real photo with `predict`.

Milestone 1 was verified with a real limited-data training run, full validation of both available models,
single-image prediction, trained-model Grad-CAM, and the tracking coverage export. See
[reproducibility results](docs/reproducibility.md) for the exact scope and
[the milestone checklist](MILESTONE_1_CHECKLIST.md) for the Milestone 1 contributions.

The tuning, tuned training, final test, and final Grad-CAM ran on a Colab T4 GPU using
`notebooks/colab_train.ipynb` to set up the session. The 20-epoch tuned run was started from a
notebook cell through `src.experiment.train_run`; `--final-epochs` was added afterwards and
reproduces its settings. That option was checked against the saved results and with `--dry-run`,
and the 20-epoch training itself was not repeated.

The tested environment and seeds make the procedure repeatable; exact training scores can
vary with hardware, library versions, augmentation randomness, and numerical kernels.
