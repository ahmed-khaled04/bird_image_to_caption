# Colorization evaluation and failure analysis

Covers COL-14 (PSNR and MAE), COL-16 (visual comparisons and failures) and the
evaluation command of COL-17. The model is the selected production `best.pth`
(epoch 30, chosen by validation L1) from [the COL-07 run](colorization_col07.md).

## Run it

Download `best.pth` from the [artifact record](colorization_col07.md#artifacts),
prepare the data with `python -m src.cli clean`, then:

```bash
python -m src.cli evaluate --task colorization --checkpoint /path/to/best.pth            # test split
python -m src.cli evaluate --task colorization --checkpoint /path/to/best.pth --split validation
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--data-dir` | `data/processed` | Cleaned splits |
| `--batch-size` | 32 | Images per batch |
| `--device` | `auto` | CUDA, then MPS, then CPU |
| `--examples` | 6 | Images per comparison figure |
| `--limit` | all | Preview on the first N images, saved under `outputs/dry_run/` |
| `--table-dir`, `--fig-dir` | `outputs/tables/colorization`, `outputs/figures/colorization` | Outputs |

Each split writes a summary JSON (with the checkpoint SHA-256 and dataset
fingerprint), a per-image CSV, a per-class CSV, the metric distributions, and
grids of random, best, typical, worst and washed-out examples.

## How the scores are defined

- Inputs use the validation preprocessing: resize, 224 × 224 center crop, then
  PIL grayscale.
- **MAE** and **PSNR** compare RGB in `[0, 1]` over all pixels and channels of
  one image. The split score is the mean over images.
- **Left gray** is the baseline: the grayscale input shown as RGB. A colorizer
  is only useful where it beats this.
- **Colorfulness** is the Hasler and Suesstrunk measure. It is 0 for a gray
  image and shows washed-out output, which MAE and PSNR barely punish.

## Results

| | Test (5,794) | Validation (898) |
| --- | --- | --- |
| MAE, model | **0.0474** | 0.0465 |
| MAE, left gray | 0.0578 | 0.0572 |
| PSNR, model | **24.14 dB** | 24.30 dB |
| PSNR, left gray | 22.96 dB | 23.20 dB |
| Images where the model has higher PSNR than gray | 70.0% | 68.0% |
| Colorfulness, output as a share of the original | 64% | 64% |

The validation MAE reproduces the training run's recorded validation L1
(0.046546). Test and validation agree closely, so there is no sign that
selecting the epoch on validation inflated the result. The test split was
scored after the model was fixed. Any further model change should be chosen on
validation.

The gain depends on how colorful the original is (test images with color,
split into quarters):

| Original photo | PSNR, model | PSNR, left gray | Model beats gray |
| --- | --- | --- | --- |
| Dullest quarter | 27.76 | 29.89 | 29% |
| Second | 25.29 | 23.86 | 72% |
| Third | 23.22 | 20.64 | 87% |
| Most vivid quarter | 20.28 | 17.22 | 92% |

On nearly gray photos the model adds color that is not there. By class, 33 of
200 species score below the gray baseline. The five largest losses are Ivory
Gull, Brewer Blackbird, White necked Raven, Crested Auklet and Least Auklet,
mostly white, black or gray birds. The largest gains include American
Goldfinch, Wilson Warbler and Yellow Warbler.

![Test metric distributions](../outputs/figures/colorization/test_distributions.png)

## What works

Foliage, sky, water, bark and brown plumage usually get believable colors. Some
species patterns are recovered, such as the gray head and yellow belly of a
Mourning Warbler (#4909) and the rufous flank of a Hooded Merganser (#2526).

![Randomly chosen test examples](../outputs/figures/colorization/test_random.png)

![Typical test examples, around the median PSNR](../outputs/figures/colorization/test_typical.png)

The highest-PSNR images are almost monochrome to begin with (gulls against a
white sky). Their scores say little about colorization skill.

![Best test examples](../outputs/figures/colorization/test_best.png)

## Failure cases

1. **Saturated colors are lost.** Red feeders and flowers, a pink Pine Grosbeak
   and iridescent hummingbirds come out gray, olive or brown (#1551, #1872,
   #1908, #1961). The output scatter plot above sits below the diagonal for
   vivid originals.
2. **Unusual backgrounds are replaced by common ones.** Orange water, a yellow
   studio backdrop or deep blue sea become gray-blue or green (#55, #1432,
   #2002, #3129). The grayscale input does not determine these colors.
3. **Patchy color in flat areas.** Plain skies get blue and tan blotches (#156,
   #575, #3266).
4. **Color invented on neutral scenes.** This is the dull-quarter result above:
   a gray sky is painted blue (#575).

![Worst test examples by PSNR](../outputs/figures/colorization/test_worst.png)

![Vivid originals whose output lost the most color](../outputs/figures/colorization/test_washed_out.png)

## Likely causes and next steps

Muted output is the expected behaviour of an L1 loss when several colors are
plausible: a middle value costs less than a wrong vivid one. The patches
suggest the decoder lacks a consistent global decision about large flat
regions. These are explanations consistent with the examples; no experiment
here isolates them.

Untested changes worth trying, each compared on validation:

- Predict only the two color channels (Lab) and keep the input's lightness.
- Treat color as classification over bins with rare colors weighted up, or add
  a perceptual or adversarial loss, to reduce washed-out output.
- Unfreeze the encoder with a small `encoder_lr` (see the fine-tuning lines in
  `configs/colorization.yaml`).
