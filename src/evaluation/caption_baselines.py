"""Reference scores for the caption metrics, computed from the captions alone (no model, no image).

They tell us what a BLEU or ROUGE-L number means on CUB before any decoder is trained:

- human: each image's first reference, scored against its other references. How a person's caption scores.
- constant: the most frequent train caption, the same for every image. A model that ignores the image.
- random_train_caption: a random train caption. Fluent bird language, but about another bird.
- same_species_train_caption: a random train caption of the same species. What a perfect species classifier
  plus copying a caption of that species would get, without describing this particular image.

All hypotheses except "human" come from the train split, so nothing leaks from the split being scored.
They are scored against all references of each image, like a trained decoder; "human" is scored against the
remaining ones (one fewer reference, which lowers its score slightly).
"""
from collections import Counter, defaultdict
from pathlib import Path
import random

import pandas as pd

from src.evaluation.captioning import caption_scores

COLUMNS = ["split", "baseline", "references", "images", "mean_words", "bleu1", "bleu2", "bleu3", "bleu4",
           "rouge_l", "cider", "hypothesis"]


def _row(split_name, baseline, references_note, hypotheses, references, hypothesis_note):
    scores = caption_scores(hypotheses, references)
    mean_words = sum(len(h.split()) for h in hypotheses) / len(hypotheses)
    return {"split": split_name, "baseline": baseline, "references": references_note, "images": len(hypotheses),
            "mean_words": mean_words, **scores, "hypothesis": hypothesis_note}


def baseline_rows(train, split, split_name: str, seed: int = 42) -> list:
    """One row of scores per baseline for one split. `train` and `split` are datasets with "captions" and
    "label" columns (the processed splits)."""
    train_captions = train["captions"]
    train_labels = train["label"]
    references = split["captions"]
    labels = split["label"]
    rng = random.Random(seed)

    rows = []
    # human: leave one reference out; images need at least 2 references (after cleaning every image has 7+)
    kept = [refs for refs in references if len(refs) >= 2]
    rows.append(_row(split_name, "human", "all but the scored one", [refs[0] for refs in kept],
                     [refs[1:] for refs in kept], "first reference of the image"))

    counts = Counter(caption for captions in train_captions for caption in captions)
    constant = counts.most_common(1)[0][0]
    rows.append(_row(split_name, "constant", "all", [constant] * len(references), references, constant))

    pool = [caption for captions in train_captions for caption in captions]
    rows.append(_row(split_name, "random_train_caption", "all", [rng.choice(pool) for _ in references],
                     references, f"random train caption (seed {seed})"))

    by_species = defaultdict(list)
    for captions, label in zip(train_captions, train_labels):
        by_species[label].extend(captions)
    rows.append(_row(split_name, "same_species_train_caption", "all",
                     [rng.choice(by_species[label]) for label in labels], references,
                     f"random train caption of the same species (seed {seed})"))
    return rows


def baseline_table(data, splits=("validation", "test"), seed: int = 42) -> pd.DataFrame:
    """Baseline scores for each split in `splits`, from a DatasetDict with "train" and those splits."""
    train = data["train"].select_columns(["captions", "label"])  # skip decoding the images
    rows = []
    for name in splits:
        rows += baseline_rows(train, data[name].select_columns(["captions", "label"]), name, seed)
    return pd.DataFrame(rows, columns=COLUMNS)


def run_caption_baselines(data, table_dir: Path, splits=("validation", "test"), seed: int = 42) -> pd.DataFrame:
    """Compute the baseline table, save it as caption_baselines.csv in table_dir and print it."""
    table = baseline_table(data, splits, seed)
    table_dir.mkdir(parents=True, exist_ok=True)
    path = table_dir / "caption_baselines.csv"
    table.to_csv(path, index=False)
    with pd.option_context("display.width", 160, "display.max_columns", None):
        print(table.drop(columns="hypothesis").round(3).to_string(index=False))
    print("Saved:", path)
    return table
