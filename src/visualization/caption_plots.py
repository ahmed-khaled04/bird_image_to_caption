"""Caption examples for the report: each image next to its generated caption and its reference captions.

The plan asks for good and bad examples and examples at different lengths. They are chosen by per-image
CIDEr-D (src.evaluation.captioning), not by hand:
- good: the highest-scoring images; bad: the lowest-scoring ones.
- short / medium / long: the generated captions are split into three equal-sized groups by word count, and
  each group shows its most typical images (score closest to the group's median), not its best.
Ties are broken by image index, so the same captions always give the same figures.
"""
from pathlib import Path
import textwrap

import pandas as pd
from matplotlib import pyplot as plt

from src.evaluation.captioning import cider_per_image
from src.visualization.eda_plots import save_figure

LENGTH_GROUPS = ("short", "medium", "long")
FIGURES = {  # file suffix: (groups shown, title)
    "good": (("good",), "Best generated captions (highest CIDEr)"),
    "bad": (("bad",), "Worst generated captions (lowest CIDEr)"),
    "lengths": (LENGTH_GROUPS, "Typical generated captions by length"),
}


def select_examples(hypotheses: list, references: list, per_group: int = 3) -> pd.DataFrame:
    """Pick the images to show: one row per (group, image) with its index, caption, word count and CIDEr.

    hypotheses[i] is the generated caption of image i, references[i] its reference captions. An image can be
    both a good or bad example and a length example; good and bad never share an image.
    """
    table = pd.DataFrame({"index": range(len(hypotheses)), "caption": hypotheses,
                          "words": [len(h.split()) for h in hypotheses],
                          "cider": cider_per_image(hypotheses, references)})
    good = table.sort_values(["cider", "index"], ascending=[False, True]).head(per_group)
    bad = (table[~table["index"].isin(good["index"])]
           .sort_values(["cider", "index"]).head(per_group))
    parts = [good.assign(group="good"), bad.assign(group="bad")]

    if len(table) >= len(LENGTH_GROUPS):
        # rank first, so equal lengths still split into three equal-sized groups
        lengths = pd.qcut(table["words"].rank(method="first"), len(LENGTH_GROUPS), labels=LENGTH_GROUPS)
        for name in LENGTH_GROUPS:
            members = table[lengths == name]
            distance = (members["cider"] - members["cider"].median()).abs()
            typical = members.assign(distance=distance).sort_values(["distance", "index"]).head(per_group)
            parts.append(typical.drop(columns="distance").sort_values(["words", "index"]).assign(group=name))
    columns = ["group", "index", "words", "cider", "caption"]
    return pd.concat(parts, ignore_index=True)[columns]


def _wrap(text: str, width: int = 100) -> str:
    return "\n   ".join(textwrap.wrap(text, width)) or "(empty)"


def plot_caption_examples(examples: pd.DataFrame, get_image, references: list, path: Path, title: str,
                          max_references: int = 3) -> None:
    """One row per example: the image, then its generated caption and its first max_references references.

    get_image(index) returns the PIL image of that dataset row.
    """
    rows = max(len(examples), 1)
    fig, axes = plt.subplots(rows, 2, figsize=(13, 2.7 * rows), squeeze=False, layout="constrained",
                             gridspec_kw={"width_ratios": [1, 3]})
    for axis in axes.flat:
        axis.axis("off")
    for row, example in enumerate(examples.itertuples(index=False)):
        image_axis, text_axis = axes[row]
        image_axis.imshow(get_image(int(example.index)).convert("RGB"))
        all_refs = references[int(example.index)]
        refs = all_refs[:max_references]
        header = text_axis.text(0, 1, f"{example.group}  |  image {example.index}  |  CIDEr {example.cider:.2f}  |  "
                                      f"{example.words} words", va="top", fontsize=10, fontweight="bold",
                                transform=text_axis.transAxes)
        # each block starts just below the previous one, however many lines that one wrapped to
        generated = text_axis.annotate("Generated: " + _wrap(example.caption), xy=(0, 0), xycoords=header,
                                       xytext=(0, -6), textcoords="offset points", va="top", fontsize=10,
                                       color="tab:blue")
        text_axis.annotate(f"References ({len(refs)} of {len(all_refs)}, all used for the score):\n" + "\n".join("- " + _wrap(ref) for ref in refs), xy=(0, 0),
                           xycoords=generated, xytext=(0, -6), textcoords="offset points", va="top", fontsize=9,
                           color="dimgray")
    if examples.empty:
        axes[0][1].text(0, 0.5, "No examples", va="center")
    fig.suptitle(title, fontsize=13)
    save_figure(fig, path)


def save_caption_examples(split, hypotheses: list, out_dir: Path, name: str = "captions", per_group: int = 3,
                          max_references: int = 3, figures=tuple(FIGURES), note: str = "") -> dict:
    """Choose and plot the examples for one split's generated captions.

    split: a processed dataset split with "image" and "captions" columns, in the order the captions were
    generated (e.g. loaders["test_references"].dataset follows the split's order).
    Saves <name>_good.png, <name>_bad.png, <name>_lengths.png and <name>_examples.csv (every example with its
    references) in out_dir, and returns their paths.
    figures: which of "good", "bad" and "lengths" to make. note: added to the titles, e.g. the model's name.
    """
    references = list(split.select_columns(["captions"])["captions"])
    images = split.select_columns(["image"])
    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} generated captions for a split of {len(references)} images")
    examples = select_examples(hypotheses, references, per_group)
    examples = examples[examples["group"].isin([group for name_ in figures for group in FIGURES[name_][0]])]
    out_dir = Path(out_dir)
    paths = {}
    for suffix in figures:
        groups, title = FIGURES[suffix]
        title = f"{title}: {note}" if note else title
        paths[suffix] = out_dir / f"{name}_{suffix}.png"
        plot_caption_examples(examples[examples["group"].isin(groups)], lambda i: images[i]["image"], references,
                              paths[suffix], title, max_references)
    table = examples.assign(references=[" | ".join(references[i]) for i in examples["index"]])
    paths["examples"] = out_dir / f"{name}_examples.csv"
    table.to_csv(paths["examples"], index=False)
    return paths
