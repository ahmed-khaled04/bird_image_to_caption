"""Figures for the colorization evaluation (COL-16)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def comparison_grid(examples: list[dict], title: str, path: Path) -> None:
    """One row per example: grayscale input | model output | original.

    Each example has "grayscale" (1, H, W), "prediction" and "target" (3, H, W) tensors and a "label" string.
    """
    if not examples:
        raise ValueError("comparison_grid needs at least one example")
    figure, axes = plt.subplots(len(examples), 3, figsize=(8, 2.75 * len(examples) + 0.6), squeeze=False)
    for row, example in zip(axes, examples):
        row[0].imshow(example["grayscale"][0].numpy(), cmap="gray", vmin=0, vmax=1)
        row[1].imshow(example["prediction"].permute(1, 2, 0).numpy())
        row[2].imshow(example["target"].permute(1, 2, 0).numpy())
        for axis, name in zip(row, ("Grayscale input", "Colorized", "Original")):
            axis.set_title(name, fontsize=9)
            axis.set_xticks([])
            axis.set_yticks([])
        row[0].set_ylabel(example["label"], fontsize=8)
    figure.suptitle(title)
    figure.tight_layout()
    _save(figure, path)


def metric_distributions(table: pd.DataFrame, path: Path) -> None:
    """PSNR and MAE of the model against leaving the image gray, and predicted vs original colorfulness."""
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for axis, metric, label in ((axes[0], "psnr", "PSNR (dB), higher is better"),
                                (axes[1], "mae", "MAE, lower is better")):
        # images that are gray at the source give a near-exact gray baseline; they would stretch the axis
        upper = max(table[metric].quantile(0.995), table[f"gray_{metric}"].quantile(0.995))
        bins = [upper * i / 50 for i in range(51)]
        axis.hist(table[metric].clip(upper=upper), bins=bins, alpha=0.7, label="model")
        axis.hist(table[f"gray_{metric}"].clip(upper=upper), bins=bins, alpha=0.5, label="left gray")
        axis.set_xlabel(label)
        axis.legend()
    axes[0].set_ylabel("images")
    axes[2].scatter(table["target_colorfulness"], table["colorfulness"], s=4, alpha=0.25)
    limit = table["target_colorfulness"].max()
    axes[2].plot([0, limit], [0, limit], color="black", linewidth=1, linestyle="--")
    axes[2].set_xlabel("colorfulness of the original")
    axes[2].set_ylabel("colorfulness of the output")
    figure.tight_layout()
    _save(figure, path)


def _save(figure, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=110)
    plt.close(figure)
