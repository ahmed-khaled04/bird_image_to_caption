"""Figures comparing the caption decoders: final scores next to the baselines, and training curves."""
from pathlib import Path

import pandas as pd
from matplotlib import pyplot as plt

from src.visualization.eda_plots import save_figure

NAMES = {"lstm": "LSTM", "gru": "GRU", "transformer": "Transformer"}
COLORS = {"lstm": "#257de0", "gru": "#f47230", "transformer": "#00b894"}  # colour-blind safe, one per decoder
DECODING = {3: ("Beam search (3)", "#1757ac"), 1: ("Greedy", "#84b9f3")}  # one hue: the same model, two searches
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _clean(axis, title: str) -> None:
    axis.set_title(title, loc="left", fontsize=11, color=INK)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(AXIS)
    axis.tick_params(colors=MUTED, length=0)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def plot_decoder_comparison(table: pd.DataFrame, baselines: pd.DataFrame, path: Path, split: str = "test") -> None:
    """Left: CIDEr of each decoder against the baselines. Right: how many images got a caption of their own."""
    table = table[table["split"] == split]
    decoders = list(dict.fromkeys(table["decoder"]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    panels = [("cider", 1, "{:.3f}", "CIDEr (higher is better)"),
              ("distinct_captions", 100, "{:.1f}%", "Images with a caption no other image got (%)")]
    for axis, (column, scale, label, title) in zip(axes, panels):
        for offset, (beam, (name, color)) in zip([-0.2, 0.2], DECODING.items()):
            rows = table[table["beam_size"] == beam].set_index("decoder").loc[decoders]
            values = rows[column] * scale
            bars = axis.bar([i + offset for i in range(len(decoders))], values, width=0.37, color=color, label=name)
            axis.bar_label(bars, [label.format(v) for v in values], padding=2, fontsize=9, color=INK)
        axis.set_xticks(range(len(decoders)), [NAMES.get(d, d) for d in decoders], color=INK)
        axis.set_xlim(-0.5, len(decoders) - 0.5)
        axis.margins(y=0.12)
        _clean(axis, title)
    scores = baselines[baselines["split"] == split].set_index("baseline")["cider"]
    axes[0].set_xlim(-0.5, len(decoders) + 0.45)  # room on the right for the baselines' names
    for name, text in [("constant", "same caption for\nevery image"), ("human", "a human\ncaption")]:
        axes[0].axhline(scores[name], color=INK, linewidth=1, linestyle=(0, (4, 3)))
        axes[0].text(len(decoders) + 0.43, scores[name] + 0.012, f"{text} {scores[name]:.3f}", fontsize=8,
                     color=MUTED, ha="right", va="bottom", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False, labelcolor=INK)
    fig.suptitle(f"Caption decoders on the {split} split ({int(table['images'].iloc[0]):,} images)",
                 fontsize=13, color=INK)
    save_figure(fig, path)


def plot_training_curves(histories: pd.DataFrame, best_epochs: dict, path: Path) -> None:
    """Validation loss and greedy validation CIDEr after every epoch; a dot marks the epoch that was kept."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for axis, (column, title) in zip(axes, [("val_loss", "Validation loss (lower is better)"),
                                            ("cider", "Validation CIDEr, greedy (higher is better)")]):
        for decoder, best in best_epochs.items():
            rows = histories[histories["decoder"] == decoder].set_index("epoch")[column]
            axis.plot(rows.index, rows, color=COLORS.get(decoder), linewidth=2, label=NAMES.get(decoder, decoder))
            axis.plot(best, rows[best], "o", color=COLORS.get(decoder), markersize=9, markeredgecolor="white",
                      markeredgewidth=2)
        axis.set_xlabel("Epoch", color=MUTED)
        axis.xaxis.get_major_locator().set_params(integer=True)
        _clean(axis, title)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(handles), frameon=False, labelcolor=INK)
    fig.suptitle("Training the caption decoders (dot: the epoch kept, highest CIDEr)", fontsize=13, color=INK)
    save_figure(fig, path)
