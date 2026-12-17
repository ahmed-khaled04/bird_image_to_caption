"""Score a trained colorization checkpoint on a whole split and save the evidence (COL-14, COL-16).

    python -m src.cli evaluate --task colorization --checkpoint models/colorization/<run_id>/best.pth

Every image gets the deterministic preprocessing of validation (resize, centre crop). Outputs, per split:
<table-dir>/<split>_summary.json (averages, baseline and provenance), <split>_per_image.csv,
<split>_per_class.csv (when the split has labels), and in <fig-dir>: the metric distributions and grids of
random, best, typical, worst and most washed-out examples.

The model is chosen by validation loss during training. Run the test split to report it, not to tune it.
"""
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader

from src.colorization_predict import load_colorization_model
from src.data.dataset import ColorizationDataset
from src.data.transforms import colorization_transform
from src.evaluation.colorization import image_metrics
from src.experiment import pick_device
from src.visualization.colorization_plots import comparison_grid, metric_distributions

METRICS = ("mae", "psnr", "gray_mae", "gray_psnr", "colorfulness", "target_colorfulness")
GRAY_SOURCE = 1.0  # colorfulness below this means the original photo has (practically) no color
COLORFUL = 0.5     # washed-out examples are searched among this most colorful share of the originals


def summarize(table: pd.DataFrame) -> dict:
    """Split averages (every image counts once) plus how often the model beats leaving the image gray."""
    summary = {"images": len(table)}
    for name in METRICS:
        summary[f"mean_{name}"] = float(table[name].mean())
        summary[f"median_{name}"] = float(table[name].median())
    summary["share_better_than_gray_mae"] = float((table["mae"] < table["gray_mae"]).mean())
    summary["share_better_than_gray_psnr"] = float((table["psnr"] > table["gray_psnr"]).mean())
    summary["colorfulness_ratio"] = summary["mean_colorfulness"] / max(summary["mean_target_colorfulness"], 1e-8)
    summary["gray_source_images"] = int((table["target_colorfulness"] < GRAY_SOURCE).sum())
    return summary


def select_examples(table: pd.DataFrame, count: int, seed: int = 42) -> dict:
    """Image indices for each figure. Gray originals are left out: there is no color to judge them against."""
    color = table[table["target_colorfulness"] >= GRAY_SOURCE]
    count = min(count, len(color))
    if count == 0:
        return {}
    ordered = color.sort_values("psnr")
    start = max((len(ordered) - count) // 2, 0)
    vivid = color[color["target_colorfulness"] >= color["target_colorfulness"].quantile(1 - COLORFUL)]
    washed = vivid.assign(ratio=vivid["colorfulness"] / vivid["target_colorfulness"]).sort_values("ratio")
    picks = {
        "random": color.sample(count, random_state=seed),
        "best": ordered.iloc[::-1].head(count),
        "typical": ordered.iloc[start:start + count],
        "worst": ordered.head(count),
        "washed_out": washed.head(count),
    }
    return {name: [int(index) for index in rows["index"]] for name, rows in picks.items()}


def _sha256(path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@torch.inference_mode()
def score_split(model, dataset, device, batch_size: int = 32, num_workers: int = 0) -> pd.DataFrame:
    """One row of metrics per image, in dataset order."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    rows = []
    for grayscale, target in loader:
        grayscale, target = grayscale.to(device), target.to(device)
        rows += image_metrics(model(grayscale).clamp(0, 1), grayscale, target)
        print(f"\rscored {len(rows)}/{len(dataset)}", end="", flush=True)
    print()
    table = pd.DataFrame(rows)
    table.insert(0, "index", range(len(table)))
    return table


@torch.inference_mode()
def render_examples(model, dataset, table, selections: dict, device, fig_dir: Path, split: str) -> list[Path]:
    paths = []
    for name, indices in selections.items():
        examples = []
        for index in indices:
            grayscale, target = dataset[index]
            prediction = model(grayscale.unsqueeze(0).to(device))[0].clamp(0, 1).cpu()
            row = table.iloc[index]
            label = f"#{index}" + (f" {row['class_name']}" if "class_name" in table else "")
            examples.append({"grayscale": grayscale, "prediction": prediction, "target": target,
                             "label": f"{label}\nPSNR {row['psnr']:.1f} dB  MAE {row['mae']:.3f}"})
        path = fig_dir / f"{split}_{name}.png"
        comparison_grid(examples, f"{split}: {name.replace('_', ' ')} examples", path)
        paths.append(path)
    return paths


def _add_classes(table: pd.DataFrame, split) -> None:
    if "label" not in split.column_names:
        return
    labels = list(split["label"])
    table["label"] = labels
    feature = split.features.get("label")
    if hasattr(feature, "int2str"):
        table["class_name"] = [feature.int2str(label) for label in labels]


def evaluate_colorization(checkpoint, data_dir="data/processed", split="test", table_dir="outputs/tables/colorization",
                          fig_dir="outputs/figures/colorization", batch_size: int = 32, num_workers: int = 0,
                          device="auto", limit: int | None = None, examples: int = 6) -> dict:
    """Score `checkpoint` on one split, write the tables and figures, and return the summary."""
    for name, value in (("batch_size", batch_size), ("examples", examples), ("limit", limit)):
        if value is not None and value < 1:
            raise ValueError(f"{name} must be a positive integer")
    path = Path(data_dir) / split
    if not path.is_dir():
        raise ValueError(f"Missing processed {split} split at {path}. Run the clean command first.")
    data = load_from_disk(str(path))
    if limit is not None:
        data = data.select(range(min(limit, len(data))))
    if len(data) == 0:
        raise ValueError(f"{path} has no images")

    device = pick_device() if device == "auto" else torch.device(device)
    model, image_size = load_colorization_model(checkpoint, device)
    dataset = ColorizationDataset(data, colorization_transform(image_size))
    table = score_split(model, dataset, device, batch_size, num_workers)
    _add_classes(table, data)

    table_dir, fig_dir = Path(table_dir), Path(fig_dir)
    table_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_dir / f"{split}_per_image.csv", index=False, float_format="%.6f")
    if "label" in table:
        keys = ["label", "class_name"] if "class_name" in table else ["label"]
        per_class = table.groupby(keys)[list(METRICS)].mean()
        per_class.insert(0, "images", table.groupby(keys).size())
        per_class.sort_values("psnr").to_csv(table_dir / f"{split}_per_class.csv", float_format="%.6f")

    summary = {
        "split": split, "limit": limit, **summarize(table),
        "checkpoint": Path(checkpoint).name, "checkpoint_sha256": _sha256(checkpoint),
        "dataset_fingerprint": data._fingerprint, "image_size": image_size, "device": str(device),
        "torch": torch.__version__,
    }
    (table_dir / f"{split}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    metric_distributions(table, fig_dir / f"{split}_distributions.png")
    render_examples(model, dataset, table, select_examples(table, examples), device, fig_dir, split)
    return summary


def run_colorization_evaluation(args) -> dict:
    # a --limit run is a preview, so it must not overwrite the full results
    root = Path("outputs/dry_run") if args.limit else Path("outputs")
    summary = evaluate_colorization(
        args.checkpoint, data_dir=args.data_dir, split=args.split,
        table_dir=args.table_dir or root / "tables" / "colorization",
        fig_dir=args.fig_dir or root / "figures" / "colorization",
        batch_size=args.batch_size, num_workers=args.num_workers, device=args.device, limit=args.limit,
        examples=args.examples)
    print(json.dumps(summary, indent=2))
    return summary
