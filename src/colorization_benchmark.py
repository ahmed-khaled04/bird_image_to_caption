"""Benchmark our colorizer against the open-source colorizers of Zhang et al. on our own test images.

    python -m src.colorization_benchmark                 # 500 random test images (about 15 minutes on a CPU)
    python -m src.colorization_benchmark --images 5794   # the whole test split

Same images, same 224x224 crop, same grayscale input (PIL "L") and same metrics for every method. Our scores are
read from the saved evaluation (outputs/tables/colorization/test_per_image.csv). Each image's gray baseline is
computed again and must match that file, which proves both were scored on the same pixels.

As in the authors' demo, their networks see the image at 256x256 and the predicted colors are resized to the
output size and added to the input's lightness.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.data.dataset import ColorizationDataset
from src.data.transforms import colorization_transform
from src.evaluation.colorization import image_metrics
from src.experiment import pick_device
from src.models.zhang_colorizers import MODELS, load_zhang_colorizer

NETWORK_SIZE = 256
WHITE = (0.95047, 1.0, 1.08883)  # D65
RGB_TO_XYZ = ((0.412453, 0.357580, 0.180423), (0.212671, 0.715160, 0.072169), (0.019334, 0.119193, 0.950227))
NAMES = {"ours": "Ours", "gray": "Left gray", "eccv16": "Zhang et al. 2016", "siggraph17": "Zhang et al. 2017"}


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """sRGB in [0, 1] -> CIE Lab (D65), both (B, 3, H, W)."""
    linear = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055).clamp_min(0) ** 2.4, rgb / 12.92)
    xyz = torch.einsum("ij,bjhw->bihw", rgb.new_tensor(RGB_TO_XYZ), linear) / rgb.new_tensor(WHITE).view(1, 3, 1, 1)
    f = torch.where(xyz > 0.008856, xyz.clamp_min(1e-12) ** (1 / 3), 7.787 * xyz + 16 / 116)
    x, y, z = f.unbind(1)
    return torch.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], 1)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """CIE Lab -> sRGB, clipped to [0, 1]."""
    lightness, a, b = lab.unbind(1)
    y = (lightness + 16) / 116
    f = torch.stack([y + a / 500, y, (y - b / 200).clamp_min(0)], 1)
    xyz = torch.where(f > 0.2068966, f ** 3, (f - 16 / 116) / 7.787) * lab.new_tensor(WHITE).view(1, 3, 1, 1)
    linear = torch.einsum("ij,bjhw->bihw", torch.linalg.inv(lab.new_tensor(RGB_TO_XYZ)), xyz)
    rgb = torch.where(linear > 0.0031308, 1.055 * linear.clamp_min(1e-12) ** (1 / 2.4) - 0.055, 12.92 * linear)
    return rgb.clamp(0, 1)


def colorize(model, grayscale: torch.Tensor) -> torch.Tensor:
    """(B, 1, H, W) grayscale in [0, 1] -> (B, 3, H, W) RGB, keeping the input's lightness."""
    size = grayscale.shape[-2:]
    lightness = rgb_to_lab(grayscale.expand(-1, 3, -1, -1))[:, :1]
    small = F.interpolate(grayscale, (NETWORK_SIZE, NETWORK_SIZE), mode="bicubic", align_corners=False).clamp(0, 1)
    ab = model(rgb_to_lab(small.expand(-1, 3, -1, -1))[:, :1])
    return lab_to_rgb(torch.cat([lightness, F.interpolate(ab, size, mode="bilinear", align_corners=False)], 1))


def sample_indices(total: int, images: int, seed: int = 42) -> list[int]:
    """A fixed random sample in dataset order. The split is sorted by species, so its first images won't do."""
    if not 1 <= images:
        raise ValueError("images must be a positive integer")
    if images >= total:
        return list(range(total))
    return sorted(np.random.default_rng(seed).choice(total, images, replace=False).tolist())


@torch.inference_mode()
def score(models: dict, dataset, indices: list[int], device, batch_size: int = 16) -> pd.DataFrame:
    """One row per image and model, with the gray baseline's scores in the gray_* columns."""
    rows = []
    for grayscale, target in DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=batch_size):
        batch = indices[len(rows) // len(models):][:len(target)]
        grayscale, target = grayscale.to(device), target.to(device)
        scores = {name: image_metrics(colorize(model, grayscale), grayscale, target) for name, model in models.items()}
        rows += [{"index": index, "model": name, **scores[name][i]} for i, index in enumerate(batch) for name in models]
        print(f"\rscored {len(rows) // len(models)}/{len(indices)}", end="", flush=True)
    print()
    return pd.DataFrame(rows)


def add_ours(table: pd.DataFrame, ours: pd.DataFrame) -> pd.DataFrame:
    """Append our saved scores for the same images, after checking that they are the same images."""
    indices = sorted(table["index"].unique())
    saved = ours.set_index("index").loc[indices].reset_index()
    again = table.drop_duplicates("index").sort_values("index")
    for column in ("gray_mae", "gray_psnr", "target_colorfulness"):
        if not np.allclose(saved[column], again[column], atol=2e-3):
            raise ValueError(f"{column} differs from our saved evaluation: not the same images or preprocessing")
    return pd.concat([saved.assign(model="ours")[table.columns], table], ignore_index=True)


def summarize(table: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Means per method, and our mean PSNR lead with a 95% interval from resampling the images."""
    psnr = table.pivot(index="index", columns="model", values="psnr")
    psnr["gray"] = table.drop_duplicates("index").set_index("index")["gray_psnr"]
    picks = np.random.default_rng(seed).integers(0, len(psnr), (2000, len(psnr)))
    rows = []
    for name in ["gray", "ours"] + [name for name in MODELS if name in psnr]:
        group = table[table["model"] == ("ours" if name == "gray" else name)]
        prefix = "gray_" if name == "gray" else ""
        row = {"model": NAMES[name], "images": len(psnr), "mae": group[f"{prefix}mae"].mean(),
               "psnr": psnr[name].mean(), "better_than_gray": np.nan if name == "gray" else
               (psnr[name] > psnr["gray"]).mean(),
               "colorfulness_ratio": 0.0 if name == "gray" else
               group["colorfulness"].mean() / group["target_colorfulness"].mean()}
        if name != "ours":
            lead = (psnr["ours"] - psnr[name]).to_numpy()
            low, high = np.percentile(lead[picks].mean(1), [2.5, 97.5])
            row |= {"our_psnr_lead": lead.mean(), "lead_low": low, "lead_high": high}
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.colorization_benchmark", description=__doc__.split("\n")[0])
    parser.add_argument("--images", type=int, default=500, help="Random test images to score (default: 500)")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--table-dir", default="outputs/tables/colorization")
    parser.add_argument("--weights-dir", help="Folder with eccv16.pth and siggraph17.pth (default: download them)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args(argv)

    device = pick_device() if args.device == "auto" else torch.device(args.device)
    table_dir = Path(args.table_dir)
    data = load_from_disk(str(Path(args.data_dir) / "test"))
    weights = {name: Path(args.weights_dir) / f"{name}.pth" if args.weights_dir else None for name in MODELS}
    models = {name: load_zhang_colorizer(name, weights[name]).to(device) for name in MODELS}
    indices = sample_indices(len(data), args.images)
    table = score(models, ColorizationDataset(data, colorization_transform(224)), indices, device, args.batch_size)
    table = add_ours(table, pd.read_csv(table_dir / "test_per_image.csv"))
    summary = summarize(table)
    table.to_csv(table_dir / "benchmark_per_image.csv", index=False, float_format="%.6f")
    summary.to_csv(table_dir / "benchmark.csv", index=False, float_format="%.4f")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


if __name__ == "__main__":
    main()
