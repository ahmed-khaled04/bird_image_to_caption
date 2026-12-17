"""Score a trained caption checkpoint on whole splits: the final numbers for the decoder comparison table.

    python -m src.caption_evaluate --checkpoint models/caption_transformer_<run>_best.pth
    python -m src.caption_evaluate --checkpoint models/caption_lstm_<run>_best.pth --splits validation --beam-size 1

For each split the decoder captions every image on its own (beam search, beam 3 by default), and the captions are
scored against all references with src.evaluation.captioning.caption_scores (BLEU-1..4, ROUGE-L, CIDEr). Two more
columns show whether the model describes each bird or repeats itself: distinct_captions (the share of images whose
caption no other image got) and words_used (how many different words appear in all the captions).

One row per (checkpoint, split, beam size) goes to outputs/tables/captioning/caption_results.csv (a rerun replaces
its row), and the captions themselves to outputs/captions/<run>_<split>_beam<k>.json, for the example figures.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import pandas as pd
import torch
from datasets import DatasetDict
from torch.utils.data import DataLoader

from src.data.feature_cache import CachedReferenceDataset, load_or_compute_features
from src.evaluation.captioning import caption_scores
from src.experiment import load_processed, pick_device
from src.models.caption_encoder import FrozenCaptionEncoder
from src.training.caption_checkpoints import load_caption_checkpoint
from src.training.generation import generate_captions

KEY = ["checkpoint", "split", "beam_size"]


def diversity(hypotheses: list) -> dict:
    """distinct_captions: share of images whose caption is unique to them; words_used: distinct words overall."""
    counts = Counter(hypotheses)
    return {"distinct_captions": sum(1 for h in hypotheses if counts[h] == 1) / max(len(hypotheses), 1),
            "words_used": len({word for h in hypotheses for word in h.split()})}


def evaluate_checkpoint(checkpoint, data: DatasetDict, splits=("validation", "test"), beam_size: int = 3,
                        device=None, encoder_checkpoint=None, batch_size: int = 64, feature_dir=None) -> tuple:
    """Caption and score every image of each split -> (one result dict per split, {split: captions list}).

    The encoder is the one recorded in the checkpoint (or encoder_checkpoint if that file moved); its features are
    read from the feature cache, computed once if missing.
    """
    device = torch.device(device) if device is not None else pick_device()
    decoder, vocab, metadata = load_caption_checkpoint(checkpoint, device)
    encoder_info = metadata["encoder"]
    encoder = FrozenCaptionEncoder.from_checkpoint(encoder_checkpoint or encoder_info["encoder_checkpoint"],
                                                   expected_encoder=encoder_info["encoder"], device=device)
    run = metadata["run"]
    image_size = run.get("data", {}).get("image_size", 224)
    max_len = run.get("generation", {}).get("max_len", 33)
    rows, captions = [], {}
    for split_name in splits:
        split = data[split_name]
        features = load_or_compute_features(encoder, split, split_name, image_size, batch_size, device,
                                            directory=feature_dir)
        loader = DataLoader(CachedReferenceDataset(features, split), batch_size=batch_size, shuffle=False)
        result = generate_captions(None, decoder, loader, vocab, device, max_len=max_len, beam_size=beam_size)
        hypotheses = result["hypotheses"]
        rows.append({
            "checkpoint": Path(checkpoint).name, "decoder": metadata["decoder_config"]["decoder"],
            "split": split_name, "beam_size": beam_size, "images": len(hypotheses),
            "mean_words": sum(len(h.split()) for h in hypotheses) / max(len(hypotheses), 1),
            **caption_scores(hypotheses, result["references"]), **diversity(hypotheses),
            "best_epoch": metadata["epoch"], "selected_by": metadata["metric_name"],
            "encoder_checkpoint": Path(encoder_checkpoint or encoder_info["encoder_checkpoint"]).name,
        })
        captions[split_name] = [{"index": i, "caption": h, "references": r}
                                for i, h, r in zip(result["indices"], hypotheses, result["references"])]
        print(f"{split_name}: " + " ".join(f"{k} {rows[-1][k]:.4f}" for k in
                                           ["bleu1", "bleu4", "rouge_l", "cider", "distinct_captions"]))
    return rows, captions


def save_results(rows: list, captions: dict, checkpoint, table_dir: Path, captions_dir: Path, beam_size: int) -> Path:
    """Upsert the rows into caption_results.csv and write each split's captions as JSON. Returns the table path."""
    table_dir.mkdir(parents=True, exist_ok=True)
    captions_dir.mkdir(parents=True, exist_ok=True)
    path = table_dir / "caption_results.csv"
    table = pd.DataFrame(rows)
    if path.is_file():
        old = pd.read_csv(path)
        keys = set(map(tuple, table[KEY].astype(str).values))
        old = old[[tuple(row) not in keys for row in old[KEY].astype(str).values]]
        table = pd.concat([old, table], ignore_index=True)
    table.to_csv(path, index=False)
    run = Path(checkpoint).name.removesuffix(".pth")
    for split_name, items in captions.items():
        (captions_dir / f"{run}_{split_name}_beam{beam_size}.json").write_text(json.dumps(items, indent=1))
    print("results:", path)
    return path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.caption_evaluate",
                                     description="Score a caption checkpoint on whole splits")
    parser.add_argument("--checkpoint", required=True, help="A caption_*_best.pth from caption training")
    parser.add_argument("--splits", nargs="+", default=["validation", "test"], choices=["validation", "test"])
    parser.add_argument("--beam-size", type=int, default=3, help="1 = greedy")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--encoder-checkpoint", help="The Milestone 1 encoder .pth, if it moved since training")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], help="Default: cuda, then mps, then cpu")
    parser.add_argument("--feature-dir", help="Cached encoder features (default data/features)")
    parser.add_argument("--table-dir", default="outputs/tables/captioning")
    parser.add_argument("--captions-dir", default="outputs/captions")
    args = parser.parse_args(argv)
    data = load_processed(Path(args.data_dir))
    rows, captions = evaluate_checkpoint(args.checkpoint, data, args.splits, args.beam_size, args.device,
                                         args.encoder_checkpoint, feature_dir=args.feature_dir)
    save_results(rows, captions, args.checkpoint, Path(args.table_dir), Path(args.captions_dir), args.beam_size)


if __name__ == "__main__":
    main()
