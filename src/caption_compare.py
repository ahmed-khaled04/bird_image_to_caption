"""Compare the trained caption decoders (LSTM, GRU, Transformer) and select the final captioning model.

    python -m src.caption_compare --models-dir models --captions-dir outputs/captions

The selection rule: the highest CIDEr on the VALIDATION split with beam search (beam 3, what the configs use to
write captions). The test scores are only reported, so the test split never influences the choice.

It reads the final runs (RUNS) from three places:
- caption_results.csv (src.caption_evaluate): the scores of every checkpoint;
- the checkpoints in --models-dir: the training history, settings and number of weights;
- the generated captions in --captions-dir (src.caption_evaluate): per-image CIDEr and example figures.
and refuses to compare runs that were not trained the same way (encoder, data, epochs, patience, metric, seed).

Outputs, in outputs/tables/captioning and outputs/figures/captioning:
    decoder_comparison.csv       every score of the final runs, with "selected" marking the chosen decoder
    decoder_histories.csv        every training epoch of the final runs
    decoder_differences.csv      how sure the CIDEr differences are (paired bootstrap over the images)
    decoder_comparison.png       CIDEr and caption variety of each decoder, next to the baselines
    decoder_training_curves.png  validation loss and CIDEr per epoch
    final_model_good / _bad.png  best and worst captions of the selected model (beam search)
    final_model_greedy_lengths.png  its typical short, medium and long captions (greedy: with beam search almost
                                 every caption has 12 words, so there are no lengths to compare)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.evaluation.captioning import cider_per_image
from src.visualization.caption_comparison_plots import NAMES, plot_decoder_comparison, plot_training_curves
from src.visualization.caption_plots import save_caption_examples

SELECTION_BEAM = 3
# The final runs, by name and not "the newest file", so another training run never changes the comparison silently.
# All three use the tuned Milestone 1 encoder, at most 20 epochs, early stopping patience 8 and seed 42.
RUNS = {
    "lstm": "caption_lstm_lstm_20261217T130607561071Z_752f39dac7144e14afa02b7505bb7b52_best",
    "gru": "caption_gru_gru_20261217T133257581602Z_364854a3834149e48a5870a0fca6c87f_best",
    "transformer": "caption_transformer_transformer_20261217T134754117396Z_2754c2f2544f4eb3b221970a70ca85f8_best",
}


def shared_settings(run: dict) -> dict:
    """The settings that must be equal for a fair comparison. The optimizer recipe is each decoder's own."""
    training = run["training"]
    return {"encoder_checkpoint": Path(run["encoder_checkpoint"]).name, "data": run["data"],
            "train_captions": run["train_captions"], "generation": run["generation"],
            **{key: training[key] for key in ["epochs", "early_stopping", "metric", "seed"]}}


def check_same_protocol(runs: dict) -> None:
    """runs: {decoder: the checkpoint's `run` settings}. Raises if two decoders were trained differently."""
    settings = {name: shared_settings(run) for name, run in runs.items()}
    first = next(iter(settings))
    for name, values in settings.items():
        different = [key for key in values if values[key] != settings[first][key]]
        if different:
            raise ValueError(f"{name} and {first} are not comparable, they differ in: {', '.join(different)}")


def select_decoder(table: pd.DataFrame, beam_size: int = SELECTION_BEAM) -> str:
    """The decoder with the highest validation CIDEr at this beam size. Never looks at the test rows."""
    rows = table[(table["split"] == "validation") & (table["beam_size"] == beam_size)]
    if rows.empty:
        raise ValueError(f"no validation scores with beam size {beam_size}")
    return rows.loc[rows["cider"].idxmax(), "decoder"]


def comparison_table(results: pd.DataFrame, runs: dict) -> pd.DataFrame:
    """The final runs' rows of caption_results.csv, in RUNS order. runs: {decoder: run name without .pth}."""
    parts = []
    for decoder, run in runs.items():
        rows = results[results["checkpoint"] == f"{run}.pth"]
        if rows.empty:
            raise ValueError(f"no scores for {run}; run python -m src.caption_evaluate on it first")
        parts.append(rows.sort_values(["split", "beam_size"], ascending=False))
    table = pd.concat(parts, ignore_index=True)
    table["selected"] = table["decoder"] == select_decoder(table)
    return table


def load_captions(path: Path) -> tuple:
    """A captions file of src.caption_evaluate -> (hypotheses, references), in the split's order."""
    items = json.loads(Path(path).read_text())
    if [item["index"] for item in items] != list(range(len(items))):
        raise ValueError(f"{path} is not in the order of the split")
    return [item["caption"] for item in items], [item["references"] for item in items]


def paired_bootstrap(a, b, resamples: int = 2000, seed: int = 42) -> dict:
    """Is model a's mean score really above b's, or is it the luck of which images are in the split?

    a[i] and b[i] are the two models' scores on the same image. The images are drawn again with replacement
    many times; low/high hold the middle 95% of the mean differences. An interval containing 0 means the split
    cannot tell the models apart. It does not cover the luck of one training run (one seed per decoder).
    """
    difference = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.array([difference[rng.integers(0, len(difference), len(difference))].mean()
                      for _ in range(resamples)])
    low, high = np.percentile(means, [2.5, 97.5])
    return {"difference": difference.mean(), "low": low, "high": high}


def difference_table(per_image: dict) -> pd.DataFrame:
    """per_image: {split: {decoder: CIDEr of every image}} -> one bootstrap row per split and pair of decoders."""
    return pd.DataFrame([{"split": split, "decoder": a, "minus": b, **paired_bootstrap(scores[a], scores[b])}
                         for split, scores in per_image.items() for a, b in combinations(scores, 2)])


def score_images(captions: dict, workers: int = 3) -> dict:
    """captions: {key: (hypotheses, references)} -> {key: CIDEr of every image}, several keys at the same time."""
    if workers <= 1:
        return {key: cider_per_image(*pair) for key, pair in captions.items()}
    with ProcessPoolExecutor(workers) as pool:
        jobs = {key: pool.submit(cider_per_image, *pair) for key, pair in captions.items()}
        return {key: job.result() for key, job in jobs.items()}


def run_comparison(models_dir: Path, captions_dir: Path, table_dir: Path, fig_dir: Path, data=None,
                   runs: dict = None, workers: int = 3) -> pd.DataFrame:
    """Everything in the module docstring. data: the processed splits, for the example figures (None skips them).
    workers: processes that compute the per-image CIDEr."""
    runs = runs or RUNS
    table = comparison_table(pd.read_csv(table_dir / "caption_results.csv"), runs)
    checkpoints = {decoder: torch.load(models_dir / f"{run}.pth", map_location="cpu", weights_only=True)
                   for decoder, run in runs.items()}
    check_same_protocol({decoder: checkpoint["run"] for decoder, checkpoint in checkpoints.items()})
    histories = pd.concat([pd.DataFrame(c["history"]).assign(decoder=decoder) for decoder, c in checkpoints.items()],
                          ignore_index=True)
    table["weights"] = table["decoder"].map({d: c["run"]["decoder_parameters"] for d, c in checkpoints.items()})
    table["seconds_per_epoch"] = table["decoder"].map(histories.groupby("decoder")["seconds"].mean())

    captions = {(split, decoder): load_captions(captions_dir / f"{run}_{split}_beam{SELECTION_BEAM}.json")
                for split in ["test", "validation"] for decoder, run in runs.items()}
    scores = score_images(captions, workers)
    for (split, decoder), values in scores.items():
        row = table[(table["decoder"] == decoder) & (table["split"] == split)
                    & (table["beam_size"] == SELECTION_BEAM)].iloc[0]
        if not math.isclose(np.mean(values), row["cider"], abs_tol=1e-6):
            raise ValueError(f"the {split} captions of {decoder} do not give the CIDEr in caption_results.csv")
    per_image = {split: {decoder: scores[split, decoder] for decoder in runs} for split in ["validation", "test"]}
    # how many different sentences the model wrote for the whole split (beam search only)
    table["different_captions"] = [len(set(captions[row.split, row.decoder][0])) if row.beam_size == SELECTION_BEAM
                                   else None for row in table.itertuples()]
    table["different_captions"] = table["different_captions"].astype("Int64")
    differences = difference_table(per_image)

    table.to_csv(table_dir / "decoder_comparison.csv", index=False)
    histories.to_csv(table_dir / "decoder_histories.csv", index=False)
    differences.to_csv(table_dir / "decoder_differences.csv", index=False)
    baselines = pd.read_csv(table_dir / "caption_baselines.csv")
    plot_decoder_comparison(table, baselines, fig_dir / "decoder_comparison.png")
    plot_training_curves(histories, {d: c["epoch"] for d, c in checkpoints.items()},
                         fig_dir / "decoder_training_curves.png")

    selected = select_decoder(table)
    if data is not None:
        hypotheses, references = captions["test", selected]
        if references != list(data["test"].select_columns(["captions"])["captions"]):
            raise ValueError("the captions were generated for another version of the test split")
        name = NAMES.get(selected, selected)
        save_caption_examples(data["test"], hypotheses, fig_dir, name="final_model", figures=("good", "bad"),
                              note=f"{name}, beam {SELECTION_BEAM}")
        greedy, _ = load_captions(captions_dir / f"{runs[selected]}_test_beam1.json")
        save_caption_examples(data["test"], greedy, fig_dir, name="final_model_greedy", figures=("lengths",),
                              note=f"{name}, greedy")
    columns = ["decoder", "split", "beam_size", "bleu1", "bleu4", "rouge_l", "cider", "distinct_captions",
               "different_captions", "best_epoch", "weights", "seconds_per_epoch"]
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(table[columns].round(3).to_string(index=False))
        print("\nCIDEr differences, 95% interval over the images:")
        print(differences.round(3).to_string(index=False))
    print(f"\nselected: {selected} (highest validation CIDEr, beam {SELECTION_BEAM})")
    return table


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.caption_compare",
                                     description="Compare the trained caption decoders and select the final one")
    parser.add_argument("--models-dir", default="models", help="Folder with the caption_*_best.pth of the final runs")
    parser.add_argument("--captions-dir", default="outputs/captions", help="Captions written by src.caption_evaluate")
    parser.add_argument("--table-dir", default="outputs/tables/captioning")
    parser.add_argument("--fig-dir", default="outputs/figures/captioning")
    parser.add_argument("--data-dir", default="data/processed", help="Cleaned splits, for the example figures")
    args = parser.parse_args(argv)
    from datasets import load_from_disk
    run_comparison(Path(args.models_dir), Path(args.captions_dir), Path(args.table_dir), Path(args.fig_dir),
                   load_from_disk(args.data_dir))


if __name__ == "__main__":
    main()
