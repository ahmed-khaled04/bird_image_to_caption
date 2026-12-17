import argparse
import sys
from pathlib import Path

import yaml

from src.augmentation import run_augmentation_demo
from src.cleaning import run_cleaning
from src.colorization_config import DEFAULTS as COLORIZATION_DEFAULTS, add_colorization_arguments
from src.data.loader import load_cub, summarize
from src.eda import run_caption_eda, run_class_eda, run_image_eda
from src.evaluation.report import run_evaluation
from src.experiment import load_processed, synthetic_run, train_run, training_code
from src.transfer import run_transfer
from src.tuning import make_objective, retrain_best, run_tuning, synthetic_objective
from src.training.checkpoints import checkpoint_directory


def add_training_arguments(command) -> None:
    command.add_argument("--data-dir", default="data/processed", help="Cleaned splits saved by the clean command")
    command.add_argument("--checkpoint-dir", help="Optional subfolder inside root models/ (default: root models/)")
    command.add_argument("--limit", type=int, help="Use only the first N images of each split, for a quick check")
    command.add_argument("--log-dir", help="TensorBoard log root (default: root outputs/tensorboard)")
    command.add_argument("--num-workers", type=int, help="Data loader workers (0 avoids shared-memory restrictions)")
    command.add_argument("--dry-run", action="store_true",
                         help="Made-up scores instead of training, to test the pipeline in seconds")
    command.add_argument("--fig-dir", help="Where to save figures (default outputs/figures)")
    command.add_argument("--table-dir", help="Where to save results (default outputs/tables)")


def output_dirs(args) -> tuple:
    """Keep preview reports separate; every real training run still saves weights under models/."""
    test_run = args.dry_run or args.limit
    defaults = ["outputs/dry_run"] * 2 if test_run else ["outputs/tables", "outputs/figures"]
    reports = tuple(Path(given or default) for given, default in
                    zip([args.table_dir, args.fig_dir], defaults))
    return (*reports, checkpoint_directory(args.checkpoint_dir))


def training_runner(args, parser):
    """train_run on the cleaned data (loaded at the first run, so a report of finished runs needs no data),
    or synthetic_run with --dry-run."""
    if args.dry_run:
        return synthetic_run
    try:
        training_code()
    except ImportError as error:
        parser.error(str(error))
    data = {}

    def train_fn(run, **kwargs):
        if not data:
            data["splits"] = load_processed(Path(args.data_dir), args.limit)
        return train_run(run, data["splits"], tensorboard_dir=args.log_dir, **kwargs)
    return train_fn


TRAIN_TASKS = {
    # task: the command of this CLI that trains it, or for caption the module whose main() does
    "classification": "transfer",
    "colorization": "colorization-train",
    "caption": "src.captioning",
}
TRAIN_EPILOG = """\
Every option after --task goes to that task's own training command:
  classification  -> python -m src.cli transfer            (default config: configs/transfer.yaml)
  colorization    -> python -m src.cli colorization-train  (default config: configs/colorization.yaml)
  caption         -> python -m src.captioning              (--config configs/<decoder>.yaml is required)
`python -m src.cli train --task <task> --help` lists the options of that task."""


def run_train(task, extra, help_requested, train_parser) -> None:
    """Send `train --task <task> [options]` to the command that trains that task."""
    if task is None:
        if help_requested:
            train_parser.print_help()
            return
        train_parser.error("--task is required")
    extra = [*extra, "--help"] if help_requested else list(extra)
    if task == "caption":
        try:
            from src.captioning import main as caption_main
        except ModuleNotFoundError as error:
            if error.name != "src.captioning":
                raise
            train_parser.error("caption training needs src/captioning.py from the caption training framework "
                               "(branch feat/caption-training), which is not merged yet")
        caption_main(extra)
    else:
        main([TRAIN_TASKS[task], *extra])


def main(argv=None) -> None:
    # captions contain characters like U+FFFD; print them as � instead of crashing on
    # consoles or redirected output that cannot encode them (e.g. cp1252 on Windows)
    sys.stdout.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(prog="python -m src.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    eda = sub.add_parser("eda", help="Load the dataset and run exploratory data analysis")
    eda.add_argument("--cache-dir", default="data/hf_cache", help="Where Hugging Face stores the dataset")
    eda.add_argument("--part", choices=["summary", "images", "classes", "captions"], default="summary", help="Which part of the EDA to run")
    eda.add_argument("--fig-dir", default="outputs/figures", help="Where to save figures")
    eda.add_argument("--table-dir", default="outputs/tables", help="Where to save CSV tables")

    clean = sub.add_parser("clean", help="Clean the captions, build the validation split, plot and save the result")
    clean.add_argument("--cache-dir", default="data/hf_cache", help="Where Hugging Face stores the dataset")
    clean.add_argument("--val-fraction", type=float, default=0.15, help="Share of train held out for validation (0 = no validation split)")
    clean.add_argument("--seed", type=int, default=42, help="Seed of the stratified train/validation split")
    clean.add_argument("--out-dir", default="data/processed", help="Where to save the cleaned splits")
    clean.add_argument("--fig-dir", default="outputs/figures", help="Where to save figures")
    clean.add_argument("--table-dir", default="outputs/tables", help="Where to save CSV tables")
    clean.add_argument("--duplicates", default="outputs/tables/duplicate_pairs.csv",
                       help="Duplicate image pairs from `eda --part images`; their train copies are dropped")
    clean.add_argument("--no-plots", action="store_true", help="Skip the figures")

    augment = sub.add_parser("augment", help="Save a figure of train images before and after the train augmentation")
    augment.add_argument("--cache-dir", default="data/hf_cache", help="Where Hugging Face stores the dataset")
    augment.add_argument("--index", type=int, nargs="+", help="Train image index(es) to show; random images if omitted")
    augment.add_argument("--n-images", type=int, default=4, help="How many random images to show when --index is not given")
    augment.add_argument("--n-augmented", type=int, default=4, help="Augmented versions shown per image")
    augment.add_argument("--image-size", type=int, default=224, help="Side of the augmented square image")
    augment.add_argument("--seed", type=int, default=0, help="Seed for the image choice and the random augmentation")
    augment.add_argument("--fig-dir", default="outputs/figures", help="Where to save the figure")

    transfer = sub.add_parser("transfer", help="Train scratch and pretrained encoders, then compare validation scores")
    transfer.add_argument("--config", default="configs/transfer.yaml", help="Shared settings and the list of runs")
    transfer.add_argument("--runs", nargs="+", help="Only these runs (names from the config), e.g. to split them "
                                                    "between Colab and Kaggle; finished runs are always skipped")
    add_training_arguments(transfer)

    tune = sub.add_parser("tune", help="Grid search and random search over the classifier hyperparameters, then compare them")
    tune.add_argument("--config", default="configs/tuning.yaml", help="Encoder, epochs per trial and search spaces")
    tune.add_argument("--encoder", help="Override the encoder in the config")
    tune.add_argument("--retrain-best", action="store_true",
                      help="After tuning: train the best setting fully and compare validation scores with the untuned run")
    tune.add_argument("--final-epochs", type=int,
                      help="With --retrain-best: train this many epochs instead of the config's final_epochs")
    add_training_arguments(tune)

    gradcam = sub.add_parser("gradcam", help="Explain trained classifiers with Grad-CAM")
    gradcam.add_argument("--checkpoints", nargs="+", required=True)
    gradcam.add_argument("--data-dir", default="data/processed")
    gradcam.add_argument("--split", choices=["test", "validation"], default="test")
    gradcam.add_argument("--out-dir", default="outputs/grad_cam")
    gradcam.add_argument("--examples", type=int, default=3, help="Examples per correct/wrong category")
    gradcam.add_argument("--max-images", type=int, help="Optional maximum number of images to scan")
    gradcam.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    evaluation = sub.add_parser("evaluate", help="Score saved classifiers, or a colorization model with --task")
    evaluation.add_argument("--task", choices=["classification", "colorization"], default="classification",
                            help="classification (default): saved runs on validation, one of them on test; "
                                 "colorization: MAE, PSNR and comparison figures for one checkpoint")
    evaluation.add_argument("--data-dir", default="data/processed")
    evaluation.add_argument("--runs-dir", default="outputs/tables/transfer_runs")
    evaluation.add_argument("--checkpoint-dir", help="Directory containing recovered or relocated checkpoints (also checks models/ and legacy outputs/checkpoints/)")
    evaluation.add_argument("--table-dir", help="Default outputs/tables/evaluation, or outputs/tables/colorization")
    evaluation.add_argument("--fig-dir", help="Default outputs/figures/evaluation, or outputs/figures/colorization")
    evaluation.add_argument("--runs", nargs="+", help="Evaluate only these saved runs")
    evaluation.add_argument("--test-run", help="Run the final test evaluation for this one validation-selected model")
    evaluation.add_argument("--num-workers", type=int, default=0)
    evaluation.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    evaluation.add_argument("--checkpoint", help="colorization: the best.pth to score (required)")
    evaluation.add_argument("--split", choices=["validation", "test"], default="test", help="colorization: which split")
    evaluation.add_argument("--batch-size", type=int, default=32, help="colorization: images per batch")
    evaluation.add_argument("--limit", type=int, help="colorization: only the first N images (saved under outputs/dry_run)")
    evaluation.add_argument("--examples", type=int, default=6, help="colorization: images per comparison figure")

    baselines = sub.add_parser("caption-baselines",
                               help="Score caption baselines without a model (human, constant, random and same-species "
                                    "train captions) to read BLEU and ROUGE-L against")
    baselines.add_argument("--data-dir", default="data/processed", help="Cleaned splits saved by the clean command")
    baselines.add_argument("--splits", nargs="+", default=["validation", "test"], help="Splits to score")
    baselines.add_argument("--seed", type=int, default=42, help="Seed of the random caption choices")
    baselines.add_argument("--table-dir", default="outputs/tables/captioning", help="Where to save caption_baselines.csv")

    train = sub.add_parser("train", add_help=False, allow_abbrev=False, epilog=TRAIN_EPILOG,
                           formatter_class=argparse.RawDescriptionHelpFormatter,
                           help="Train a model for one task: classification, colorization or caption",
                           description="Train a model for one task.")
    train.add_argument("--task", choices=TRAIN_TASKS, help="Which task to train")
    train.add_argument("-h", "--help", action="store_true", help="Show this help, or the task's options with --task")

    predict = sub.add_parser("predict", help="Run one trained model on one image: species, caption or colorized image")
    predict.add_argument("--task", choices=["classification", "caption", "colorization"], default="classification",
                         help="classification (default): top-k species; caption: one sentence; "
                              "colorization: the colorized image plus a grayscale | colorized | original comparison")
    predict.add_argument("--checkpoint", required=True,
                         help="A classifier .pth, a caption_*.pth, or a colorization best.pth / latest.pth")
    predict.add_argument("--image", required=True, help="Image file to run the model on")
    predict.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda", "mps"])
    predict.add_argument("--output", help="classification and caption: optional JSON output; "
                                          "colorization: colorized PNG (default outputs/predictions/<name>_colorized.png)")
    predict.add_argument("--top-k", type=int, default=5, help="classification: how many species to list")
    predict.add_argument("--labels", help="classification: JSON list in class-index order, required only for legacy "
                                          "checkpoints without labels")
    predict.add_argument("--beam-size", type=int, help="caption: beam width, 1 = greedy (default: the checkpoint's)")
    predict.add_argument("--max-len", type=int, help="caption: most words to write (default: the checkpoint's)")
    predict.add_argument("--encoder-checkpoint", help="caption: Milestone 1 encoder .pth, if it moved since training")

    tb_import = sub.add_parser("tensorboard-import", help="Import saved training JSON histories into TensorBoard")
    tb_import.add_argument("--runs-dir", nargs="+", default=["outputs/tables/transfer_runs"])
    tb_import.add_argument("--log-dir", help="TensorBoard log root (default: root outputs/tensorboard)")

    evidence = sub.add_parser("tracking-export", help="Export TensorBoard curves/configs and audit historical checkpoint coverage")
    evidence.add_argument("--runs-dir", nargs="+", default=["outputs/tables/transfer_runs", "outputs/my_training/tables/transfer_runs"])
    evidence.add_argument("--log-dir", help="TensorBoard log root")
    evidence.add_argument("--checkpoint-dir", help="Directory containing recovered/relocated weights")
    evidence.add_argument("--out-dir", default="outputs/tracking_evidence")

    colorization = sub.add_parser("colorization-train", help="Train or resume a grayscale-to-RGB colorization model")
    add_colorization_arguments(colorization)

    # Known args only so that `train` can pass the rest on to the task's command; any other command still
    # rejects options it does not know.
    args, extra = parser.parse_known_args(argv)
    if args.command == "train":
        return run_train(args.task, extra, args.help, train)
    if extra:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")

    if args.command == "colorization-train":
        from src.colorization_experiment import run_colorization_experiment

        overrides = {key: value for key, value in vars(args).items()
                     if key in COLORIZATION_DEFAULTS and value is not None}
        try:
            result = run_colorization_experiment(config_path=args.config, overrides=overrides, resume_from=args.resume)
        except (OSError, ValueError) as error:
            colorization.error(str(error))
        print("Experiment summary:", result["summary_path"])
    elif args.command == "predict":
        if args.task == "caption":
            from src.caption_predict import run_caption_prediction
            run_caption_prediction(args)
        elif args.task == "colorization":
            from src.colorization_predict import run_colorization_prediction
            run_colorization_prediction(args)
        else:
            from src.predict import run_prediction
            run_prediction(args)
    elif args.command == "gradcam":
        from src.grad_cam import run_reports
        run_reports(args)
    elif args.command == "eda":
        splits = load_cub(args.cache_dir)
        if args.part == "summary":
            summarize(splits)
        elif args.part == "images":
            run_image_eda(splits, Path(args.fig_dir), Path(args.table_dir))
        elif args.part == "classes":
            run_class_eda(splits, Path(args.fig_dir), Path(args.table_dir))
        elif args.part == "captions":
            run_caption_eda(splits, Path(args.fig_dir), Path(args.table_dir))
    elif args.command == "clean":
        run_cleaning(load_cub(args.cache_dir), args.val_fraction, args.seed, Path(args.out_dir),
                     Path(args.fig_dir), Path(args.table_dir), Path(args.duplicates), plots=not args.no_plots)
    elif args.command == "augment":
        run_augmentation_demo(load_cub(args.cache_dir), Path(args.fig_dir), args.index, args.n_images,
                              args.n_augmented, args.image_size, args.seed)
    elif args.command == "transfer":
        config = yaml.safe_load(Path(args.config).read_text())
        if args.num_workers is not None:
            config["defaults"]["num_workers"] = args.num_workers
        table_dir, fig_dir, checkpoint_dir = output_dirs(args)
        run_transfer(config, training_runner(args, parser), table_dir, fig_dir, checkpoint_dir, args.runs)
    elif args.command == "tune":
        config = yaml.safe_load(Path(args.config).read_text())
        if args.num_workers is not None:
            config["num_workers"] = args.num_workers
        if args.encoder:
            config["encoder"] = args.encoder
        table_dir, fig_dir, checkpoint_dir = output_dirs(args)
        train_fn = training_runner(args, parser)
        if args.retrain_best:
            retrain_best(config, train_fn, table_dir, checkpoint_dir, args.final_epochs)
        else:
            objective = synthetic_objective if args.dry_run else make_objective(config, train_fn, checkpoint_dir)
            run_tuning(config, objective, table_dir, fig_dir)
    elif args.command == "evaluate" and args.task == "colorization":
        if not args.checkpoint:
            evaluation.error("--task colorization requires --checkpoint")
        from src.colorization_evaluate import run_colorization_evaluation
        try:
            run_colorization_evaluation(args)
        except (OSError, ValueError) as error:
            evaluation.error(str(error))
    elif args.command == "evaluate":
        if args.checkpoint:
            evaluation.error("--checkpoint is for --task colorization; classification reads saved runs (--runs-dir)")
        run_evaluation(Path(args.data_dir), Path(args.runs_dir),
                       Path(args.checkpoint_dir) if args.checkpoint_dir else None,
                       Path(args.table_dir or "outputs/tables/evaluation"),
                       Path(args.fig_dir or "outputs/figures/evaluation"),
                       args.runs, args.test_run, args.num_workers, args.device)
    elif args.command == "caption-baselines":
        from datasets import load_from_disk
        from src.evaluation.caption_baselines import run_caption_baselines
        run_caption_baselines(load_from_disk(args.data_dir), Path(args.table_dir), args.splits, args.seed)
    elif args.command == "tensorboard-import":
        from src.training.tracking import import_saved_runs
        import_saved_runs(args.runs_dir, args.log_dir)
    elif args.command == "tracking-export":
        from src.training.evidence import export_tracking_evidence
        export_tracking_evidence(args.runs_dir, args.out_dir, args.log_dir, args.checkpoint_dir)


if __name__ == "__main__":
    main()
