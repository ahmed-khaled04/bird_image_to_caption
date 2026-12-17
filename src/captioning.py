"""Train one caption decoder from a config file: the whole Task 2.2 training run in one call.

    python -m src.captioning --config configs/lstm.yaml
    python -m src.captioning --config configs/gru.yaml --limit 32 --epochs 1    # quick check that it runs

run_caption_training does, in order:
    1. seed everything, so a run can be repeated;
    2. load the cleaned splits and build the vocabulary from the train captions only;
    3. load the frozen Milestone 1 encoder;
    4. build the caption DataLoaders (train, validation, validation_references). With data.cache_features, the
       encoder runs once per image and its features are saved in data/features/ (reused by later runs), so the
       epochs train the decoder on saved features instead of re-encoding every image for each of its captions;
       then build the decoder named by `decoder` in the config;
    5. train with fit_caption. After every epoch the model captions the validation images on its own and those
       captions are scored (BLEU-1..4, ROUGE-L, CIDEr) against all their references; `training.metric` (CIDEr in
       the configs) picks the best epoch. Everything is logged to TensorBoard, with a few sample captions;
    6. save the best epoch as a caption checkpoint (decoder + vocabulary + encoder file + history).

The CLI (src/cli.py, `train --task caption`) can call run_caption_training with the same arguments.
"""
import argparse
import copy
from pathlib import Path
import random

import numpy as np
import torch
import yaml
from datasets import DatasetDict

from src.data.feature_cache import build_cached_caption_dataloaders, load_or_compute_features
from src.data.loaders import build_caption_dataloaders
from src.data.vocabulary import DEFAULT_MIN_FREQ, Vocabulary
from src.experiment import count_parameters, load_processed, pick_device
from src.models.caption_encoder import FrozenCaptionEncoder
from src.models.factory import build_decoder
from src.training.caption_checkpoints import save_caption_checkpoint
from src.training.caption_trainer import build_optimizer, build_scheduler, fit_caption
from src.training.generation import CAPTION_METRICS, DEFAULT_MAX_LEN, make_caption_score_fn, sample_captions
from src.training.tracking import CaptionTensorBoardRun


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_vocabulary(train_split, min_freq: int = DEFAULT_MIN_FREQ) -> Vocabulary:
    """Words of the train captions only: validation and test words the model never trained on become <unk>."""
    return Vocabulary.build((caption for captions in train_split["captions"] for caption in captions), min_freq)


class _EpochLogger:
    """fit_caption's tracker: logs the epoch's numbers, then shows a few greedy captions for validation images
    in the console and in TensorBoard, so you can watch them improve."""

    def __init__(self, tracking, encoder, decoder, loader, vocab, device, max_len, samples):
        self.tracking, self.encoder, self.decoder, self.loader = tracking, encoder, decoder, loader
        self.vocab, self.device, self.max_len, self.samples = vocab, device, max_len, samples

    def log_epoch(self, row):
        self.tracking.log_epoch(row)
        if self.samples:
            pairs = sample_captions(self.encoder, self.decoder, self.loader, self.vocab, self.device,
                                    n=self.samples, max_len=self.max_len)
            self.tracking.log_captions(row["epoch"], pairs)
            for generated, reference in pairs[:2]:
                print(f"    generated: {generated}\n    reference: {reference}")


def run_caption_training(config: dict, *, data_dir=None, limit: int = None, epochs: int = None,
                         encoder_checkpoint=None, device=None, num_workers: int = None, log_dir=None,
                         checkpoint_dir=None, score_fn=None, samples: int = 5, feature_dir=None,
                         cache_features: bool = None) -> dict:
    """Train the decoder a caption config describes; see the module docstring for the steps.

    The keyword arguments override the config for one run: data_dir, limit (first N images of each split, for
    a quick check), epochs, encoder_checkpoint, device (default: cuda, then mps, then cpu), num_workers.
    log_dir: TensorBoard root (default outputs/tensorboard/captioning). checkpoint_dir: inside models/.
    score_fn: what scores each epoch for fit_caption. By default (training.score_captions true) the validation
        images are captioned greedily and scored with src.evaluation.captioning.caption_scores; pass one to replace
        that, or set training.score_captions false to train on the validation loss alone (faster).
    samples: how many sample captions to show each epoch.
    feature_dir / cache_features: where cached features go (default data/features) / override data.cache_features.
    Returns the fit_caption result plus checkpoint_path, tensorboard_dir and vocab_size.
    """
    config = copy.deepcopy(config)
    data_cfg, training = config.setdefault("data", {}), config.setdefault("training", {})
    generation = config.setdefault("generation", {})
    if epochs is not None:
        training["epochs"] = epochs
    if num_workers is not None:
        data_cfg["num_workers"] = num_workers
    if encoder_checkpoint is not None:
        config["encoder_checkpoint"] = str(encoder_checkpoint)
    if cache_features is not None:
        data_cfg["cache_features"] = cache_features
    config.setdefault("name", config["decoder"])
    metric = training.get("metric", "val_loss")
    score_captions = score_fn is not None or training.get("score_captions", True)
    if metric != "val_loss" and score_fn is None:
        if metric not in CAPTION_METRICS:
            raise ValueError(f"training.metric '{metric}' is not val_loss or one of {CAPTION_METRICS}")
        if not score_captions:
            raise ValueError(f"training.metric '{metric}' needs training.score_captions: true")
    cache_features = data_cfg.get("cache_features", False)
    if cache_features and data_cfg.get("augment", False):
        raise ValueError("data.cache_features needs data.augment: false (saved features cannot be augmented)")
    device = torch.device(device) if device is not None else pick_device()
    seed = training.get("seed", 42)
    seed_everything(seed)

    data = load_processed(Path(data_dir or data_cfg.get("data_dir", "data/processed")), limit)
    data = DatasetDict({name: data[name] for name in ["train", "validation"]})  # the test split stays unseen
    vocab = build_vocabulary(data["train"], data_cfg.get("min_freq", DEFAULT_MIN_FREQ))
    encoder = FrozenCaptionEncoder.from_checkpoint(config["encoder_checkpoint"], expected_encoder=config["encoder"],
                                                   device=device)
    image_size, batch_size = data_cfg.get("image_size", 224), data_cfg.get("batch_size", 64)
    max_words, workers = data_cfg.get("max_words", 32), data_cfg.get("num_workers", 2)
    if cache_features:
        features = {name: load_or_compute_features(encoder, split, name, image_size, batch_size, device, workers,
                                                   data_cfg.get("feature_dtype", "float16"), feature_dir)
                    for name, split in data.items()}
        loaders = build_cached_caption_dataloaders(features, data, vocab, batch_size, seed, max_words)
        batch_encoder = None  # the batches already hold the features
    else:
        loaders = build_caption_dataloaders(data, vocab, image_size=image_size, batch_size=batch_size,
                                            num_workers=workers, seed=seed, max_words=max_words,
                                            augment=data_cfg.get("augment", False))
        batch_encoder = encoder
    decoder = build_decoder(config["decoder"], feature_dim=encoder.feature_dim, vocab_size=vocab.vocab_size,
                            pad_id=vocab.pad_id, sos_id=vocab.sos_id, eos_id=vocab.eos_id,
                            **config.get("decoder_args", {})).to(device)
    max_len = generation.get("max_len", DEFAULT_MAX_LEN)
    if score_fn is None and score_captions:
        score_fn = make_caption_score_fn(batch_encoder, loaders["validation_references"], vocab, device, max_len=max_len,
                                         beam_size=generation.get("score_beam_size", 1),
                                         limit=training.get("score_limit"))
    optimizer = build_optimizer(decoder, training)
    scheduler, per_step = build_scheduler(optimizer, training, steps_per_epoch=len(loaders["train"]))

    trainable, total = count_parameters(decoder)
    run = {**config, "vocab_size": vocab.vocab_size, "feature_dim": encoder.feature_dim, "device": str(device),
           "decoder_parameters": trainable, "limit": limit, "metric": metric, "score_captions": score_captions,
           "cache_features": cache_features,
           "train_captions": len(loaders["train"].dataset), "validation_images": len(data["validation"])}
    print(f"=== {config['name']}: {config['decoder']} decoder, {trainable:,} trainable weights, vocabulary "
          f"{vocab.vocab_size}, {run['train_captions']:,} training captions, {training['epochs']} epochs on {device}")

    with CaptionTensorBoardRun(run, log_dir) as tracking:
        logger = _EpochLogger(tracking, batch_encoder, decoder, loaders["validation_references"], vocab, device,
                              max_len, samples)
        result = fit_caption(batch_encoder, decoder, loaders, optimizer, device, training["epochs"], vocab.pad_id,
                             grad_clip=training.get("grad_clip"), label_smoothing=training.get("label_smoothing", 0.0),
                             scheduler=scheduler, scheduler_per_step=per_step, score_fn=score_fn,
                             metric=metric, early_stopping=training.get("early_stopping"),
                             tracker=logger)
        path = save_caption_checkpoint(decoder, vocab, run, epoch=result["best_epoch"], metric_name=result["metric"],
                                       metric_value=result["best_value"], history=result["history"],
                                       encoder_config=encoder.checkpoint_config, state_dict=result["best_state"],
                                       directory=checkpoint_dir)
        tracking.complete(result["best_epoch"], result["metric"], result["best_value"], path, seconds=result["seconds"])
    return {**result, "checkpoint_path": str(path), "tensorboard_dir": str(tracking.log_dir),
            "vocab_size": vocab.vocab_size}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.captioning", description="Train one caption decoder")
    parser.add_argument("--config", required=True, help="e.g. configs/lstm.yaml")
    parser.add_argument("--data-dir", help="Cleaned splits (default: the config's data.data_dir)")
    parser.add_argument("--limit", type=int, help="Only the first N images of each split, for a quick check")
    parser.add_argument("--epochs", type=int, help="Override training.epochs")
    parser.add_argument("--encoder-checkpoint", help="Override the config's Milestone 1 encoder checkpoint")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], help="Default: cuda, then mps, then cpu")
    parser.add_argument("--num-workers", type=int, help="DataLoader workers (0 avoids shared-memory limits)")
    parser.add_argument("--log-dir", help="TensorBoard root (default outputs/tensorboard/captioning)")
    parser.add_argument("--checkpoint-dir", help="Folder inside models/ for the checkpoint (default models/)")
    parser.add_argument("--feature-dir", help="Where cached encoder features go (default data/features)")
    parser.add_argument("--no-feature-cache", action="store_true",
                        help="Encode the images every epoch instead of using cached features")
    args = parser.parse_args(argv)
    config = yaml.safe_load(Path(args.config).read_text())
    result = run_caption_training(config, data_dir=args.data_dir, limit=args.limit, epochs=args.epochs,
                                  encoder_checkpoint=args.encoder_checkpoint, device=args.device,
                                  num_workers=args.num_workers, log_dir=args.log_dir,
                                  checkpoint_dir=args.checkpoint_dir, feature_dir=args.feature_dir,
                                  cache_features=False if args.no_feature_cache else None)
    print("checkpoint:", result["checkpoint_path"])
    print("TensorBoard:", result["tensorboard_dir"])


if __name__ == "__main__":
    main()
