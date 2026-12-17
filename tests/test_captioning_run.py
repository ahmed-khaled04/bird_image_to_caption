"""The whole caption training run on a tiny saved dataset and a tiny encoder checkpoint; CPU, a few seconds."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from datasets import Dataset, DatasetDict, Features, Image, Sequence, Value
from PIL import Image as PILImage

from src.captioning import build_vocabulary, run_caption_training
from src.models.factory import build_classifier
from src.training import checkpoints, tracking
from src.training.caption_checkpoints import load_caption_checkpoint

CAPTIONS = ["a small bird with a red crown", "this bird has a red crown and black wings",
            "a bird with black wings", "a small red bird"]


def tiny_split(count, seed):
    rng = np.random.default_rng(seed)
    images = [PILImage.fromarray(rng.integers(0, 255, (40, 40, 3), dtype=np.uint8)) for _ in range(count)]
    captions = [[CAPTIONS[(i + j) % len(CAPTIONS)] for j in range(3)] for i in range(count)]
    features = Features({"image": Image(), "captions": Sequence(Value("string"))})
    return Dataset.from_dict({"image": images, "captions": captions}, features=features)


class RunCaptionTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        for target in [patch.object(checkpoints, "MODELS_DIR", self.root / "models"),
                       patch.object(tracking, "LOGS_DIR", self.root / "logs")]:
            target.start()
            self.addCleanup(target.stop)
        DatasetDict(train=tiny_split(6, 0), validation=tiny_split(3, 1), test=tiny_split(2, 2)).save_to_disk(
            str(self.root / "data"))
        classifier = build_classifier("scratch", num_classes=5, widths=[4, 8])
        self.encoder_path = self.root / "encoder.pth"
        torch.save({"run": {"encoder": "scratch", "dropout": 0.3, "encoder_kwargs": {"widths": [4, 8]}},
                    "state_dict": classifier.state_dict()}, self.encoder_path)
        self.config = {
            "task": "caption", "decoder": "gru", "encoder": "scratch", "encoder_checkpoint": str(self.encoder_path),
            "decoder_args": {"embed_dim": 8, "hidden_dim": 16, "dropout": 0.0},
            "data": {"data_dir": str(self.root / "data"), "image_size": 32, "min_freq": 1, "batch_size": 4,
                     "num_workers": 0},
            "training": {"epochs": 2, "lr": 1e-2, "grad_clip": 5.0, "scheduler": "plateau", "seed": 0},
            "generation": {"max_len": 8},
        }

    def test_trains_logs_and_saves_a_loadable_checkpoint(self):
        result = run_caption_training(self.config, device="cpu", samples=2)
        self.assertEqual(len(result["history"]), 2)
        words = {word for caption in CAPTIONS for word in caption.split()}
        self.assertEqual(result["vocab_size"], 4 + len(words))       # specials + every train word (min_freq 1)
        decoder, vocab, metadata = load_caption_checkpoint(result["checkpoint_path"])
        self.assertEqual(metadata["decoder_config"]["decoder"], self.config["decoder"])
        self.assertEqual(metadata["encoder"]["encoder_checkpoint"], str(self.encoder_path))
        self.assertEqual(metadata["run"]["train_captions"], 6 * 3)
        self.assertEqual(metadata["epoch"], result["best_epoch"])
        self.assertEqual(vocab.vocab_size, result["vocab_size"])
        record = json.loads((Path(result["tensorboard_dir"]) / "run.json").read_text())
        self.assertEqual(record["status"], "completed")
        self.assertTrue(Path(result["tensorboard_dir"]).is_relative_to(self.root / "logs" / "captioning"))

    def test_overrides_and_the_config_is_not_changed(self):
        result = run_caption_training(self.config, device="cpu", epochs=1, limit=2, samples=0)
        self.assertEqual(len(result["history"]), 1)
        self.assertEqual(self.config["training"]["epochs"], 2)
        _, _, metadata = load_caption_checkpoint(result["checkpoint_path"])
        self.assertEqual(metadata["run"]["train_captions"], 2 * 3)

    def test_wrong_encoder_checkpoint_is_refused_early(self):
        self.config["encoder"] = "efficientnet_b0"
        with self.assertRaisesRegex(ValueError, "scratch"):
            run_caption_training(self.config, device="cpu")

    def test_scores_captions_every_epoch_by_default(self):
        result = run_caption_training(self.config, device="cpu", samples=0)
        for row in result["history"]:
            for key in ["bleu1", "bleu4", "rouge_l", "cider"]:
                self.assertIn(key, row)
        self.assertEqual(result["metric"], "val_loss")              # the test config does not set a metric

    def test_cider_picks_the_best_epoch(self):
        self.config["training"].update(metric="cider", epochs=3)
        result = run_caption_training(self.config, device="cpu", samples=0)
        ciders = [row["cider"] for row in result["history"]]
        # the highest CIDEr; among equal CIDEr, the lowest validation loss (commit 8's tie rule)
        best = min((row for row in result["history"] if row["cider"] == max(ciders)), key=lambda row: row["val_loss"])
        self.assertEqual(result["best_epoch"], best["epoch"])
        _, _, metadata = load_caption_checkpoint(result["checkpoint_path"])
        self.assertEqual((metadata["metric_name"], metadata["metric_value"]), ("cider", max(ciders)))

    def test_scoring_can_be_switched_off(self):
        self.config["training"]["score_captions"] = False
        result = run_caption_training(self.config, device="cpu", epochs=1, samples=0)
        self.assertNotIn("cider", result["history"][0])

    def test_bad_metric_settings_are_refused_before_training(self):
        self.config["training"]["metric"] = "accuracy"
        with self.assertRaisesRegex(ValueError, "accuracy"):
            run_caption_training(self.config, device="cpu")
        self.config["training"].update(metric="cider", score_captions=False)
        with self.assertRaisesRegex(ValueError, "score_captions"):
            run_caption_training(self.config, device="cpu")

    def test_vocabulary_comes_from_train_only(self):
        vocab = build_vocabulary(Dataset.from_dict({"captions": [["red bird", "red crown"]]}), min_freq=2)
        self.assertEqual(vocab.itos[4:], ["red"])


if __name__ == "__main__":
    unittest.main()
