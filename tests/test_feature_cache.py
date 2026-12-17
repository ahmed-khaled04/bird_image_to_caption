"""Cached encoder features: same numbers and samples as encoding live, reused across runs, never stale."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from src.captioning import build_vocabulary, run_caption_training
from src.data.dataset import CaptionDataset, CaptionReferenceDataset, caption_collate
from src.data.feature_cache import (build_cached_caption_dataloaders, cache_path, compute_features,
                                    load_or_compute_features)
from src.data.transforms import eval_transform
from src.models.caption_encoder import FrozenCaptionEncoder
from src.models.factory import build_classifier
from src.training import checkpoints, tracking
from src.training.caption_checkpoints import load_caption_checkpoint
from tests.test_captioning_run import RunCaptionTrainingTests, tiny_split

SIZE = 32


class FeatureCacheTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.split = tiny_split(5, 0)
        self.encoder_path = self.root / "encoder.pth"
        self.save_encoder(self.encoder_path, seed=0)
        self.encoder = FrozenCaptionEncoder.from_checkpoint(self.encoder_path)

    def save_encoder(self, path, seed):
        torch.manual_seed(seed)
        classifier = build_classifier("scratch", num_classes=5, widths=[4, 8])
        torch.save({"run": {"encoder": "scratch", "dropout": 0.3, "encoder_kwargs": {"widths": [4, 8]}},
                    "state_dict": classifier.state_dict()}, path)

    def live_features(self):
        images = torch.stack([eval_transform(SIZE)(row["image"]) for row in self.split])
        return self.encoder(images)

    def test_features_equal_the_live_encoder(self):
        cached = compute_features(self.encoder, self.split, SIZE, batch_size=2, dtype="float32")
        torch.testing.assert_close(cached, self.live_features())
        half = compute_features(self.encoder, self.split, SIZE, batch_size=2)
        self.assertEqual(half.dtype, torch.float16)
        torch.testing.assert_close(half.float(), self.live_features(), atol=1e-2, rtol=1e-2)

    def test_second_call_loads_without_the_encoder(self):
        first = load_or_compute_features(self.encoder, self.split, "train", SIZE, directory=self.root / "cache")
        with patch("src.data.feature_cache.compute_features", side_effect=AssertionError("encoded again")):
            second = load_or_compute_features(self.encoder, self.split, "train", SIZE, directory=self.root / "cache")
        torch.testing.assert_close(first, second)
        self.assertEqual(len(list((self.root / "cache").glob("*.pt"))), 1)
        self.assertEqual(list((self.root / "cache").glob(".features-*")), [])   # no temporary file left

    def test_cache_name_changes_with_encoder_split_size_and_dtype(self):
        config = self.encoder.checkpoint_config
        base = cache_path(config, self.split, "train", SIZE)
        other_encoder = self.root / "other.pth"
        self.save_encoder(other_encoder, seed=1)
        changed = [
            cache_path({**config, "encoder_checkpoint": str(other_encoder)}, self.split, "train", SIZE),
            cache_path(config, self.split.select(range(3)), "train", SIZE),       # e.g. a --limit run
            cache_path(config, self.split, "validation", SIZE),
            cache_path(config, self.split, "train", 64),
            cache_path(config, self.split, "train", SIZE, "float32"),
        ]
        self.assertEqual(len({base, *changed}), 6)
        # the same encoder file copied elsewhere (Colab, Drive) keeps its cache
        copy = self.root / "copy.pth"
        copy.write_bytes(self.encoder_path.read_bytes())
        self.assertEqual(cache_path({**config, "encoder_checkpoint": str(copy)}, self.split, "train", SIZE), base)

    def test_wrong_sized_cache_is_refused(self):
        path = cache_path(self.encoder.checkpoint_config, self.split, "train", SIZE, directory=self.root)
        torch.save(torch.zeros(2, 4, 8, dtype=torch.float16), path)
        with self.assertRaisesRegex(ValueError, "delete it"):
            load_or_compute_features(self.encoder, self.split, "train", SIZE, directory=self.root)
        with self.assertRaises(ValueError):
            load_or_compute_features(self.encoder, self.split, "train", SIZE, dtype="int8", directory=self.root)

    def test_cached_loaders_match_the_image_loaders(self):
        """Same samples in the same order, with the image replaced by its features."""
        data = {"train": self.split, "validation": tiny_split(3, 1)}
        vocab = build_vocabulary(self.split, min_freq=1)
        features = {name: compute_features(self.encoder, split, SIZE, dtype="float32") for name, split in data.items()}
        loaders = build_cached_caption_dataloaders(features, data, vocab, batch_size=4, seed=7)
        self.assertEqual(set(loaders), {"train", "validation", "validation_references"})

        image_train = DataLoader(CaptionDataset(self.split, vocab, eval_transform(SIZE)), batch_size=4, shuffle=True,
                                 collate_fn=caption_collate, generator=torch.Generator().manual_seed(7))
        for (cached, tokens, lengths), (images, image_tokens, image_lengths) in zip(loaders["train"], image_train):
            torch.testing.assert_close(cached, self.encoder(images))
            torch.testing.assert_close(tokens, image_tokens)
            torch.testing.assert_close(lengths, image_lengths)

        references = loaders["validation_references"]
        image_references = CaptionReferenceDataset(data["validation"], eval_transform(SIZE))
        self.assertEqual(references.dataset.references, image_references.references)
        cached, rows = next(iter(references))
        self.assertEqual(rows.tolist(), [0, 1, 2])
        self.assertEqual(cached.dtype, torch.float32)


class CachedTrainingRunTests(RunCaptionTrainingTests):
    """The whole training run with data.cache_features on (inherits the tiny dataset and encoder setup)."""

    def setUp(self):
        super().setUp()
        self.config["data"]["cache_features"] = True
        self.features = self.root / "features"

    def test_cached_run_gives_the_same_model_as_encoding_live(self):
        self.config["data"]["feature_dtype"] = "float32"     # float16 rounding would make them differ slightly
        live = run_caption_training(self.config, device="cpu", samples=0, cache_features=False)
        cached = run_caption_training(self.config, device="cpu", samples=0, feature_dir=self.features)
        for live_row, cached_row in zip(live["history"], cached["history"]):
            self.assertAlmostEqual(live_row["val_loss"], cached_row["val_loss"], places=4)
            self.assertAlmostEqual(live_row["cider"], cached_row["cider"], places=4)
        live_decoder, _, _ = load_caption_checkpoint(live["checkpoint_path"])
        cached_decoder, _, metadata = load_caption_checkpoint(cached["checkpoint_path"])
        for name, tensor in live_decoder.state_dict().items():
            torch.testing.assert_close(cached_decoder.state_dict()[name], tensor, atol=1e-4, rtol=1e-4)
        self.assertTrue(metadata["run"]["cache_features"])
        self.assertEqual(len(list(self.features.glob("*.pt"))), 2)   # train and validation

    def test_second_run_reuses_the_cache(self):
        run_caption_training(self.config, device="cpu", epochs=1, samples=0, feature_dir=self.features)
        with patch("src.data.feature_cache.compute_features", side_effect=AssertionError("encoded again")):
            run_caption_training(self.config, device="cpu", epochs=1, samples=0, feature_dir=self.features)

    def test_cache_with_augmentation_is_refused(self):
        self.config["data"]["augment"] = True
        with self.assertRaisesRegex(ValueError, "augment"):
            run_caption_training(self.config, device="cpu", feature_dir=self.features)


if __name__ == "__main__":
    unittest.main()
