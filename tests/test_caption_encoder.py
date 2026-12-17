"""Frozen caption encoder on tiny random models and a hand-written checkpoint; no Milestone 1 weights needed."""
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from src.models.caption_encoder import FrozenCaptionEncoder
from src.models.factory import build_classifier
from src.models.pretrained import EfficientNetEncoder

WIDTHS = [4, 8]  # tiny scratch encoder: 32x32 input -> stem 16x16 -> one stage 8x8 with 8 channels


def tiny_classifier():
    torch.manual_seed(0)
    return build_classifier("scratch", num_classes=5, widths=WIDTHS)


def save_tiny_checkpoint(path: Path, classifier) -> None:
    """The fields load_checkpoint reads, in the layout save_checkpoint writes."""
    run = {"encoder": "scratch", "dropout": 0.3, "freeze": False, "encoder_kwargs": {"widths": WIDTHS}}
    torch.save({"run": run, "state_dict": classifier.state_dict()}, path)


class FrozenCaptionEncoderTests(unittest.TestCase):
    def setUp(self):
        self.classifier = tiny_classifier()
        self.encoder = FrozenCaptionEncoder(self.classifier.encoder)
        self.images = torch.randn(2, 3, 32, 32)

    def test_features_are_the_last_map_as_regions(self):
        features = self.encoder(self.images)
        last = self.classifier.encoder(self.images)[-1]                  # (2, 8, 8, 8)
        self.assertEqual(tuple(features.shape), (2, 8 * 8, 8))           # (B, N regions, D)
        self.assertEqual(self.encoder.feature_dim, 8)
        # region r * w + c is grid cell (r, c): rows are read left to right, top to bottom
        torch.testing.assert_close(features[:, 3 * 8 + 5], last[:, :, 3, 5])

    def test_no_gradients(self):
        self.assertFalse(any(p.requires_grad for p in self.encoder.parameters()))
        self.assertFalse(self.encoder(self.images).requires_grad)

    def test_stays_in_eval_mode(self):
        parent = nn.ModuleDict({"encoder": self.encoder, "decoder": nn.Linear(8, 8)})
        parent.train()                                                   # what a training loop does each epoch
        self.assertFalse(any(m.training for m in self.encoder.modules()))
        self.assertTrue(parent["decoder"].training)

    def test_batchnorm_statistics_do_not_change(self):
        before = {k: v.clone() for k, v in self.encoder.state_dict().items()}
        self.encoder.train()
        self.encoder(self.images * 5 + 3)                                 # inputs far from the running stats
        for key, value in self.encoder.state_dict().items():
            torch.testing.assert_close(value, before[key], msg=key)

    def test_efficientnet_gives_49_regions_of_1280(self):
        encoder = FrozenCaptionEncoder(EfficientNetEncoder(weights=None))
        self.assertEqual(tuple(encoder(torch.randn(1, 3, 224, 224)).shape), (1, 49, 1280))
        self.assertEqual(encoder.feature_dim, 1280)


class FromCheckpointTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "tiny.pth"
        self.classifier = tiny_classifier()
        save_tiny_checkpoint(self.path, self.classifier)

    def test_loads_the_trained_encoder_weights(self):
        encoder = FrozenCaptionEncoder.from_checkpoint(self.path, expected_encoder="scratch")
        images = torch.randn(2, 3, 32, 32)
        self.classifier.eval()
        expected = self.classifier.encoder(images)[-1].flatten(2).transpose(1, 2)
        torch.testing.assert_close(encoder(images), expected)
        self.assertFalse(any(p.requires_grad for p in encoder.parameters()))
        self.assertEqual(encoder.checkpoint_config, {"encoder": "scratch", "encoder_checkpoint": str(self.path)})

    def test_wrong_architecture_is_refused(self):
        with self.assertRaisesRegex(ValueError, "efficientnet_b0"):
            FrozenCaptionEncoder.from_checkpoint(self.path, expected_encoder="efficientnet_b0")

    def test_missing_file_is_refused(self):
        with self.assertRaises(FileNotFoundError):
            FrozenCaptionEncoder.from_checkpoint(self.path.with_name("missing.pth"))


if __name__ == "__main__":
    unittest.main()
