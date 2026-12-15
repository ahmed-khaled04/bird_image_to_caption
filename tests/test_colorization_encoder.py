"""Synthetic checkpoint coverage. The real Phase 1 file is not needed for these tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from datasets import Dataset
from PIL import Image
import torch
from torch import nn

from src.data.loaders import build_colorization_dataloaders
from src.data.transforms import prepare_colorization_input
from src.models.colorization_encoder import ColorizationEncoder, PHASE_ONE_RUN
from src.models.factory import build_classifier
from src.training.checkpoints import load_checkpoint


class ColorizationEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.directory = Path(temporary.name)
        cls.checkpoint = cls.directory / "synthetic.pth"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            cls.classifier = build_classifier("efficientnet_b0", weights=None).eval()
            with torch.no_grad():
                cls.classifier.encoder.stages[0][0][0].weight.fill_(0.03125)
        cls.run_metadata = {**cls.classifier.checkpoint_config, "name": PHASE_ONE_RUN}
        torch.save({"run": cls.run_metadata, "state_dict": cls.classifier.state_dict()}, cls.checkpoint)

    def test_loads_every_backbone_tensor_exactly(self):
        encoder = ColorizationEncoder(self.checkpoint)
        expected = self.classifier.encoder.state_dict()
        actual = encoder.state_dict()
        self.assertEqual(actual.keys(), expected.keys())
        for name, tensor in actual.items():
            torch.testing.assert_close(tensor, expected[name], rtol=0, atol=0)

    def test_forward_returns_spatial_stages_in_decoder_order(self):
        encoder = ColorizationEncoder(self.checkpoint)
        inputs = torch.randn(1, 3, 224, 224)
        with torch.inference_mode():
            features = encoder(inputs)
            expected = self.classifier.encoder(inputs)
        self.assertEqual(encoder.out_channels, [16, 24, 40, 112, 1280])
        self.assertEqual(encoder.strides, [2, 4, 8, 16, 32])
        self.assertEqual([tuple(feature.shape) for feature in features],
                         [(1, 16, 112, 112), (1, 24, 56, 56), (1, 40, 28, 28), (1, 112, 14, 14), (1, 1280, 7, 7)])
        for feature, reference in zip(features, expected):
            torch.testing.assert_close(feature, reference, rtol=0, atol=0)

    def test_colorization_loader_feeds_frozen_encoder(self):
        split = Dataset.from_dict({"image": [Image.new("RGB", (256, 256), color) for color in ("red", "blue")]})
        loaders = build_colorization_dataloaders({"validation": split}, batch_size=2, num_workers=0)
        grayscale, rgb_target = next(iter(loaders["validation"]))
        gray_before, rgb_before = grayscale.clone(), rgb_target.clone()
        encoder = ColorizationEncoder(self.checkpoint, freeze=True)
        encoder.train()

        features = encoder(prepare_colorization_input(grayscale))

        self.assertFalse(encoder.training)
        self.assertEqual([tuple(feature.shape) for feature in features],
                         [(2, 16, 112, 112), (2, 24, 56, 56), (2, 40, 28, 28), (2, 112, 14, 14), (2, 1280, 7, 7)])
        self.assertTrue(all(torch.isfinite(feature).all() for feature in features))
        self.assertTrue(all(not feature.requires_grad for feature in features))
        torch.testing.assert_close(grayscale, gray_before, rtol=0, atol=0)
        torch.testing.assert_close(rgb_target, rgb_before, rtol=0, atol=0)

    def test_grayscale_preparation_preserves_fine_tuning_gradients(self):
        encoder = ColorizationEncoder(self.checkpoint, freeze=False)
        grayscale = torch.linspace(0, 1, 2 * 32 * 32).reshape(2, 1, 32, 32).requires_grad_()
        features = encoder(prepare_colorization_input(grayscale))

        features[-1].square().mean().backward()

        for gradient in (grayscale.grad, next(encoder.parameters()).grad):
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().max().item(), 0)

    def test_missing_checkpoint_reports_recovery(self):
        with self.assertRaisesRegex(FileNotFoundError, "Google Drive"):
            ColorizationEncoder(self.directory / "missing.pth")

    def test_forward_requires_three_channel_batches(self):
        encoder = ColorizationEncoder(self.checkpoint)
        with self.assertRaisesRegex(ValueError, "expects"):
            encoder(torch.zeros(1, 1, 32, 32))

    def test_other_phase_one_runs_and_architectures_are_rejected(self):
        path = self.directory / "wrong_run.pth"
        for override in ({"name": "efficientnet_b0_finetune"}, {"encoder": "resnet18"},
                         {"architecture": "OtherClassifier"}):
            with self.subTest(override=override):
                torch.save({"run": {**self.run_metadata, **override}, "state_dict": {}}, path)
                with self.assertRaisesRegex(ValueError, "EfficientNet-B0 BirdClassifier"):
                    ColorizationEncoder(path)

    def test_incompatible_classifier_head_is_rejected(self):
        path = self.directory / "wrong_head.pth"
        torch.save({"run": self.run_metadata, "state_dict": {"fc.weight": torch.zeros(1000, 1280)}}, path)
        with self.assertRaisesRegex(ValueError, "200 CUB classes"):
            ColorizationEncoder(path)

    def test_missing_backbone_tensor_fails_strict_loading(self):
        state = self.classifier.state_dict()
        missing = "encoder.stages.0.0.0.weight"
        del state[missing]
        path = self.directory / "incomplete.pth"
        torch.save({"run": self.run_metadata, "state_dict": state}, path)
        with self.assertRaisesRegex(ValueError, "Missing key"):
            ColorizationEncoder(path)

    def test_frozen_encoder_preserves_batchnorm_in_parent_train_mode(self):
        encoder = ColorizationEncoder(self.checkpoint, freeze=True)
        parent = nn.Sequential(encoder)
        batchnorms = [module for module in encoder.modules() if isinstance(module, nn.BatchNorm2d)]
        before = [{name: tensor.clone() for name, tensor in module.named_buffers()} for module in batchnorms]
        parent.train()
        with torch.no_grad():
            parent(torch.randn(2, 3, 32, 32))

        self.assertTrue(parent.training)
        self.assertFalse(encoder.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in encoder.parameters()))
        for module, saved in zip(batchnorms, before):
            self.assertFalse(module.training)
            for name, tensor in module.named_buffers():
                torch.testing.assert_close(tensor, saved[name], rtol=0, atol=0)

    def test_trainable_encoder_updates_weights_and_batchnorm(self):
        encoder = ColorizationEncoder(self.checkpoint, freeze=False)
        weight = next(encoder.parameters())
        batchnorm = next(module for module in encoder.modules() if isinstance(module, nn.BatchNorm2d))
        initial_weight = weight.detach().clone()
        initial_batches = batchnorm.num_batches_tracked.item()
        optimizer = torch.optim.SGD(encoder.parameters(), lr=0.1)

        self.assertTrue(all(parameter.requires_grad for parameter in encoder.parameters()))
        self.assertTrue(batchnorm.training)
        encoder(torch.randn(2, 3, 32, 32))[0].square().mean().backward()
        optimizer.step()
        self.assertIsNotNone(weight.grad)
        self.assertFalse(torch.equal(weight, initial_weight))
        self.assertEqual(batchnorm.num_batches_tracked.item(), initial_batches + 1)
        encoder.eval()
        self.assertFalse(batchnorm.training)

    def test_classifier_checkpoint_still_returns_matching_logits(self):
        classifier, run = load_checkpoint(self.checkpoint)
        inputs = torch.randn(1, 3, 32, 32)
        with torch.inference_mode():
            logits = classifier(inputs)
            reference = self.classifier(inputs)
        self.assertEqual(run, self.run_metadata)
        self.assertEqual(tuple(logits.shape), (1, 200))
        torch.testing.assert_close(logits, reference, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
