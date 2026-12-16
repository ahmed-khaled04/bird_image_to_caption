"""Complete colorization model coverage on a synthetic Phase 1 checkpoint (never the real one)."""
import contextlib
import copy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.colorization_experiment import production_model_factory
from src.data.transforms import prepare_colorization_input
from src.models.colorization_decoder import ColorizationDecoder
from src.models.colorization_encoder import ColorizationEncoder, PHASE_ONE_RUN
from src.models.colorization_model import ColorizationModel, build_colorization_model
from src.models.factory import build_classifier
from src.training.colorization import fit
from src.training.colorization_checkpoints import load_colorization_checkpoint
from src.training.colorization_optimization import build_optimizer


class ColorizationModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.directory = Path(temporary.name)
        cls.checkpoint = cls.directory / "synthetic.pth"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(23)
            classifier = build_classifier("efficientnet_b0", weights=None).eval()
        torch.save({"run": {**classifier.checkpoint_config, "name": PHASE_ONE_RUN},
                    "state_dict": classifier.state_dict()}, cls.checkpoint)

    def make_model(self, *, freeze=True, image_size=64, seed=5):
        encoder = ColorizationEncoder(self.checkpoint, freeze=freeze)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = build_colorization_model(encoder, image_size=image_size)
        return encoder, model

    @staticmethod
    def batch(size=64, count=2, seed=0):
        generator = torch.Generator().manual_seed(seed)
        return torch.rand(count, 1, size, size, generator=generator)

    def test_output_shape_and_range_at_224_and_odd_size(self):
        encoder, model = self.make_model(image_size=224)
        model.eval()
        for height, width in [(224, 224), (100, 70)]:
            with self.subTest(size=(height, width)), torch.inference_mode():
                output = model(torch.rand(2, 1, height, width))
            self.assertEqual(tuple(output.shape), (2, 3, height, width))
            self.assertTrue(torch.isfinite(output).all())
            self.assertGreaterEqual(output.min().item(), 0.0)
            self.assertLessEqual(output.max().item(), 1.0)

    def test_attributes_and_default_decoder(self):
        encoder, model = self.make_model(image_size=96)
        self.assertIs(model.encoder, encoder)
        self.assertIsInstance(model.decoder, ColorizationDecoder)
        self.assertEqual(model.decoder.encoder_channels, encoder.out_channels)
        self.assertEqual(model.decoder.strides, encoder.strides)
        self.assertEqual(model.image_size, 96)
        self.assertIsNone(ColorizationModel(encoder).image_size)
        decoder = ColorizationDecoder(encoder.out_channels, encoder.strides, decoder_channels=(8, 8, 8, 8))
        self.assertIs(ColorizationModel(encoder, decoder).decoder, decoder)

    def test_invalid_image_size_and_mismatched_decoder(self):
        encoder, _ = self.make_model()
        for bad in (0, -224, 224.0, "224", True):
            with self.subTest(image_size=bad), self.assertRaisesRegex(ValueError, "image_size"):
                build_colorization_model(encoder, image_size=bad)
        with self.assertRaisesRegex(ValueError, "encoder channels"):
            ColorizationModel(encoder, ColorizationDecoder([16, 24, 40, 112, 512], encoder.strides))
        with self.assertRaisesRegex(ValueError, "strides"):
            ColorizationModel(encoder, ColorizationDecoder(encoder.out_channels, [1, 2, 4, 8, 16]))

    def test_production_factory_builds_a_model_the_experiment_accepts(self):
        factory = production_model_factory()
        self.assertIs(factory, build_colorization_model)
        encoder = ColorizationEncoder(self.checkpoint)
        model = factory(encoder, image_size=64)
        self.assertIsInstance(model, nn.Module)
        self.assertIs(getattr(model, "encoder", None), encoder)

    def test_prepare_colorization_input_is_applied_exactly_once(self):
        _, model = self.make_model()
        model.eval()
        grayscale = self.batch()
        calls = []

        def counting(tensor):
            calls.append(tensor)
            return prepare_colorization_input(tensor)

        with patch("src.models.colorization_model.prepare_colorization_input", side_effect=counting), \
                torch.inference_mode():
            output = model(grayscale)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0], grayscale)
        with torch.inference_mode():
            manual = model.decoder(model.encoder(prepare_colorization_input(grayscale)), (64, 64))
        torch.testing.assert_close(output, manual, rtol=0, atol=0)

    def test_wrong_inputs_raise_clear_errors(self):
        _, model = self.make_model()
        model.eval()
        with self.assertRaisesRegex(ValueError, r"\(B, 1, H, W\)"):
            model(torch.rand(2, 3, 64, 64))
        with self.assertRaisesRegex(ValueError, r"\(B, 1, H, W\)"):
            model(torch.rand(1, 64, 64))
        with self.assertRaises(TypeError):
            model(torch.zeros(1, 1, 64, 64, dtype=torch.uint8))

    def test_frozen_encoder_gets_no_gradients_and_stays_in_eval(self):
        encoder, model = self.make_model(freeze=True)
        model.train()
        self.assertFalse(encoder.training)
        self.assertTrue(model.decoder.training)
        self.assertTrue(all(not module.training for module in encoder.modules()))
        self.assertTrue(all(not p.requires_grad for p in encoder.parameters()))
        encoder_before = copy.deepcopy(encoder.state_dict())

        output = model(self.batch())
        self.assertTrue(output.requires_grad)
        features = encoder(prepare_colorization_input(self.batch()))
        self.assertTrue(all(not feature.requires_grad for feature in features))
        output.mean().backward()
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.decoder.parameters()))

        optimizer = build_optimizer(model, lr=0.01)
        optimizer.step()
        for name, tensor in encoder.state_dict().items():
            torch.testing.assert_close(tensor, encoder_before[name], rtol=0, atol=0, msg=name)
        model.train()
        model(self.batch())
        for name, tensor in encoder.state_dict().items():
            torch.testing.assert_close(tensor, encoder_before[name], rtol=0, atol=0, msg=name)

    def test_unfrozen_encoder_trains_with_gradients(self):
        encoder, model = self.make_model(freeze=False)
        model.train()
        self.assertTrue(encoder.training)
        before = copy.deepcopy(encoder.state_dict())
        model(self.batch()).mean().backward()
        trainable = [p for p in encoder.parameters() if p.requires_grad]
        self.assertTrue(trainable)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable))
        self.assertTrue(any(p.grad.abs().sum() > 0 for p in trainable))
        self.assertTrue(all(p.grad is not None for p in model.decoder.parameters()))
        build_optimizer(model, lr=0.01, encoder=encoder, encoder_lr=0.001).step()
        self.assertFalse(torch.equal(before["stages.0.0.0.weight"], encoder.state_dict()["stages.0.0.0.weight"]))
        # BatchNorm running statistics update in train mode when the encoder is fine-tuned.
        self.assertFalse(torch.equal(before["stages.0.0.1.running_mean"],
                                     encoder.state_dict()["stages.0.0.1.running_mean"]))

    def test_optimizer_groups(self):
        encoder, model = self.make_model(freeze=True)
        optimizer = build_optimizer(model, lr=0.01, encoder=encoder, encoder_lr=0.001)
        self.assertEqual(len(optimizer.param_groups), 1)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.01)
        grouped = {id(p) for p in optimizer.param_groups[0]["params"]}
        self.assertEqual(grouped, {id(p) for p in model.decoder.parameters()})

        encoder, model = self.make_model(freeze=False)
        optimizer = build_optimizer(model, lr=0.01, encoder=encoder, encoder_lr=0.001)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [0.001, 0.01])
        self.assertEqual({id(p) for p in optimizer.param_groups[0]["params"]}, {id(p) for p in encoder.parameters()})
        self.assertEqual({id(p) for p in optimizer.param_groups[1]["params"]},
                         {id(p) for p in model.decoder.parameters()})

    def test_state_dict_round_trip_reproduces_outputs(self):
        _, model = self.make_model(seed=1)
        model.eval()
        grayscale = self.batch()
        with torch.inference_mode():
            expected = model(grayscale)
        _, rebuilt = self.make_model(seed=2)
        rebuilt.eval()
        with torch.inference_mode():
            self.assertFalse(torch.allclose(rebuilt(grayscale), expected))
        path = self.directory / "round_trip.pth"
        torch.save(model.state_dict(), path)
        rebuilt.load_state_dict(torch.load(path, weights_only=True))
        with torch.inference_mode():
            torch.testing.assert_close(rebuilt(grayscale), expected, rtol=0, atol=0)

    def test_tiny_overfit_reduces_loss_with_frozen_encoder(self):
        _, model = self.make_model(freeze=True)
        model.train()
        grayscale = self.batch(64, 2, seed=3)
        target = (0.7 * torch.tensor([0.9, 0.2, 0.1]).view(1, 3, 1, 1) + 0.3 * grayscale).clamp(0, 1)
        optimizer = build_optimizer(model, lr=0.01)
        losses = []
        for _ in range(15):
            optimizer.zero_grad()
            loss = nn.functional.l1_loss(model(grayscale), target)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        self.assertLess(losses[-1], losses[0] * 0.5)

    def test_fit_trains_checkpoints_and_resumes_the_real_model(self):
        _, model = self.make_model(freeze=True)
        grayscale = self.batch(64, 4, seed=6)
        rgb = torch.rand(4, 3, 64, 64, generator=torch.Generator().manual_seed(7))
        loaders = {"train": DataLoader(TensorDataset(grayscale, rgb), batch_size=2),
                   "validation": DataLoader(TensorDataset(grayscale[:2], rgb[:2]), batch_size=2)}
        optimizer = build_optimizer(model, lr=0.01)
        encoder_before = copy.deepcopy(model.encoder.state_dict())
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            result = fit(model, loaders, nn.L1Loss(), optimizer, "cpu", 1, seed=0, checkpoint_dir=temporary)
            self.assertEqual(len(result["history"]), 1)
            self.assertTrue(Path(result["latest_checkpoint_path"]).is_file())
            checkpoint = load_colorization_checkpoint(result["latest_checkpoint_path"])
            self.assertEqual(checkpoint["metadata"]["architecture"]["class"],
                             "src.models.colorization_model.ColorizationModel")

            encoder, resumed = self.make_model(freeze=True, seed=9)
            resumed_optimizer = build_optimizer(resumed, lr=0.01)
            result = fit(resumed, loaders, nn.L1Loss(), resumed_optimizer, "cpu", 2, seed=0,
                         checkpoint_dir=temporary, resume_from=result["latest_checkpoint_path"])
        self.assertEqual([entry["epoch"] for entry in result["history"]], [1, 2])
        for name, tensor in model.encoder.state_dict().items():
            torch.testing.assert_close(tensor, encoder_before[name], rtol=0, atol=0, msg=name)
        for name, tensor in encoder.state_dict().items():
            torch.testing.assert_close(tensor, encoder_before[name], rtol=0, atol=0, msg=name)


if __name__ == "__main__":
    unittest.main()
