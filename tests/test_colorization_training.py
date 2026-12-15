"""Exercise the trainer with small models and synthetic grayscale/RGB pairs."""

import contextlib
import copy
import io
import unittest

from datasets import Dataset
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.loaders import build_colorization_dataloaders
from src.data.transforms import prepare_colorization_input
from src.models.pretrained import PretrainedEncoder
from src.training.colorization import fit, train_one_epoch, validate_one_epoch


class ConstantRGB(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.zeros(()))

    def forward(self, grayscale):
        return self.value.expand(len(grayscale), 3, *grayscale.shape[2:])


class TinyColorizer(nn.Module):
    def __init__(self, *, freeze):
        super().__init__()
        stage = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4))
        self.encoder = PretrainedEncoder([stage], [4], freeze=freeze)
        self.decoder = nn.Conv2d(4, 3, 1)
        self.forward_calls = []

    def forward(self, grayscale):
        self.forward_calls.append((tuple(grayscale.shape), self.training, torch.is_grad_enabled()))
        features = self.encoder(prepare_colorization_input(grayscale))
        return self.decoder(features[-1]).sigmoid()


def make_loader(values):
    grayscale = torch.zeros(len(values), 1, 4, 4)
    rgb = torch.tensor(values, dtype=torch.float32).reshape(-1, 1, 1, 1)
    return DataLoader(TensorDataset(grayscale, rgb.expand(-1, 3, 4, 4)), batch_size=2)


class ColorizationTrainingTests(unittest.TestCase):
    def assert_state_equal(self, before, after):
        self.assertEqual(before.keys(), after.keys())
        for name in before:
            with self.subTest(tensor=name):
                torch.testing.assert_close(before[name], after[name], rtol=0, atol=0)

    def test_training_updates_decoder_and_preserves_frozen_encoder(self):
        model = TinyColorizer(freeze=True)
        model.eval()
        encoder_before = copy.deepcopy(model.encoder.state_dict())
        decoder_before = model.decoder.bias.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        train_one_epoch(model, make_loader([0, 0, 0]), nn.L1Loss(), optimizer, "cpu")

        self.assertFalse(torch.equal(decoder_before, model.decoder.bias))
        self.assertFalse(model.encoder.training)
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))
        self.assert_state_equal(encoder_before, model.encoder.state_dict())
        self.assertEqual(model.forward_calls, [((2, 1, 4, 4), True, True), ((1, 1, 4, 4), True, True)])

    def test_validation_preserves_parameters_buffers_gradients_and_optimizer(self):
        model = TinyColorizer(freeze=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
        loader = make_loader([0, 0, 0])
        train_one_epoch(model, loader, nn.L1Loss(), optimizer, "cpu")
        model_before = copy.deepcopy(model.state_dict())
        optimizer_before = copy.deepcopy(optimizer.state_dict())
        gradients_before = {name: p.grad.clone() for name, p in model.named_parameters()}
        model.forward_calls.clear()

        def loss_fn(prediction, target):
            self.assertFalse(torch.is_grad_enabled())
            self.assertFalse(prediction.requires_grad)
            return nn.functional.l1_loss(prediction, target)

        validate_one_epoch(model, loader, loss_fn, "cpu")

        self.assertEqual(model.forward_calls, [((2, 1, 4, 4), False, False), ((1, 1, 4, 4), False, False)])
        self.assert_state_equal(model_before, model.state_dict())
        self.assert_state_equal(gradients_before, {name: p.grad for name, p in model.named_parameters()})
        optimizer_after = optimizer.state_dict()
        self.assertEqual(optimizer_before["param_groups"], optimizer_after["param_groups"])
        self.assertEqual(optimizer_before["state"].keys(), optimizer_after["state"].keys())
        for parameter, state in optimizer_before["state"].items():
            self.assert_state_equal(state, optimizer_after["state"][parameter])

    def test_epoch_means_weight_the_partial_batch_by_sample_count(self):
        model = ConstantRGB()
        loader = make_loader([0, 0, 1])
        optimizer = torch.optim.SGD(model.parameters(), lr=0)
        self.assertAlmostEqual(train_one_epoch(model, loader, nn.L1Loss(), optimizer, "cpu"), 1 / 3)
        self.assertAlmostEqual(validate_one_epoch(model, loader, nn.L1Loss(), "cpu"), 1 / 3)

    def test_fit_selects_validation_minimum_and_keeps_independent_best_state(self):
        model = ConstantRGB()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.3)

        def unexpected_test_batches():
            self.fail("fit must use only the train and validation splits")
            yield

        loaders = {"train": make_loader([1]), "validation": make_loader([0.3]), "test": unexpected_test_batches()}
        progress = io.StringIO()
        with contextlib.redirect_stdout(progress):
            result = fit(model, loaders, nn.L1Loss(), optimizer, "cpu", epochs=3)

        self.assertIn("epoch 3/3", progress.getvalue())
        self.assertEqual([entry["epoch"] for entry in result["history"]], [1, 2, 3])
        self.assertTrue(all(entry["seconds"] >= 0 for entry in result["history"]))
        self.assertLess(result["history"][-1]["train_loss"], result["history"][0]["train_loss"])
        self.assertEqual(result["best_epoch"], 1)
        self.assertAlmostEqual(result["best_val_loss"], 0)
        self.assertAlmostEqual(result["best_state"]["value"].item(), 0.3)
        self.assertAlmostEqual(model.value.item(), 0.9)
        with torch.no_grad():
            model.value.zero_()
        self.assertAlmostEqual(result["best_state"]["value"].item(), 0.3)

    def test_fit_rejects_invalid_epoch_counts(self):
        for epochs in (0, -1, 1.5, True, "2"):
            with self.subTest(epochs=epochs), self.assertRaisesRegex(ValueError, "positive integer"):
                fit(None, {}, None, None, "cpu", epochs=epochs)

    def test_loops_reject_invalid_batches(self):
        model = ConstantRGB()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        grayscale = torch.zeros(2, 1, 4, 4)
        cases = [
            ([], nn.L1Loss(), "loader is empty"),
            ([(grayscale, grayscale)], nn.L1Loss(), "prediction shape .* must match RGB target shape"),
            (make_loader([0]), nn.L1Loss(reduction="none"), "scalar batch mean"),
        ]
        for invalid_value in (float("nan"), float("inf")):
            cases.append((make_loader([invalid_value]), nn.L1Loss(), "non-finite reconstruction loss"))

        for loader, loss_fn, message in cases:
            with self.subTest(loop="train", error=message), self.assertRaisesRegex(ValueError, message):
                train_one_epoch(model, loader, loss_fn, optimizer, "cpu")
            with self.subTest(loop="validation", error=message), self.assertRaisesRegex(ValueError, message):
                validate_one_epoch(model, loader, loss_fn, "cpu")
        self.assertEqual(model.value.item(), 0)

    def run_smoke_training(self, device):
        seed = 18
        torch.manual_seed(seed)
        train_images = [Image.new("RGB", (16, 16), color) for color in ("black", "#201010", "#102010")]
        validation_image = Image.new("RGB", (16, 16), "#101020")
        splits = {
            "train": Dataset.from_dict({"image": train_images}),
            "validation": Dataset.from_dict({"image": [validation_image]}),
        }
        loaders = build_colorization_dataloaders(splits, image_size=8, batch_size=2, num_workers=0, seed=seed)
        model = TinyColorizer(freeze=True).to(device)
        optimizer = torch.optim.SGD(model.decoder.parameters(), lr=0.15)
        print(f"\nSynthetic colorization trainer smoke test on {device}")
        result = fit(model, loaders, nn.L1Loss(), optimizer, device, epochs=3, seed=seed)
        self.assertLess(result["history"][-1]["val_loss"], result["history"][0]["val_loss"])
        self.assertEqual(result["best_epoch"], 3)
        self.assertEqual(next(model.parameters()).device.type, device)
        model.load_state_dict(result["best_state"])

    def test_cpu_smoke_training(self):
        self.run_smoke_training("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is unavailable")
    def test_mps_smoke_training(self):
        self.run_smoke_training("mps")


if __name__ == "__main__":
    unittest.main()
