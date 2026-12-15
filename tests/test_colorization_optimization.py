"""Exercise the colorization builders and their integration with fit."""

import unittest

import torch
from torch import nn

from src.training.colorization import fit
from src.training.colorization_optimization import build_loss, build_optimizer, build_scheduler


class TinyColorizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(1, 2, 1)
        self.decoder = nn.Conv2d(2, 3, 1)
        with torch.no_grad():
            self.decoder.weight.zero_()
            self.decoder.bias.zero_()

    def forward(self, grayscale):
        return self.decoder(self.encoder(grayscale)).sigmoid()


class ColorizationOptimizationTests(unittest.TestCase):
    def test_mean_l1_and_mse(self):
        prediction = torch.tensor([0.0, 0.25, 1.0]).reshape(1, 3, 1, 1)
        prediction.requires_grad_()
        target = torch.zeros_like(prediction)
        for loss_fn, expected in ((build_loss(), 1.25 / 3), (build_loss("mse"), 1.0625 / 3)):
            loss = loss_fn(prediction, target)
            self.assertAlmostEqual(loss.item(), expected)
            loss.backward()
        self.assertIsNotNone(prediction.grad)

    def test_rejects_unsupported_loss(self):
        with self.assertRaisesRegex(ValueError, "Unsupported colorization loss"):
            build_loss("unknown")

    def test_losses_reject_invalid_rgb(self):
        rgb = torch.zeros(1, 3, 2, 2)
        for name in ("l1", "mse"):
            loss_fn = build_loss(name)
            for value in (-0.1, 1.1, float("nan"), float("inf")):
                invalid = torch.full_like(rgb, value)
                with self.subTest(loss=name, value=value):
                    with self.assertRaisesRegex(ValueError, "finite values"):
                        loss_fn(invalid, rgb)
                    with self.assertRaisesRegex(ValueError, "finite values"):
                        loss_fn(rgb, invalid)
            with self.assertRaisesRegex(ValueError, "matching shapes"):
                loss_fn(rgb[:, :1], rgb)
            with self.assertRaisesRegex(ValueError, "non-empty batches"):
                loss_fn(rgb[:0], rgb[:0])
            with self.assertRaisesRegex(ValueError, "floating-point"):
                loss_fn(rgb.int(), rgb)

    def test_default_adamw_excludes_frozen_encoder(self):
        model = TinyColorizer()
        model.encoder.requires_grad_(False)
        for kwargs in ({}, {"encoder": model.encoder, "encoder_lr": 0.0001}):
            optimizer = build_optimizer(model, **kwargs)
            self.assertIsInstance(optimizer, torch.optim.AdamW)
            self.assertEqual(len(optimizer.param_groups), 1)
            group = optimizer.param_groups[0]
            self.assertEqual(group["lr"], 0.001)
            self.assertEqual(group["weight_decay"], 0.0001)
            self.assertEqual(set(group["params"]), set(model.decoder.parameters()))

    def test_fine_tuning_uses_all_trainable_parameters_with_optional_encoder_rate(self):
        model = TinyColorizer()
        model.encoder.bias.requires_grad_(False)
        trainable = {parameter for parameter in model.parameters() if parameter.requires_grad}
        default_group = build_optimizer(model).param_groups[0]
        self.assertEqual(set(default_group["params"]), trainable)

        optimizer = build_optimizer(
            model, "adam", lr=0.002, weight_decay=0, encoder=model.encoder, encoder_lr=0.0002,
        )
        self.assertIsInstance(optimizer, torch.optim.Adam)
        encoder_group, decoder_group = optimizer.param_groups
        self.assertEqual(set(encoder_group["params"]), {model.encoder.weight})
        self.assertEqual(set(decoder_group["params"]), set(model.decoder.parameters()))
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [0.0002, 0.002])
        self.assertTrue(all(group["weight_decay"] == 0 for group in optimizer.param_groups))

    def test_rejects_invalid_optimizer_settings(self):
        model = TinyColorizer()
        for kwargs, message in (
            ({"name": "unknown"}, "Unsupported colorization optimizer"),
            ({"lr": 0}, "lr must"),
            ({"lr": -1}, "lr must"),
            ({"lr": float("nan")}, "lr must"),
            ({"lr": True}, "lr must"),
            ({"weight_decay": -1}, "weight_decay must"),
            ({"weight_decay": float("inf")}, "weight_decay must"),
            ({"encoder_lr": -1}, "encoder_lr must"),
            ({"encoder_lr": 0.0001}, "encoder module belonging to the model"),
            ({"encoder_lr": 0.0001, "encoder": TinyColorizer().encoder}, "encoder module belonging to the model"),
        ):
            with self.subTest(settings=kwargs), self.assertRaisesRegex(ValueError, message):
                build_optimizer(model, **kwargs)
        with self.assertRaisesRegex(ValueError, "no trainable parameters"):
            build_optimizer(model.requires_grad_(False))

    def test_plateau_defaults_and_reset_on_improvement(self):
        model = TinyColorizer()
        optimizer = build_optimizer(model, encoder=model.encoder, encoder_lr=0.0001)
        scheduler = build_scheduler(optimizer)
        self.assertEqual(scheduler.mode, "min")
        for val_loss in (1.0, 1.0, 1.0, 0.9, 0.9, 0.9, 0.9):
            scheduler.step(val_loss)
            self.assertEqual(scheduler.get_last_lr(), [0.0001, 0.001])
        scheduler.step(0.9)
        self.assertEqual(scheduler.get_last_lr(), [0.00005, 0.0005])

    def test_rejects_invalid_scheduler_settings(self):
        optimizer = build_optimizer(TinyColorizer())
        for kwargs, message in (
            ({"name": "unknown"}, "Unsupported colorization scheduler"),
            ({"factor": 1}, "factor must"),
            ({"factor": 0}, "factor must"),
            ({"factor": float("nan")}, "factor must"),
            ({"patience": -1}, "patience must"),
            ({"patience": 1.5}, "patience must"),
            ({"patience": True}, "patience must"),
        ):
            with self.subTest(settings=kwargs), self.assertRaisesRegex(ValueError, message):
                build_scheduler(optimizer, **kwargs)

    def run_optimization_smoke(self, device):
        torch.manual_seed(27)
        model = TinyColorizer().to(device)
        optimizer = build_optimizer(model)
        scheduler = build_scheduler(optimizer, factor=0.25, patience=0)
        learning_rates_used = []

        def record_step_rate(optimizer, args, kwargs):
            learning_rates_used.append(optimizer.param_groups[0]["lr"])

        optimizer.register_step_pre_hook(record_step_rate)
        grayscale = torch.zeros(2, 1, 2, 2)

        def forbidden_split():
            self.fail("test data was accessed")
            yield

        loaders = {
            "train": [(grayscale, torch.full((2, 3, 2, 2), 0.8))],
            "validation": [(grayscale, torch.full((2, 3, 2, 2), 0.2))],
            "test": forbidden_split(),
        }
        print(f"\nSynthetic AdamW and plateau scheduler smoke test on {device}")
        result = fit(model, loaders, build_loss(), optimizer, device, 3, scheduler=scheduler)
        history = result["history"]
        self.assertEqual(result["best_epoch"], 1)
        self.assertAlmostEqual(scheduler.best, history[0]["val_loss"])
        self.assertLess(history[-1]["train_loss"], history[0]["train_loss"])
        self.assertGreater(history[-1]["val_loss"], history[0]["val_loss"])
        self.assertEqual([row["learning_rates"] for row in history], [[0.001], [0.00025], [0.0000625]])
        self.assertEqual(learning_rates_used, [0.001, 0.001, 0.00025])

    def test_cpu_optimization_smoke(self):
        self.run_optimization_smoke("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is unavailable")
    def test_mps_optimization_smoke(self):
        self.run_optimization_smoke("mps")

    def test_disabled_scheduler_and_legacy_fit_call(self):
        grayscale = torch.zeros(1, 1, 2, 2)
        batch = (grayscale, torch.zeros(1, 3, 2, 2))
        loaders = {"train": [batch], "validation": [batch]}
        model = TinyColorizer()
        optimizer = build_optimizer(model)
        scheduler = build_scheduler(optimizer, name=None)
        self.assertIsNone(scheduler)
        disabled = fit(model, loaders, build_loss(), optimizer, "cpu", 2, scheduler=scheduler)
        legacy = fit(model, loaders, nn.L1Loss(), optimizer, "cpu", 2)
        for result in (disabled, legacy):
            self.assertEqual([row["learning_rates"] for row in result["history"]], [[0.001], [0.001]])
            self.assertEqual(result["best_epoch"], 2)

    def test_fit_rejects_scheduler_attached_to_another_optimizer(self):
        model = TinyColorizer()
        optimizer = build_optimizer(model)
        scheduler = build_scheduler(build_optimizer(model))
        with self.assertRaisesRegex(ValueError, "same optimizer"):
            fit(model, {}, build_loss(), optimizer, "cpu", 1, scheduler=scheduler)


if __name__ == "__main__":
    unittest.main()
