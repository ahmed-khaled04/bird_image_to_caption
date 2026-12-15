"""Exercise real colorization checkpoints and TensorBoard events with synthetic data."""

import random
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import src.training.colorization as trainer
from src.training.colorization_checkpoints import load_colorization_checkpoint
from src.training.colorization_optimization import build_loss, build_optimizer, build_scheduler


RUN_CONFIG = {
    "architecture": "tiny test colorizer",
    "freeze": True,
    "phase_one_checkpoint": "synthetic encoder weights",
}


class TinyColorizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(1, 1, 1, bias=False)
        self.encoder.requires_grad_(False)
        self.decoder = nn.Conv2d(1, 3, 1)
        with torch.no_grad():
            self.encoder.weight.fill_(1)
            self.decoder.weight.zero_()
            self.decoder.bias.zero_()

    def forward(self, grayscale):
        logits = self.decoder(self.encoder(grayscale))
        if self.training:
            noise = 0.01 * (torch.rand_like(logits) + random.random() + np.random.random())
            logits = logits + noise
        return logits.sigmoid()


def build_run(device="cpu"):
    grayscale = torch.linspace(0, 1, 20).reshape(5, 1, 2, 2)
    rgb = torch.ones(5, 3, 2, 2)
    loaders = {
        "train": DataLoader(
            TensorDataset(grayscale, rgb), batch_size=2, shuffle=True,
            generator=torch.Generator().manual_seed(37),
        ),
        "validation": DataLoader(TensorDataset(grayscale, torch.zeros_like(rgb)), batch_size=3),
    }
    model = TinyColorizer().to(device)
    optimizer = build_optimizer(model, lr=0.01)
    scheduler = build_scheduler(optimizer, patience=1)
    return model, loaders, optimizer, scheduler


def train_synthetic(root, epochs, *, resume_from=None, track=True, device="cpu"):
    random.seed(131 if resume_from is None else 99)
    np.random.seed(131 if resume_from is None else 99)
    model, loaders, optimizer, scheduler = build_run(device)
    return trainer.fit(
        model, loaders, build_loss("mse"), optimizer, device, epochs, seed=131,
        scheduler=scheduler, checkpoint_dir=root / "checkpoints", run_config=RUN_CONFIG,
        tensorboard_dir=root / "tensorboard" if track else None, resume_from=resume_from,
    )


def interrupt_after_two_epochs(root):
    train_one_epoch = trainer.train_one_epoch
    completed = 0

    def stop_before_third(*args):
        nonlocal completed
        if completed == 2:
            raise KeyboardInterrupt("synthetic stop at epoch boundary")
        value = train_one_epoch(*args)
        completed += 1
        return value

    with patch.object(trainer, "train_one_epoch", side_effect=stop_before_third):
        try:
            train_synthetic(root, 5)
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("Synthetic run did not stop at the requested boundary")
    latest, = (root / "checkpoints").glob("*/latest.pth")
    return latest


class ColorizationCheckpointTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_resume_matches_uninterrupted_run_and_preserves_state(self):
        uninterrupted = train_synthetic(self.root / "control", 5)
        stopped_latest = interrupt_after_two_epochs(self.root / "interrupted")
        stopped = load_colorization_checkpoint(stopped_latest)
        self.assertEqual(stopped["epoch"], 2)
        self.assertEqual(stopped["best_epoch"], 1)
        self.assertEqual(stopped["scheduler_state"]["num_bad_epochs"], 1)
        self.assertEqual(stopped["metadata"]["phase_one_checkpoint"], RUN_CONFIG["phase_one_checkpoint"])
        self.assertEqual(stopped["metadata"]["encoder_freeze"], True)
        self.assertEqual(stopped["metadata"]["seed"], 131)
        self.assertIn("train.sampler", stopped["rng"]["loaders"])

        resumed = train_synthetic(self.root / "interrupted", 5, resume_from=stopped_latest)
        latest = load_colorization_checkpoint(resumed["latest_checkpoint_path"])
        best = load_colorization_checkpoint(resumed["best_checkpoint_path"])
        control = load_colorization_checkpoint(uninterrupted["latest_checkpoint_path"])
        self.assertEqual([row["epoch"] for row in resumed["history"]], [1, 2, 3, 4, 5])
        self.assertEqual(resumed["history"][:2], stopped["history"])
        self.assertEqual([row["learning_rates"] for row in resumed["history"]],
                         [[0.01], [0.01], [0.005], [0.005], [0.0025]])
        self.assertEqual(best["epoch"], 1)
        self.assertEqual(latest["epoch"], 5)
        self.assertEqual(latest["target_epochs"], 5)
        self.assertEqual(latest["resumed_from"], str(stopped_latest.resolve()))
        self.assertEqual(latest["best_val_loss"], best["best_val_loss"])
        self.assertGreater(latest["history"][-1]["val_loss"], best["best_val_loss"])
        for resumed_row, control_row in zip(latest["history"], control["history"], strict=True):
            self.assertEqual({key: value for key, value in resumed_row.items() if key != "seconds"},
                             {key: value for key, value in control_row.items() if key != "seconds"})
        torch.testing.assert_close(latest["model_state"], control["model_state"], rtol=0, atol=0)
        torch.testing.assert_close(best["model_state"], stopped["best_state"], rtol=0, atol=0)
        self.assertTrue(latest["optimizer_state"]["state"])
        for parameter, moment in latest["optimizer_state"]["state"].items():
            torch.testing.assert_close(moment, control["optimizer_state"]["state"][parameter], rtol=0, atol=0)
        self.assertEqual(latest["scheduler_state"], control["scheduler_state"])
        self.assertEqual(load_colorization_checkpoint(stopped_latest)["epoch"], 2)
        self.assertNotEqual(Path(resumed["latest_checkpoint_path"]).parent, stopped_latest.parent)

        restored_model = TinyColorizer()
        restored_model.load_state_dict(best["model_state"])
        torch.testing.assert_close(restored_model.state_dict(), resumed["best_state"], rtol=0, atol=0)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS is unavailable")
    def test_resume_on_mps(self):
        result = train_synthetic(self.root, 1, track=False, device="mps")
        latest = load_colorization_checkpoint(result["latest_checkpoint_path"])
        self.assertEqual(latest["rng"]["backend_type"], "mps")
        self.assertIsInstance(latest["rng"]["backend"], torch.Tensor)
        resumed = train_synthetic(
            self.root, 2, resume_from=result["latest_checkpoint_path"], track=False, device="mps",
        )
        self.assertEqual([row["epoch"] for row in resumed["history"]], [1, 2])
        self.assertLess(resumed["history"][1]["train_loss"], resumed["history"][0]["train_loss"])

    def test_tensorboard_events_after_interruption_and_resume(self):
        stopped_latest = interrupt_after_two_epochs(self.root)
        original_dir, = (self.root / "tensorboard").iterdir()
        original_event, = original_dir.glob("events.out.tfevents.*")
        old_content = original_event.read_bytes()
        stopped_latest.with_name("best.pth").unlink()
        resumed = train_synthetic(self.root, 5, resume_from=stopped_latest)
        self.assertEqual(original_event.read_bytes(), old_content)

        original = EventAccumulator(str(original_dir)).Reload()
        self.assertEqual([item.step for item in original.Scalars("loss/train")], [1, 2])
        events = EventAccumulator(resumed["tensorboard_dir"]).Reload()
        for tag, key in (
            ("loss/train", "train_loss"),
            ("loss/validation", "val_loss"),
            ("time/epoch_seconds", "seconds"),
            ("learning_rate/used/group_0", "learning_rates_used"),
            ("learning_rate/next/group_0", "learning_rates"),
        ):
            with self.subTest(tag=tag):
                points = events.Scalars(tag)
                self.assertEqual([point.step for point in points], [1, 2, 3, 4, 5])
                for point, row in zip(points, resumed["history"], strict=True):
                    expected = row[key][0] if isinstance(row[key], list) else row[key]
                    self.assertAlmostEqual(point.value, expected, places=7)
        self.assertEqual([point.value for point in events.Scalars("summary/best_epoch")], [1] * 5)
        for point in events.Scalars("summary/best_val_loss"):
            self.assertAlmostEqual(point.value, resumed["best_val_loss"])
        text_tags = {
            "run/config": "synthetic encoder weights",
            "run/resumed_from": str(stopped_latest.resolve()),
            "run/best_checkpoint": resumed["best_checkpoint_path"],
            "run/latest_checkpoint": resumed["latest_checkpoint_path"],
        }
        for tag, expected in text_tags.items():
            points = events.Tensors(f"{tag}/text_summary")
            self.assertIn(expected, points[-1].tensor_proto.string_val[0].decode())

    def test_independent_experiments_and_scheduler_optional(self):
        for _ in range(2):
            model, loaders, optimizer, _ = build_run()
            result = trainer.fit(
                model, loaders, build_loss(), optimizer, "cpu", 1, checkpoint_dir=self.root,
            )
            self.assertIsNone(load_colorization_checkpoint(result["latest_checkpoint_path"])["scheduler_state"])
            self.assertNotIn("tensorboard_dir", result)
        self.assertEqual(len(list(self.root.glob("*/latest.pth"))), 2)

    def test_missing_malformed_and_version_mismatch(self):
        path = self.root / "bad.pth"
        with self.assertRaises(FileNotFoundError):
            load_colorization_checkpoint(path)
        path.write_bytes(b"broken checkpoint")
        with self.assertRaisesRegex(ValueError, "could not read"):
            load_colorization_checkpoint(path)
        torch.save({"format_version": 99}, path)
        with self.assertRaisesRegex(ValueError, "format or version"):
            load_colorization_checkpoint(path)
        torch.save({"format_version": 1, "epoch": 0}, path)
        with self.assertRaisesRegex(ValueError, "malformed"):
            load_colorization_checkpoint(path)

    def test_rejects_incompatible_resume(self):
        source = train_synthetic(self.root, 1, track=False)
        for setting in ("architecture", "trainable_parameters", "run_config", "optimizer", "scheduler",
                        "loss", "best file", "epoch count"):
            with self.subTest(setting=setting):
                model, loaders, optimizer, scheduler = build_run()
                checkpoint = source["latest_checkpoint_path"]
                config = RUN_CONFIG
                epochs = 2
                loss_fn = build_loss("mse")
                message = setting
                if setting == "architecture":
                    model.decoder = nn.Conv2d(1, 3, 3)
                    optimizer = build_optimizer(model, lr=0.01)
                    scheduler = build_scheduler(optimizer, patience=1)
                elif setting == "trainable_parameters":
                    model.decoder.bias.requires_grad_(False)
                elif setting == "run_config":
                    config = {**RUN_CONFIG, "phase_one_checkpoint": "other encoder weights"}
                    message = "phase_one_checkpoint"
                elif setting == "optimizer":
                    optimizer = torch.optim.AdamW([
                        {"params": [model.decoder.bias]}, {"params": [model.decoder.weight]},
                    ], lr=0.01)
                    scheduler = build_scheduler(optimizer, patience=1)
                elif setting == "scheduler":
                    scheduler = build_scheduler(optimizer, patience=2)
                elif setting == "loss":
                    loss_fn = build_loss("l1")
                elif setting == "best file":
                    checkpoint = source["best_checkpoint_path"]
                    message = "Resume training from a latest"
                elif setting == "epoch count":
                    epochs = 1
                    message = "greater than the checkpoint"
                with self.assertRaisesRegex(ValueError, message):
                    trainer.fit(model, loaders, loss_fn, optimizer, "cpu", epochs, scheduler=scheduler,
                                resume_from=checkpoint, run_config=config)
        self.assertEqual(len(list((self.root / "checkpoints").iterdir())), 1)

    def test_failed_write_leaves_previous_checkpoint_intact(self):
        original_save = torch.save
        attempted = []

        def fail_latest(payload, file):
            if payload["kind"] == "latest" and payload["epoch"] == 2:
                attempted.append(Path(file.name))
                file.write(b"incomplete serialization")
                raise OSError("synthetic write failure")
            original_save(payload, file)

        with patch("torch.save", side_effect=fail_latest):
            with self.assertRaisesRegex(OSError, "synthetic write failure"):
                train_synthetic(self.root, 3)
        latest, = (self.root / "checkpoints").glob("*/latest.pth")
        for name in ("latest.pth", "best.pth"):
            self.assertEqual(load_colorization_checkpoint(latest.with_name(name))["epoch"], 1)
        self.assertTrue(attempted)
        self.assertFalse(attempted[0].exists())
        log, = (self.root / "tensorboard").iterdir()
        events = EventAccumulator(str(log)).Reload()
        self.assertEqual([point.step for point in events.Scalars("loss/train")], [1])


if __name__ == "__main__":
    unittest.main()
