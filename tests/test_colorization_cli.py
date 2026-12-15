"""COL-08 CLI coverage with tiny images and an injected test-only model."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from datasets import Dataset
import numpy as np
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch
from torch import nn
from torch.nn.functional import interpolate

from src import cli
from src.colorization_config import DEFAULTS, resolve_settings
from src.colorization_experiment import resolve_device
from src.data.transforms import prepare_colorization_input
from src.models.colorization_encoder import PHASE_ONE_RUN
from src.models.factory import build_classifier
from src.training.colorization_checkpoints import load_colorization_checkpoint


class FixtureModel(nn.Module):
    def __init__(self, encoder, *, image_size):
        super().__init__()
        self.encoder = encoder
        self.image_size = image_size
        self.head = nn.Conv2d(encoder.out_channels[0], 3, kernel_size=1)

    def forward(self, grayscale):
        features = self.encoder(prepare_colorization_input(grayscale))
        return interpolate(self.head(features[0]), size=(self.image_size, self.image_size)).sigmoid()


def call_cli(args):
    output = io.StringIO()
    with redirect_stdout(output), patch.object(output, "reconfigure", create=True):
        cli.main(args)
    return output.getvalue()


class ColorizationArgumentsTests(unittest.TestCase):
    def test_help_and_cli_arguments(self):
        arguments = [
            "--config", "settings.yaml", "--data-dir", "prepared", "--phase-one-checkpoint", "encoder.pth",
            "--device", "cpu", "--epochs", "4", "--batch-size", "3", "--image-size", "32",
            "--num-workers", "0", "--seed", "0", "--checkpoint-dir", "weights", "--log-dir", "logs",
            "--limit", "2", "--resume", "latest.pth",
        ]
        with patch("src.colorization_experiment.run_colorization_experiment",
                   return_value={"summary_path": "summary.json"}) as run:
            self.assertIn("summary.json", call_cli(["colorization-train", *arguments]))
        run.assert_called_once_with(
            config_path=Path("settings.yaml"), resume_from=Path("latest.pth"),
            overrides={
                "data_dir": "prepared", "phase_one_checkpoint": "encoder.pth", "device": "cpu", "epochs": 4,
                "batch_size": 3, "image_size": 32, "num_workers": 0, "seed": 0, "checkpoint_dir": "weights",
                "log_dir": "logs", "limit": 2,
            },
        )
        with redirect_stdout(io.StringIO()) as output, patch.object(output, "reconfigure", create=True):
            with self.assertRaises(SystemExit) as error:
                cli.main(["colorization-train", "--help"])
        self.assertEqual(error.exception.code, 0)
        self.assertIn("--resume", output.getvalue())
        self.assertNotIn("--dry-run", output.getvalue())

    def test_yaml_cli_precedence_and_empty_placeholder(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "settings.yaml"
            path.write_text("epochs: 3\nbatch_size: 4\naugment: false\nscheduler: null\n", encoding="utf-8")
            with patch("src.colorization_config.DEFAULT_CONFIG", path):
                defaults = resolve_settings(overrides={"batch_size": 2, "seed": 0})
                self.assertEqual(defaults["epochs"], 3)
                self.assertEqual(defaults["batch_size"], 2)
                self.assertEqual(defaults["seed"], 0)
                self.assertEqual(defaults["image_size"], DEFAULTS["image_size"])
                self.assertIs(defaults["augment"], False)
                self.assertIsNone(defaults["scheduler"])
                path.write_text("", encoding="utf-8")
                self.assertEqual(resolve_settings()["epochs"], DEFAULTS["epochs"])

    def test_invalid_settings(self):
        cases = {
            "epochs": 0, "batch_size": True, "image_size": 0, "num_workers": -1, "seed": 2**32,
            "device": "gpu", "limit": -1, "freeze": "true", "loss": "cross_entropy", "optimizer": "sgd",
            "lr": float("inf"), "weight_decay": -0.5, "encoder_lr": 0, "scheduler": "step",
            "factor": 1.0, "patience": -1, "log_dir": " ", "typo": True,
        }
        for key, value in cases.items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                resolve_settings(overrides={key: value})

        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.yaml"
            with self.assertRaises(FileNotFoundError):
                resolve_settings(path)
            for contents, error in [("- 1\n", "mapping"), ("epochs: [\n", "invalid YAML")]:
                with self.subTest(contents=contents):
                    path.write_text(contents, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, error):
                        resolve_settings(path)
        with redirect_stderr(io.StringIO()) as output, self.assertRaises(SystemExit) as error:
            call_cli(["colorization-train", "--epochs", "0"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("epochs must be a positive integer", output.getvalue())

    def test_device_selection_and_unavailable_explicit_devices(self):
        for cuda, mps, expected in [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")]:
            with self.subTest(cuda=cuda, mps=mps), patch("torch.cuda.is_available", return_value=cuda), patch(
                "torch.backends.mps.is_available", return_value=mps
            ):
                self.assertEqual(str(resolve_device("auto")), expected)
                self.assertEqual(str(resolve_device("cpu")), "cpu")
                for name, available in [("cuda", cuda), ("mps", mps)]:
                    if available:
                        self.assertEqual(str(resolve_device(name)), name)
                    else:
                        with self.assertRaisesRegex(ValueError, f"{name} is unavailable"):
                            resolve_device(name)

    def test_missing_production_model_fails_before_loading_data(self):
        missing = ModuleNotFoundError(name="src.models.colorization_model")
        with (
            patch("src.colorization_experiment.import_module", side_effect=missing),
            patch("src.colorization_experiment.load_from_disk") as load,
            patch("src.colorization_experiment.ColorizationEncoder") as encoder,
            redirect_stderr(io.StringIO()) as output,
            self.assertRaises(SystemExit) as error,
        ):
            call_cli(["colorization-train"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("Production colorization model unavailable", output.getvalue())
        load.assert_not_called()
        encoder.assert_not_called()

    def test_classification_and_caption_eda_dispatch_still_work(self):
        with patch("src.predict.run_prediction") as predict:
            call_cli(["predict", "--checkpoint", "weights.pth", "--image", "bird.jpg", "--top-k", "2"])
            args = predict.call_args.args[0]
            self.assertEqual((args.checkpoint, args.image, args.top_k), ("weights.pth", "bird.jpg", 2))
        with patch("src.cli.load_cub") as data, patch("src.cli.run_caption_eda") as caption:
            call_cli(["eda", "--part", "captions", "--cache-dir", "cache"])
            data.assert_called_once_with("cache")
            caption.assert_called_once_with(data.return_value, Path("outputs/figures"), Path("outputs/tables"))


class ColorizationPipelineTests(unittest.TestCase):
    def test_smoke_training_and_cli_resume(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            phase_one = root / "phase_one.pth"
            classifier = build_classifier("efficientnet_b0", weights=None)
            torch.save({
                "run": {**classifier.checkpoint_config, "name": PHASE_ONE_RUN},
                "state_dict": classifier.state_dict(),
            }, phase_one)
            data_dir = root / "processed"
            for split in ("train", "validation"):
                images = [Image.new("RGB", (32, 32), color) for color in ("red", "blue", "yellow")]
                Dataset.from_dict({"image": images}).save_to_disk(str(data_dir / split))
            (data_dir / "test").mkdir()
            (data_dir / "test" / "state.json").write_text("invalid JSON", encoding="utf-8")
            checkpoint_dir = root / "weights"
            log_dir = root / "logs"
            config = root / "run.yaml"
            config.write_text("batch_size: 4\naugment: false\nloss: mse\noptimizer: adam\n", encoding="utf-8")
            initial_args = [
                "--config", str(config), "--data-dir", str(data_dir), "--phase-one-checkpoint", str(phase_one),
                "--checkpoint-dir", str(checkpoint_dir), "--log-dir", str(log_dir), "--device", "cpu",
                "--image-size", "16", "--batch-size", "2", "--limit", "2", "--seed", "7",
            ]

            def fixture(encoder, *, image_size):
                self.assertEqual(random.random(), random.Random(7).random())
                self.assertEqual(np.random.random(), np.random.RandomState(7).random_sample())
                self.assertEqual(torch.initial_seed(), 7)
                return FixtureModel(encoder, image_size=image_size)

            def summary_from_cli(args):
                output = call_cli(["colorization-train", *args])
                path = Path(output.split("Experiment summary: ", 1)[1].strip())
                return path, json.loads(path.read_text(encoding="utf-8"))

            with patch("src.colorization_experiment.production_model_factory", return_value=fixture):
                summary_path, summary = summary_from_cli([*initial_args, "--epochs", "1"])

                latest = Path(summary["latest_checkpoint_path"])
                best = Path(summary["best_checkpoint_path"])
                log = Path(summary["tensorboard_dir"])
                saved = load_colorization_checkpoint(latest)
                self.assertEqual(summary["history"], saved["history"])
                self.assertTrue(saved["optimizer_state"]["state"])
                self.assertGreater(summary["history"][0]["train_loss"], 0)
                self.assertEqual(summary["best_epoch"], 1)
                self.assertEqual(summary["best_val_loss"], summary["history"][0]["val_loss"])
                self.assertEqual(summary["settings"]["batch_size"], 2)
                self.assertEqual(summary["device"], "cpu")
                self.assertEqual(summary_path.parent, latest.parent)
                self.assertEqual(latest.parent.parent, checkpoint_dir)
                self.assertEqual(best.parent, latest.parent)
                self.assertEqual(log.parent, log_dir)
                self.assertEqual(load_colorization_checkpoint(best)["kind"], "best")

                metadata = summary["metadata"]
                self.assertEqual(metadata, saved["metadata"])
                self.assertTrue(metadata["architecture"]["class"].endswith(".FixtureModel"))
                self.assertEqual(metadata["trainable_parameters"], ["head.weight", "head.bias"])
                self.assertTrue(metadata["encoder_freeze"])
                self.assertEqual(set(metadata["run_config"]["dataset"]), {"train", "validation"})
                for split in ("train", "validation"):
                    self.assertEqual(metadata["run_config"]["dataset"][split]["samples"], 2)
                self.assertEqual(metadata["phase_one_checkpoint"], {
                    "path": str(phase_one), "run": PHASE_ONE_RUN,
                    "sha256": hashlib.sha256(phase_one.read_bytes()).hexdigest(),
                })
                original_outputs = {path: hashlib.sha256(path.read_bytes()).digest()
                                    for path in [summary_path, latest, best, *log.glob("events.*")]}

                config.write_text("image_size: 64\n", encoding="utf-8")
                _, resumed = summary_from_cli(["--resume", str(latest), "--epochs", "2"])
                self.assertEqual(resumed["resumed_from"], str(latest))
                self.assertEqual(resumed["settings"], {**summary["settings"], "epochs": 2})
                self.assertEqual(resumed["history"][0], summary["history"][0])
                self.assertEqual([row["epoch"] for row in resumed["history"]], [1, 2])
                best_row = min(resumed["history"], key=lambda row: row["val_loss"])
                self.assertEqual(resumed["best_epoch"], best_row["epoch"])
                self.assertEqual(resumed["best_val_loss"], best_row["val_loss"])
                continued = Path(resumed["latest_checkpoint_path"])
                self.assertNotEqual(continued.parent, latest.parent)
                self.assertEqual(continued.parent.parent, checkpoint_dir)
                self.assertEqual(load_colorization_checkpoint(continued)["epoch"], 2)
                resumed_log = Path(resumed["tensorboard_dir"])
                self.assertNotEqual(resumed_log, log)
                self.assertEqual(resumed_log.parent, log_dir)
                events = EventAccumulator(str(resumed_log)).Reload().Scalars("loss/validation")
                self.assertEqual([event.step for event in events], [1, 2])
                for path, digest in original_outputs.items():
                    self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), digest)

                for source, args, message in [
                    (latest, ["--epochs", "1"], "completed epoch"),
                    (latest, ["--epochs", "2", "--limit", "3"], "Incompatible resume settings: limit"),
                    (latest, ["--epochs", "2", "--config", str(config)], "Incompatible resume settings: image_size"),
                    (best, ["--epochs", "2"], "latest colorization checkpoint"),
                ]:
                    with redirect_stderr(io.StringIO()) as output, self.assertRaises(SystemExit) as error:
                        call_cli(["colorization-train", "--resume", str(source), *args])
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn(message, output.getvalue())


if __name__ == "__main__":
    unittest.main()
