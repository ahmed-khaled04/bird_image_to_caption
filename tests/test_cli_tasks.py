"""Unified `train --task` / `predict --task` commands; no downloads, no dataset."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image
import torch

from src import cli
from src.colorization_predict import colorize_image
from src.models.colorization_model import build_colorization_model
from src.models.pretrained import EfficientNetEncoder
from src.training.colorization_checkpoints import FORMAT_VERSION


def call_cli(args):
    """Run the CLI; return (stdout, stderr, exit code or None)."""
    out, err = io.StringIO(), io.StringIO()
    code = None
    with redirect_stdout(out), redirect_stderr(err), patch.object(out, "reconfigure", create=True):
        try:
            cli.main(args)
        except SystemExit as exit_:
            code = exit_.code
    return out.getvalue(), err.getvalue(), code


class TrainRoutingTests(unittest.TestCase):
    def test_classification_goes_to_transfer_with_its_options(self):
        with patch("src.cli.run_transfer") as run:
            call_cli(["train", "--task", "classification", "--dry-run", "--runs", "scratch"])
        run.assert_called_once()
        config, _, _, _, _, runs = run.call_args.args
        self.assertIn("runs", config)               # configs/transfer.yaml, the transfer command's default
        self.assertEqual(runs, ["scratch"])

    def test_colorization_goes_to_colorization_train_with_its_options(self):
        with patch("src.colorization_experiment.run_colorization_experiment",
                   return_value={"summary_path": "summary.json"}) as run:
            out, _, _ = call_cli(["train", "--task", "colorization", "--epochs", "2", "--device", "cpu"])
        self.assertIn("summary.json", out)
        overrides = run.call_args.kwargs["overrides"]
        self.assertEqual((overrides["epochs"], overrides["device"]), (2, "cpu"))

    def test_caption_goes_to_the_caption_training_command(self):
        fake = types.ModuleType("src.captioning")
        fake.main = MagicMock()
        with patch.dict(sys.modules, {"src.captioning": fake}):
            call_cli(["train", "--task", "caption", "--config", "configs/lstm.yaml", "--epochs", "1"])
        fake.main.assert_called_once_with(["--config", "configs/lstm.yaml", "--epochs", "1"])

    def test_caption_without_the_training_code_explains_what_is_missing(self):
        with patch.dict(sys.modules, {"src.captioning": None}):  # as if the module did not exist
            _, err, code = call_cli(["train", "--task", "caption", "--config", "configs/lstm.yaml"])
        self.assertEqual(code, 2)
        self.assertIn("feat/caption-training", err)

    def test_task_help_shows_the_task_options(self):
        out, _, code = call_cli(["train", "--task", "colorization", "--help"])
        self.assertEqual(code, 0)
        self.assertIn("--phase-one-checkpoint", out)

    def test_train_help_lists_the_tasks(self):
        out, _, code = call_cli(["train", "--help"])
        self.assertIn(code, (None, 0))
        for task in ["classification", "colorization", "caption"]:
            self.assertIn(task, out)

    def test_task_is_required(self):
        _, err, code = call_cli(["train"])
        self.assertEqual(code, 2)
        self.assertIn("--task is required", err)

    def test_other_commands_still_reject_unknown_options(self):
        _, err, code = call_cli(["caption-baselines", "--not-an-option"])
        self.assertEqual(code, 2)
        self.assertIn("--not-an-option", err)


class PredictRoutingTests(unittest.TestCase):
    def test_default_task_is_classification(self):
        with patch("src.predict.run_prediction") as run:
            call_cli(["predict", "--checkpoint", "model.pth", "--image", "bird.jpg"])
        self.assertEqual(run.call_args.args[0].task, "classification")

    def test_caption_task(self):
        with patch("src.caption_predict.run_caption_prediction") as run:
            call_cli(["predict", "--task", "caption", "--checkpoint", "caption.pth", "--image", "bird.jpg",
                      "--beam-size", "1"])
        self.assertEqual(run.call_args.args[0].beam_size, 1)

    def test_colorization_task(self):
        with patch("src.colorization_predict.run_colorization_prediction") as run:
            call_cli(["predict", "--task", "colorization", "--checkpoint", "best.pth", "--image", "bird.jpg"])
        run.assert_called_once()


class CaptionPredictionTests(unittest.TestCase):
    def test_uses_the_recorded_encoder_and_generation_settings(self):
        decoder, vocab = MagicMock(), MagicMock()
        metadata = {"decoder_config": {"decoder": "lstm"},
                    "encoder": {"encoder": "efficientnet_b0", "encoder_checkpoint": "models/encoder.pth"},
                    "run": {"generation": {"beam_size": 3, "max_len": 33}, "data": {"image_size": 224}}}
        encoder_class = MagicMock()
        caption_image = MagicMock(return_value="a small bird with a red crown")
        fakes = {
            "src.models.caption_encoder": types.SimpleNamespace(FrozenCaptionEncoder=encoder_class),
            "src.training.caption_checkpoints": types.SimpleNamespace(
                load_caption_checkpoint=MagicMock(return_value=(decoder, vocab, metadata))),
            "src.training.generation": types.SimpleNamespace(caption_image=caption_image),
        }
        from src.caption_predict import predict_caption
        with patch.dict(sys.modules, fakes):
            result = predict_caption("caption.pth", "bird.jpg", beam_size=1)
        encoder_class.from_checkpoint.assert_called_once_with("models/encoder.pth", expected_encoder="efficientnet_b0",
                                                              device=torch.device("cpu"))
        self.assertEqual(caption_image.call_args.kwargs, {"image_size": 224, "max_len": 33, "beam_size": 1})
        self.assertEqual(result["caption"], "a small bird with a red crown")
        self.assertEqual(result["decoder"], "lstm")


class ColorizationPredictionTests(unittest.TestCase):
    def test_saves_colorized_image_and_comparison(self):
        torch.manual_seed(0)
        model = build_colorization_model(EfficientNetEncoder(weights=None, freeze=True), image_size=32)
        checkpoint = {
            "format_version": FORMAT_VERSION, "kind": "best", "run_id": "test", "epoch": 1, "best_epoch": 1,
            "target_epochs": 1, "best_val_loss": 0.1, "model_state": model.state_dict(),
            "metadata": {"run_config": {"cli_settings": {"image_size": 32}}},
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            torch.save(checkpoint, root / "best.pth")
            Image.new("RGB", (48, 40), (200, 30, 30)).save(root / "bird.jpg")
            result = colorize_image(root / "best.pth", root / "bird.jpg", root / "out" / "bird_colorized.png")
            with Image.open(result["colorized"]) as colorized, Image.open(result["comparison"]) as comparison:
                self.assertEqual(colorized.size, (32, 32))
                self.assertEqual(comparison.size, (96, 32))   # grayscale | colorized | original
            self.assertTrue(result["comparison"].endswith("bird_comparison.png"))
            json.dumps(result)                                # printable by the CLI


if __name__ == "__main__":
    unittest.main()
