"""Colorization metrics, evaluation run, figures and CLI. Synthetic images and checkpoint; no downloads."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from datasets import ClassLabel, Dataset, Features, Image as ImageFeature
import pandas as pd
from PIL import Image
import torch
from torchvision.transforms.functional import to_tensor

from src import cli
from src.colorization_evaluate import evaluate_colorization, select_examples, summarize
from src.evaluation.colorization import colorfulness, gray_baseline, image_metrics, mae, psnr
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


class MetricTests(unittest.TestCase):
    def test_mae_and_psnr_of_a_known_error_per_image(self):
        target = torch.zeros(2, 3, 4, 4)
        prediction = torch.stack([torch.full((3, 4, 4), 0.1), torch.full((3, 4, 4), 0.5)])
        torch.testing.assert_close(mae(prediction, target), torch.tensor([0.1, 0.5]))
        torch.testing.assert_close(psnr(prediction, target), torch.tensor([20.0, 6.0206]), atol=1e-3, rtol=0)

    def test_an_exact_reconstruction_has_a_finite_psnr(self):
        image = torch.rand(1, 3, 4, 4)
        self.assertEqual(mae(image, image).item(), 0)
        self.assertAlmostEqual(psnr(image, image).item(), 100, places=3)

    def test_shape_mismatch_is_rejected(self):
        for other in (torch.zeros(1, 3, 4, 5), torch.zeros(1, 1, 4, 4), torch.zeros(3, 4, 4)):
            with self.assertRaises(ValueError):
                mae(torch.zeros(1, 3, 4, 4), other)

    def test_colorfulness_is_zero_for_gray_and_positive_for_color(self):
        gray = torch.rand(1, 1, 8, 8).expand(1, 3, 8, 8)
        red = torch.zeros(1, 3, 8, 8)
        red[:, 0] = 1
        self.assertAlmostEqual(colorfulness(gray).item(), 0, places=4)
        self.assertGreater(colorfulness(red).item(), 50)

    def test_gray_baseline_matches_the_models_pil_input(self):
        pixels = (torch.rand(3, 16, 16) * 255).to(torch.uint8)
        image = Image.fromarray(pixels.permute(1, 2, 0).numpy())
        expected = to_tensor(image.convert("L"))
        baseline = gray_baseline(to_tensor(image).unsqueeze(0))[0]
        self.assertEqual(baseline.shape, (3, 16, 16))
        torch.testing.assert_close(baseline[:1], expected, atol=1.5 / 255, rtol=0)

    def test_image_metrics_gives_one_row_per_image_with_the_gray_baseline(self):
        target = torch.rand(3, 3, 8, 8)
        grayscale = target.mean(1, keepdim=True)
        rows = image_metrics(target.clone(), grayscale, target)
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row["mae"], 0)
            self.assertGreater(row["gray_mae"], 0)
            self.assertGreater(row["psnr"], row["gray_psnr"])
            self.assertAlmostEqual(row["colorfulness"], row["target_colorfulness"], places=4)


class SelectionTests(unittest.TestCase):
    def table(self):
        return pd.DataFrame({
            "index": range(6), "psnr": [10.0, 30, 20, 25, 15, 99], "mae": [0.3, 0.02, 0.1, 0.05, 0.2, 0.0],
            "gray_psnr": [12.0, 20, 18, 22, 14, 100], "gray_mae": [0.2, 0.1, 0.12, 0.1, 0.25, 0.0],
            "colorfulness": [1.0, 40, 20, 30, 2, 0], "target_colorfulness": [20.0, 40, 30, 35, 60, 0],
        })

    def test_best_worst_and_washed_out_skip_gray_originals(self):
        selections = select_examples(self.table(), 2)
        self.assertEqual(selections["best"], [1, 3])
        self.assertEqual(selections["worst"], [0, 4])
        self.assertEqual(selections["washed_out"], [4, 3])  # vivid half is 1, 3, 4; ratios 2/60 and 30/35
        self.assertEqual(len(selections["typical"]), 2)
        for indices in selections.values():
            self.assertNotIn(5, indices)

    def test_a_split_of_gray_originals_has_no_examples(self):
        table = self.table().assign(target_colorfulness=0.0)
        self.assertEqual(select_examples(table, 3), {})

    def test_summary_compares_with_leaving_the_image_gray(self):
        summary = summarize(self.table())
        self.assertEqual(summary["images"], 6)
        self.assertEqual(summary["gray_source_images"], 1)
        self.assertAlmostEqual(summary["share_better_than_gray_mae"], 4 / 6)
        self.assertAlmostEqual(summary["share_better_than_gray_psnr"], 4 / 6)
        self.assertAlmostEqual(summary["colorfulness_ratio"], 93 / 185)


class EvaluationRunTests(unittest.TestCase):
    """The whole path on a tiny split and an untrained model saved as a best checkpoint."""

    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        temporary = TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.directory = Path(temporary.name)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3)
            model = build_colorization_model(EfficientNetEncoder(weights=None, freeze=True), image_size=64)
        cls.checkpoint = cls.directory / "best.pth"
        torch.save({"format_version": FORMAT_VERSION, "kind": "best", "run_id": "test", "epoch": 1, "best_epoch": 1,
                    "target_epochs": 1, "best_val_loss": 0.1, "model_state": model.state_dict(),
                    "metadata": {"run_config": {"cli_settings": {"image_size": 64}}}}, cls.checkpoint)

        colors = [(200, 30, 30), (30, 200, 30), (30, 30, 200), (128, 128, 128)]
        split = Dataset.from_dict(
            {"image": [Image.new("RGB", (80, 70), color) for color in colors], "label": [0, 0, 1, 1]},
            features=Features({"image": ImageFeature(), "label": ClassLabel(names=["cardinal", "jay"])}))
        cls.data_dir = cls.directory / "processed"
        split.save_to_disk(str(cls.data_dir / "test"))

    def test_writes_summary_tables_and_figures(self):
        tables, figures = self.directory / "tables", self.directory / "figures"
        with redirect_stdout(io.StringIO()):
            summary = evaluate_colorization(self.checkpoint, self.data_dir, table_dir=tables, fig_dir=figures,
                                            batch_size=3, device="cpu", examples=2)

        self.assertEqual((summary["images"], summary["image_size"], summary["split"]), (4, 64, "test"))
        self.assertEqual(summary["gray_source_images"], 1)
        self.assertEqual(len(summary["checkpoint_sha256"]), 64)
        self.assertEqual(json.loads((tables / "test_summary.json").read_text()), summary)

        per_image = pd.read_csv(tables / "test_per_image.csv")
        self.assertEqual(per_image["index"].tolist(), [0, 1, 2, 3])
        self.assertEqual(per_image["class_name"].tolist(), ["cardinal", "cardinal", "jay", "jay"])
        self.assertAlmostEqual(per_image["psnr"].mean(), summary["mean_psnr"], places=4)
        per_class = pd.read_csv(tables / "test_per_class.csv")
        self.assertEqual(sorted(per_class["images"]), [2, 2])

        for name in ("distributions", "random", "best", "typical", "worst", "washed_out"):
            self.assertGreater((figures / f"test_{name}.png").stat().st_size, 0, name)

    def test_batch_size_does_not_change_the_scores(self):
        results = []
        for batch_size in (1, 4):
            with redirect_stdout(io.StringIO()):
                results.append(evaluate_colorization(
                    self.checkpoint, self.data_dir, table_dir=self.directory / f"b{batch_size}",
                    fig_dir=self.directory / f"b{batch_size}", batch_size=batch_size, device="cpu", examples=1))
        self.assertAlmostEqual(results[0]["mean_mae"], results[1]["mean_mae"], places=5)

    def test_cli_runs_and_a_limited_run_goes_to_the_given_folders(self):
        out, _, code = call_cli(["evaluate", "--task", "colorization", "--checkpoint", str(self.checkpoint),
                                 "--data-dir", str(self.data_dir), "--device", "cpu", "--limit", "2",
                                 "--examples", "1", "--table-dir", str(self.directory / "cli"),
                                 "--fig-dir", str(self.directory / "cli")])
        self.assertIsNone(code)
        self.assertIn('"mean_psnr"', out)
        self.assertEqual(json.loads((self.directory / "cli" / "test_summary.json").read_text())["images"], 2)

    def test_cli_reports_missing_inputs(self):
        _, err, code = call_cli(["evaluate", "--task", "colorization"])
        self.assertEqual(code, 2)
        self.assertIn("requires --checkpoint", err)

        _, err, code = call_cli(["evaluate", "--task", "colorization", "--checkpoint", str(self.checkpoint),
                                 "--data-dir", str(self.directory / "nowhere")])
        self.assertEqual(code, 2)
        self.assertIn("clean command", err)

        _, err, code = call_cli(["evaluate", "--task", "colorization", "--checkpoint",
                                 str(self.directory / "absent.pth"), "--data-dir", str(self.data_dir)])
        self.assertEqual(code, 2)
        self.assertIn("absent.pth", err)

    def test_invalid_counts_are_rejected(self):
        for arguments in ({"batch_size": 0}, {"limit": 0}, {"examples": 0}):
            with self.assertRaises(ValueError):
                evaluate_colorization(self.checkpoint, self.data_dir, **arguments)


class EvaluateCommandTests(unittest.TestCase):
    def test_classification_evaluation_keeps_its_default_folders(self):
        with patch("src.cli.run_evaluation") as run:
            call_cli(["evaluate"])
        table_dir, fig_dir = run.call_args.args[3:5]
        self.assertEqual((table_dir, fig_dir),
                         (Path("outputs/tables/evaluation"), Path("outputs/figures/evaluation")))

    def test_classification_rejects_a_colorization_checkpoint(self):
        with patch("src.cli.run_evaluation") as run:
            _, err, code = call_cli(["evaluate", "--checkpoint", "best.pth"])
        self.assertEqual(code, 2)
        run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
