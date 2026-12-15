"""Caption TensorBoard runs, read back from the event files; no training needed."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.training import tracking
from src.training.tracking import CaptionTensorBoardRun


class CaptionTrackingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        logs_patch = patch.object(tracking, "LOGS_DIR", self.root / "logs")
        logs_patch.start()
        self.addCleanup(logs_patch.stop)
        self.run = {"name": "trial", "decoder": "lstm", "training": {"lr": 4e-4, "scheduler": "plateau"}}
        self.rows = [{"epoch": 1, "train_loss": 3.1, "train_cross_entropy": 3.0, "val_loss": 2.9,
                      "val_perplexity": 18.2, "bleu4": 0.11, "lr": 4e-4, "seconds": 12.0},
                     {"epoch": 2, "train_loss": 2.6, "train_cross_entropy": 2.5, "val_loss": 2.7,
                      "val_perplexity": 14.9, "bleu4": 0.14, "lr": 2e-4, "seconds": 11.0}]

    def events(self, directory):
        return EventAccumulator(str(directory), size_guidance={"scalars": 0, "tensors": 0}).Reload()

    def text(self, events, name):
        return events.Tensors(name + "/text_summary")[-1].tensor_proto.string_val[0].decode()

    def test_curves_scores_captions_and_summary(self):
        with CaptionTensorBoardRun(self.run) as run:
            for row in self.rows:
                run.log_epoch(row)
            run.log_captions(2, [("a small bird", "this small bird has a red crown"), ("", "a bird")])
            run.complete(2, "val_loss", 2.7, "models/caption.pth", seconds=23.0)
        self.assertEqual(run.log_dir.parent, self.root / "logs" / "captioning")
        self.assertTrue(run.log_dir.name.startswith("caption_lstm_trial_"))
        events = self.events(run.log_dir)
        self.assertEqual([p.step for p in events.Scalars("loss/validation")], [1, 2])
        self.assertAlmostEqual(events.Scalars("perplexity/validation")[1].value, 14.9, places=4)
        self.assertAlmostEqual(events.Scalars("score/bleu4")[0].value, 0.11, places=6)
        self.assertAlmostEqual(events.Scalars("learning_rate")[1].value, 2e-4, places=8)
        self.assertIn("| a small bird | this small bird has a red crown |", self.text(events, "captions/samples"))
        self.assertIn("(empty)", self.text(events, "captions/samples"))
        self.assertEqual(self.text(events, "run/status"), "completed")
        record = json.loads((run.log_dir / "run.json").read_text())
        self.assertEqual((record["best_epoch"], record["metric"], record["completed_epochs"]), (2, "val_loss", 2))

    def test_failed_run_is_marked(self):
        with self.assertRaises(RuntimeError):
            with CaptionTensorBoardRun(self.run) as run:
                run.log_epoch(self.rows[0])
                raise RuntimeError("out of memory")
        record = json.loads((run.log_dir / "run.json").read_text())
        self.assertEqual((record["status"], record["completed_epochs"]), ("failed", 1))


if __name__ == "__main__":
    unittest.main()
