"""Scoring a saved caption checkpoint on whole splits, on the tiny dataset of test_captioning_run."""
import json
from pathlib import Path

import pandas as pd
from datasets import load_from_disk

from src.caption_evaluate import diversity, evaluate_checkpoint, main, save_results
from src.captioning import run_caption_training
from src.evaluation.captioning import caption_scores
from tests.test_captioning_run import RunCaptionTrainingTests


class CaptionEvaluateTests(RunCaptionTrainingTests):
    """Inherits the tiny dataset, encoder and config setup; the inherited training tests run here too."""

    def setUp(self):
        super().setUp()
        self.checkpoint = run_caption_training(self.config, device="cpu", epochs=1, samples=0)["checkpoint_path"]
        self.data = load_from_disk(str(self.root / "data"))

    def test_scores_every_image_of_each_split(self):
        rows, captions = evaluate_checkpoint(self.checkpoint, self.data, ["validation", "test"], beam_size=2,
                                             device="cpu", feature_dir=self.root / "features")
        self.assertEqual([(row["split"], row["images"]) for row in rows], [("validation", 3), ("test", 2)])
        for row in rows:
            items = captions[row["split"]]
            scores = caption_scores([item["caption"] for item in items], [item["references"] for item in items])
            for key, value in scores.items():
                self.assertAlmostEqual(row[key], value, places=6)
            self.assertEqual((row["decoder"], row["beam_size"], row["selected_by"]), ("gru", 2, "val_loss"))
            self.assertEqual(row["encoder_checkpoint"], "encoder.pth")

    def test_results_table_replaces_a_rerun_and_keeps_others(self):
        table_dir, captions_dir = self.root / "tables", self.root / "captions"
        for beam in [1, 2, 2]:     # the second beam-2 run replaces the first
            rows, captions = evaluate_checkpoint(self.checkpoint, self.data, ["validation"], beam_size=beam,
                                                 device="cpu", feature_dir=self.root / "features")
            path = save_results(rows, captions, self.checkpoint, table_dir, captions_dir, beam)
        table = pd.read_csv(path)
        self.assertEqual(sorted(table["beam_size"].tolist()), [1, 2])
        saved = json.loads((captions_dir / f"{Path(self.checkpoint).stem}_validation_beam2.json").read_text())
        self.assertEqual([item["index"] for item in saved], [0, 1, 2])

    def test_command_line(self):
        main(["--checkpoint", self.checkpoint, "--data-dir", str(self.root / "data"), "--splits", "validation",
              "--beam-size", "1", "--device", "cpu", "--feature-dir", str(self.root / "features"),
              "--table-dir", str(self.root / "tables"), "--captions-dir", str(self.root / "captions")])
        self.assertEqual(len(pd.read_csv(self.root / "tables" / "caption_results.csv")), 1)

    def test_diversity(self):
        result = diversity(["a red bird", "a red bird", "a small blue bird", "a bird"])
        self.assertEqual(result, {"distinct_captions": 0.5, "words_used": 5})
