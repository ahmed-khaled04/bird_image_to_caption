"""Caption baselines on a tiny made-up dataset; no downloads, no images."""
from pathlib import Path
import tempfile
import unittest

from datasets import Dataset, DatasetDict

from src.evaluation.caption_baselines import COLUMNS, baseline_table, run_caption_baselines


def tiny_data():
    # species 0 is always described as red, species 1 as blue; "a red bird with black wings" is the most common
    train = Dataset.from_dict({
        "captions": [["a red bird with black wings", "a red bird with black wings"],
                     ["a red bird with black wings", "a small red bird"],
                     ["a blue bird with a long tail", "a big blue bird"]],
        "label": [0, 0, 1],
    })
    validation = Dataset.from_dict({
        "captions": [["a blue bird with a long tail", "a big blue bird", "a blue bird with a long tail too"],
                     ["a red bird with black wings", "a small red bird"]],
        "label": [1, 0],
    })
    return DatasetDict({"train": train, "validation": validation})


class CaptionBaselineTests(unittest.TestCase):
    def setUp(self):
        self.table = baseline_table(tiny_data(), splits=["validation"]).set_index("baseline")

    def test_one_row_per_baseline_with_every_metric(self):
        self.assertEqual(list(self.table.index),
                         ["human", "constant", "random_train_caption", "same_species_train_caption"])
        for metric in ["bleu1", "bleu2", "bleu3", "bleu4", "rouge_l"]:
            self.assertTrue(self.table[metric].between(0, 1).all())

    def test_constant_is_the_most_frequent_train_caption(self):
        self.assertEqual(self.table.loc["constant", "hypothesis"], "a red bird with black wings")
        self.assertEqual(self.table.loc["constant", "mean_words"], 6)

    def test_same_species_beats_constant_when_captions_follow_the_species(self):
        # every same-species caption shares the colour of the image's references; the constant says red for both
        self.assertGreater(self.table.loc["same_species_train_caption", "bleu1"], self.table.loc["constant", "bleu1"])

    def test_human_is_scored_against_the_other_references(self):
        self.assertEqual(self.table.loc["human", "references"], "all but the scored one")
        self.assertEqual(self.table.loc["human", "images"], 2)

    def test_same_seed_gives_the_same_table(self):
        again = baseline_table(tiny_data(), splits=["validation"]).set_index("baseline")
        self.assertTrue(self.table.equals(again))

    def test_run_saves_the_table(self):
        with tempfile.TemporaryDirectory() as directory:
            table = run_caption_baselines(tiny_data(), Path(directory) / "captioning", splits=["validation"])
            saved = Path(directory) / "captioning" / "caption_baselines.csv"
            self.assertTrue(saved.is_file())
            self.assertEqual(list(table.columns), COLUMNS)


if __name__ == "__main__":
    unittest.main()
