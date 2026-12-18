"""Caption example selection and figures, on tiny made-up captions and images."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from datasets import Dataset
import pandas as pd
from PIL import Image

from src.visualization.caption_plots import LENGTH_GROUPS, save_caption_examples, select_examples

# Six images, each with its own colour and part, so specific words decide the score.
REFERENCES = [[f"a {colour} bird with a {part} {extra}", f"this {colour} bird has a {part}"]
              for colour, part, extra in [("red", "crown", "on top"), ("blue", "tail", "and wings"),
                                          ("green", "beak", "that is short"), ("yellow", "belly", "and breast"),
                                          ("black", "wing", "with white bars"), ("white", "head", "and nape")]]
HYPOTHESES = [
    "a red bird with a crown on top",                                  # exact: best
    "a blue bird with a tail and wings",                               # exact: best
    "a green bird",                                                    # partly right
    "a yellow bird with a belly that is very bright and quite round",  # partly right, long
    "a purple fish",                                                   # wrong
    "an orange reptile swimming in the river near some rocks",         # wrong, long
]


class SelectExamplesTests(unittest.TestCase):
    def setUp(self):
        self.examples = select_examples(HYPOTHESES, REFERENCES, per_group=2)

    def group(self, name):
        return self.examples[self.examples["group"] == name]

    def test_good_examples_are_the_highest_scores(self):
        self.assertEqual(sorted(self.group("good")["index"]), [0, 1])

    def test_bad_examples_are_the_lowest_scores_and_never_good_ones(self):
        self.assertEqual(sorted(self.group("bad")["index"]), [4, 5])
        self.assertTrue((self.group("bad")["cider"] < self.group("good")["cider"].min()).all())

    def test_length_groups_get_shorter_to_longer_captions(self):
        for name in LENGTH_GROUPS:
            self.assertEqual(len(self.group(name)), 2)
        self.assertLess(self.group("short")["words"].max(), self.group("long")["words"].min())

    def test_same_captions_give_the_same_selection(self):
        again = select_examples(HYPOTHESES, REFERENCES, per_group=2)
        pd.testing.assert_frame_equal(self.examples, again)

    def test_too_few_images_for_length_groups(self):
        examples = select_examples(HYPOTHESES[:2], REFERENCES[:2], per_group=1)
        self.assertEqual(set(examples["group"]), {"good", "bad"})


class SaveCaptionExamplesTests(unittest.TestCase):
    def test_saves_three_figures_and_a_table(self):
        images = [Image.new("RGB", (40, 30), colour) for colour in ["red", "blue", "green", "yellow", "black", "white"]]
        images[5] = images[5].convert("L")  # some CUB images are grayscale
        split = Dataset.from_dict({"image": images, "captions": REFERENCES})
        with TemporaryDirectory() as directory:
            paths = save_caption_examples(split, HYPOTHESES, Path(directory), name="lstm", per_group=2)
            for key in ["good", "bad", "lengths", "examples"]:
                self.assertTrue(paths[key].is_file(), key)
            self.assertEqual(paths["good"].name, "lstm_good.png")
            table = pd.read_csv(paths["examples"])
            self.assertIn("references", table.columns)
            self.assertEqual(len(table), 2 + 2 + 3 * 2)

    def test_only_the_asked_figures(self):
        split = Dataset.from_dict({"image": [Image.new("RGB", (40, 30))] * 6, "captions": REFERENCES})
        with TemporaryDirectory() as directory:
            paths = save_caption_examples(split, HYPOTHESES, Path(directory), per_group=1, figures=("good", "bad"))
            self.assertEqual(set(paths), {"good", "bad", "examples"})
            self.assertEqual(set(pd.read_csv(paths["examples"])["group"]), {"good", "bad"})

    def test_rejects_captions_for_another_split(self):
        split = Dataset.from_dict({"image": [Image.new("RGB", (8, 8))], "captions": [["a red bird"]]})
        with TemporaryDirectory() as directory, self.assertRaises(ValueError):
            save_caption_examples(split, ["a red bird", "a blue bird"], Path(directory))


if __name__ == "__main__":
    unittest.main()
