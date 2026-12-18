"""Benchmark against the Zhang et al. colorizers. Random weights and images; no downloads."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
import torch

from src.colorization_benchmark import add_ours, colorize, lab_to_rgb, rgb_to_lab, sample_indices, score, summarize
from src.evaluation.colorization import image_metrics
from src.models.zhang_colorizers import MODELS, load_zhang_colorizer


class NoColor(torch.nn.Module):
    def forward(self, lightness):
        return torch.zeros_like(lightness).expand(-1, 2, -1, -1)


class LabTests(unittest.TestCase):
    def test_known_colors(self):
        rgb = torch.tensor([[1.0, 1, 1], [0, 0, 0], [1, 0, 0], [0, 0, 1]]).view(4, 3, 1, 1)
        expected = torch.tensor([[100.0, 0, 0], [0, 0, 0], [53.24, 80.09, 67.20], [32.30, 79.19, -107.86]])
        self.assertTrue(torch.allclose(rgb_to_lab(rgb).view(4, 3), expected, atol=0.05))

    def test_round_trip(self):
        rgb = torch.rand(2, 3, 16, 16, generator=torch.Generator().manual_seed(0))
        self.assertTrue(torch.allclose(lab_to_rgb(rgb_to_lab(rgb)), rgb, atol=2e-3))


class ColorizeTests(unittest.TestCase):
    def test_no_color_returns_the_gray_input(self):
        grayscale = torch.rand(2, 1, 32, 32)
        self.assertTrue(torch.allclose(colorize(NoColor(), grayscale), grayscale.expand(-1, 3, -1, -1), atol=3e-3))

    def test_networks_and_strict_loading(self):
        with TemporaryDirectory() as folder:
            for name, network in MODELS.items():
                path = Path(folder) / f"{name}.pth"
                torch.save(network().state_dict(), path)
                model = load_zhang_colorizer(name, path)
                self.assertFalse(model.training)
                with torch.inference_mode():
                    self.assertEqual(model(torch.rand(1, 1, 64, 64) * 100).shape, (1, 2, 64, 64))
                torch.save({"wrong": torch.zeros(1)}, path)
                with self.assertRaises(RuntimeError):
                    load_zhang_colorizer(name, path)
        with self.assertRaises(ValueError):
            load_zhang_colorizer("other")


class ScoreTests(unittest.TestCase):
    def setUp(self):
        target = torch.rand(7, 3, 24, 24, generator=torch.Generator().manual_seed(1))
        self.pairs = [(image.mean(0, keepdim=True), image) for image in target]
        gray = torch.stack([pair[0] for pair in self.pairs])
        self.ours = pd.DataFrame(image_metrics(target, gray, target))
        self.ours.insert(0, "index", range(7))

    def test_every_image_is_scored_under_its_own_index(self):
        table = score({"a": NoColor(), "b": NoColor()}, self.pairs, [1, 2, 4, 6], "cpu", batch_size=3)
        self.assertEqual(table["index"].tolist(), [1, 1, 2, 2, 4, 4, 6, 6])
        self.assertEqual(len(add_ours(table, self.ours)), 12)

    def test_other_images_are_refused(self):
        table = score({"a": NoColor()}, self.pairs, [1, 2], "cpu")
        with self.assertRaises(ValueError):
            add_ours(table, self.ours.assign(gray_psnr=self.ours["gray_psnr"] + 1))

    def test_summary(self):
        table = add_ours(score({"eccv16": NoColor()}, self.pairs, [0, 3, 5], "cpu"), self.ours)
        summary = summarize(table).set_index("model")
        self.assertEqual(summary.loc["Ours", "better_than_gray"], 1)
        self.assertGreater(summary.loc["Zhang et al. 2016", "our_psnr_lead"], 0)
        self.assertAlmostEqual(summary.loc["Zhang et al. 2016", "psnr"], summary.loc["Left gray", "psnr"], places=1)

    def test_sample(self):
        self.assertEqual(sample_indices(100, 10), sample_indices(100, 10))
        self.assertEqual(len(set(sample_indices(100, 10))), 10)
        self.assertEqual(sample_indices(5, 9), [0, 1, 2, 3, 4])
        with self.assertRaises(ValueError):
            sample_indices(5, 0)


if __name__ == "__main__":
    unittest.main()
