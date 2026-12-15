"""Colorization data tests using small in-memory images."""
import unittest

from datasets import Dataset, DatasetDict
from PIL import Image
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from src.data.dataset import ColorizationDataset
from src.data.loaders import build_colorization_dataloaders
from src.data.transforms import colorization_transform


class ColorizationDatasetTests(unittest.TestCase):
    def test_loads_each_image_as_a_grayscale_and_rgb_tensor(self):
        colors = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)]
        image = Image.new("RGB", (5, 1))
        image.putdata(colors)
        split = Dataset.from_dict({"image": [image, Image.new("RGB", (2, 1), "white")]})
        dataset = ColorizationDataset(split)

        self.assertEqual(len(dataset), 2)
        gray, rgb = dataset[0]
        self.assertEqual(gray.shape, (1, 1, 5))
        self.assertEqual(rgb.shape, (3, 1, 5))
        self.assertEqual(gray.dtype, torch.float32)
        self.assertEqual(rgb.dtype, torch.float32)
        torch.testing.assert_close(gray[0, 0], torch.tensor([0, 76, 150, 29, 255]) / 255)
        torch.testing.assert_close(rgb[:, 0], torch.tensor(colors).T / 255)
        torch.testing.assert_close(dataset[1][1], torch.ones(3, 1, 2))

    def test_handles_source_photos_stored_in_grayscale(self):
        split = Dataset.from_dict({"image": [Image.new("L", (3, 2), 128)]})
        gray, rgb = ColorizationDataset(split)[0]
        torch.testing.assert_close(gray, torch.full((1, 2, 3), 128 / 255))
        torch.testing.assert_close(rgb, gray.expand(3, -1, -1))

    def test_random_geometry_keeps_input_and_target_aligned(self):
        image = Image.new("RGB", (40, 30), "red")
        image.paste("blue", (20, 0, 40, 30))
        image.paste("white", (0, 0, 10, 10))
        split = Dataset.from_dict({"image": [image]})
        dataset = ColorizationDataset(split, colorization_transform(24, augment=True))
        weights = torch.tensor([0.299, 0.587, 0.114]).view(3, 1, 1)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            for _ in range(3):
                gray, rgb = dataset[0]
                self.assertEqual(gray.shape, (1, 24, 24))
                self.assertEqual(rgb.shape, (3, 24, 24))
                # Pillow rounds grayscale luminance to the nearest 8-bit value.
                expected_gray = (rgb * weights).sum(dim=0, keepdim=True)
                torch.testing.assert_close(gray, expected_gray, atol=1 / 255, rtol=0)


def split_with_red_values(values):
    """Give each image a recognizable value so we can check split membership."""
    return Dataset.from_dict({"image": [Image.new("RGB", (28, 20), (value, 0, 0)) for value in values]})


def red_values(loader):
    return [value for _, rgb in loader for value in rgb[:, 0, 0, 0].mul(255).round().int().tolist()]


class ColorizationLoaderTests(unittest.TestCase):
    def setUp(self):
        self.values = {"train": [10, 20, 30, 40, 50], "validation": [60, 70, 80], "test": [90, 100, 110]}
        self.splits = DatasetDict({name: split_with_red_values(values) for name, values in self.values.items()})

    def test_each_loader_reads_its_own_split_and_keeps_partial_batches(self):
        loaders = build_colorization_dataloaders(self.splits, image_size=16, batch_size=2, num_workers=0,
                                                 augment=False)
        self.assertEqual(set(loaders), set(self.values))
        self.assertIsInstance(loaders["train"].sampler, RandomSampler)
        self.assertCountEqual(red_values(loaders["train"]), self.values["train"])
        for name in ("validation", "test"):
            self.assertIsInstance(loaders[name].sampler, SequentialSampler)
            self.assertEqual(red_values(loaders[name]), self.values[name])
            batches = list(loaders[name])
            self.assertEqual(batches[0][0].shape, (2, 1, 16, 16))
            self.assertEqual(batches[0][1].shape, (2, 3, 16, 16))
            self.assertEqual(batches[-1][0].shape, (1, 1, 16, 16))

    def test_train_seed_reproduces_shuffle_order(self):
        def order():
            loaders = build_colorization_dataloaders(self.splits, image_size=16, batch_size=2, num_workers=0,
                                                     seed=7, augment=False)
            return red_values(loaders["train"])

        self.assertEqual(order(), order())

    def test_validation_and_test_are_deterministic_with_train_augmentation_on(self):
        image = Image.new("RGB", (40, 30), "red")
        image.paste("blue", (20, 0, 40, 30))
        split = Dataset.from_dict({"image": [image]})
        loaders = build_colorization_dataloaders(DatasetDict({"validation": split, "test": split}),
                                                 image_size=16, batch_size=2, num_workers=0, augment=True)
        expected = ColorizationDataset(split, colorization_transform(16))[0]
        for loader in loaders.values():
            for _ in range(2):
                gray, rgb = next(iter(loader))
                torch.testing.assert_close(gray[0], expected[0])
                torch.testing.assert_close(rgb[0], expected[1])


if __name__ == "__main__":
    unittest.main()
