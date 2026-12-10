"""Caption datasets over a tiny in-memory split; no downloads."""
import unittest

from datasets import Dataset
from PIL import Image
import torch
from torch.utils.data import DataLoader

from src.data.dataset import CaptionDataset, CaptionReferenceDataset
from src.data.transforms import eval_transform
from src.data.vocabulary import Vocabulary


def tiny_split():
    images = [Image.new("RGB", (40, 30), color) for color in ["red", "blue"]]
    captions = [["a red bird", "a small red bird with a very long tail indeed"], ["a blue bird"]]
    return Dataset.from_dict({"image": images, "captions": captions, "label": [0, 1]})


class CaptionDatasetTests(unittest.TestCase):
    def setUp(self):
        self.split = tiny_split()
        self.vocab = Vocabulary.build([c for caps in self.split["captions"] for c in caps], min_freq=1)
        self.transform = eval_transform(32)

    def test_one_sample_per_caption(self):
        dataset = CaptionDataset(self.split, self.vocab, self.transform, max_words=5)
        self.assertEqual(len(dataset), 3)
        self.assertEqual(dataset.pairs[2], (1, "a blue bird"))

    def test_ids_are_padded_to_fixed_length(self):
        dataset = CaptionDataset(self.split, self.vocab, self.transform, max_words=5)
        image, ids = dataset[0]
        self.assertEqual(tuple(image.shape), (3, 32, 32))
        self.assertEqual(ids.dtype, torch.long)
        self.assertEqual(len(ids), 7)
        self.assertEqual(self.vocab.decode(ids), "a red bird")
        self.assertEqual(ids[4].item(), self.vocab.end_id)
        self.assertTrue((ids[5:] == self.vocab.pad_id).all())

    def test_long_caption_is_cut_but_keeps_end(self):
        dataset = CaptionDataset(self.split, self.vocab, self.transform, max_words=5)
        _, ids = dataset[1]
        self.assertEqual(self.vocab.decode(ids), "a small red bird with")
        self.assertEqual(ids[-1].item(), self.vocab.end_id)

    def test_default_collate_stacks_a_batch(self):
        dataset = CaptionDataset(self.split, self.vocab, self.transform, max_words=5)
        images, ids = next(iter(DataLoader(dataset, batch_size=3)))
        self.assertEqual(tuple(images.shape), (3, 3, 32, 32))
        self.assertEqual(tuple(ids.shape), (3, 7))

    def test_reference_dataset_is_one_sample_per_image(self):
        dataset = CaptionReferenceDataset(self.split, self.transform)
        self.assertEqual(len(dataset), 2)
        images, indices = next(iter(DataLoader(dataset, batch_size=2)))
        self.assertEqual(tuple(images.shape), (2, 3, 32, 32))
        self.assertEqual(dataset.references[indices[0].item()], ["a red bird", "a small red bird with a very long tail indeed"])

    def test_encode_max_words(self):
        self.assertEqual(self.vocab.decode(self.vocab.encode("a red bird", max_words=2)), "a red")
        self.assertEqual(len(self.vocab.encode("a red bird")), 5)


if __name__ == "__main__":
    unittest.main()
