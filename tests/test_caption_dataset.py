"""Caption datasets over a tiny in-memory split; no downloads."""
import unittest

from datasets import Dataset, DatasetDict
from PIL import Image
import torch
from torch.utils.data import DataLoader

from src.data.dataset import CaptionDataset, CaptionReferenceDataset, caption_collate
from src.data.loaders import build_caption_dataloaders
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

    def test_sample_is_unpadded_ids_and_length(self):
        dataset = CaptionDataset(self.split, self.vocab, self.transform, max_words=5)
        image, ids, length = dataset[0]
        self.assertEqual(tuple(image.shape), (3, 32, 32))
        self.assertEqual(ids.dtype, torch.long)
        self.assertEqual(length, 5)  # <sos> a red bird <eos>
        self.assertEqual(ids[0].item(), self.vocab.sos_id)
        self.assertEqual(ids[-1].item(), self.vocab.eos_id)
        self.assertEqual(self.vocab.decode(ids), "a red bird")

    def test_long_caption_is_cut_but_keeps_eos(self):
        dataset = CaptionDataset(self.split, self.vocab, self.transform, max_words=5)
        _, ids, length = dataset[1]
        self.assertEqual(self.vocab.decode(ids), "a small red bird with")
        self.assertEqual(length, 7)
        self.assertEqual(ids[-1].item(), self.vocab.eos_id)

    def test_collate_pads_to_longest_in_batch(self):
        dataset = CaptionDataset(self.split, self.vocab, self.transform, max_words=5)
        images, tokens, lengths = next(iter(DataLoader(dataset, batch_size=3, collate_fn=caption_collate)))
        self.assertEqual(tuple(images.shape), (3, 3, 32, 32))
        self.assertEqual(tuple(tokens.shape), (3, 7))
        self.assertEqual(lengths.tolist(), [5, 7, 5])
        self.assertTrue((tokens[0, 5:] == self.vocab.pad_id).all())
        self.assertEqual(tokens[2, 4].item(), self.vocab.eos_id)

    def test_reference_dataset_is_one_sample_per_image(self):
        dataset = CaptionReferenceDataset(self.split, self.transform)
        self.assertEqual(len(dataset), 2)
        images, indices = next(iter(DataLoader(dataset, batch_size=2)))
        self.assertEqual(tuple(images.shape), (2, 3, 32, 32))
        self.assertEqual(dataset.references[indices[0].item()], ["a red bird", "a small red bird with a very long tail indeed"])

    def test_encode_max_words(self):
        self.assertEqual(self.vocab.decode(self.vocab.encode("a red bird", max_words=2)), "a red")
        self.assertEqual(len(self.vocab.encode("a red bird")), 5)


class CaptionLoaderTests(unittest.TestCase):
    def setUp(self):
        split = tiny_split()
        self.vocab = Vocabulary.build([c for caps in split["captions"] for c in caps], min_freq=1)
        self.loaders = build_caption_dataloaders(DatasetDict({"train": split, "validation": split}), self.vocab,
                                                 image_size=32, batch_size=3, num_workers=0, max_words=5)

    def test_loader_names(self):
        self.assertEqual(set(self.loaders), {"train", "validation", "validation_references"})

    def test_caption_batches_follow_the_contract(self):
        images, tokens, lengths = next(iter(self.loaders["validation"]))
        self.assertEqual(tuple(images.shape), (3, 3, 32, 32))
        self.assertEqual(tuple(tokens.shape), (3, 7))
        self.assertEqual(lengths.tolist(), [5, 7, 5])

    def test_train_shuffle_is_seeded(self):
        def order():
            loaders = build_caption_dataloaders(DatasetDict({"train": tiny_split()}), self.vocab,
                                                image_size=32, batch_size=3, num_workers=0, max_words=5)
            return next(iter(loaders["train"]))[2].tolist()
        self.assertEqual(order(), order())

    def test_reference_loader_gives_indices(self):
        loader = self.loaders["validation_references"]
        images, indices = next(iter(loader))
        self.assertEqual(tuple(images.shape), (2, 3, 32, 32))
        self.assertEqual(loader.dataset.references[indices[1].item()], ["a blue bird"])


if __name__ == "__main__":
    unittest.main()
