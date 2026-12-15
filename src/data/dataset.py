"""PyTorch datasets over the Hugging Face splits."""
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

from src.data.transforms import to_rgb

# 99th percentile of cleaned train caption length in words (median 14, max 66): truncates 1% of captions.
DEFAULT_MAX_WORDS = 32


class ClassificationDataset(Dataset):
    """(image tensor, species label) pairs. The transform decides whether the image is augmented."""

    def __init__(self, split, transform):
        self.split = split.select_columns(["image", "label"])  # reading a row then skips the text columns
        self.transform = transform

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, index: int):
        row = self.split[index]
        return self.transform(row["image"]), row["label"]


class ColorizationDataset(Dataset):
    """One (grayscale input, RGB target) pair per image in a prepared split.

    The optional transform takes and returns an RGB PIL image. It runs once on the
    source image so the input and target have the same crop, rotation, and flip.
    The two tensors have shapes (1, H, W) and (3, H, W) and values in [0, 1].
    A three-channel encoder can repeat the grayscale channel and apply its own
    normalization at the model boundary.
    """

    def __init__(self, split, transform=None):
        self.images = split.select_columns(["image"])
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        image = to_rgb(self.images[index]["image"])
        if self.transform is not None:
            image = self.transform(image)
        return to_tensor(image.convert("L")), to_tensor(image)


class CaptionDataset(Dataset):
    """Training pairs for captioning: one sample per (image, caption), so an image appears once per caption.

    Returns (image tensor, caption ids, length). The ids are [<sos>, words..., <eos>], not padded; length
    is their count. Captions longer than max_words are cut (their <eos> is kept). Load it with
    collate_fn=caption_collate, which pads each batch. Use a vocabulary built from the train split only.
    """

    def __init__(self, split, vocab, transform, max_words: int = DEFAULT_MAX_WORDS):
        self.images = split.select_columns(["image"])
        self.vocab = vocab
        self.transform = transform
        self.max_words = max_words
        # (row, caption) pairs; the captions column is small, so it is read once here
        self.pairs = [(row, caption) for row, captions in enumerate(split["captions"]) for caption in captions]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        row, caption = self.pairs[index]
        ids = self.vocab.encode(caption, self.max_words)
        return self.transform(self.images[row]["image"]), torch.tensor(ids, dtype=torch.long), len(ids)


def caption_collate(batch, pad_id: int = 0):
    """Stack CaptionDataset samples into (images, tokens, lengths), the batch format the decoders expect.

    tokens is (B, T) with T the longest caption in this batch; shorter ones are padded with pad_id
    (0 is <pad> in every Vocabulary). lengths counts <sos> and <eos>, so tokens[i, :lengths[i]] is caption i.
    Padding to the batch's longest caption instead of max_words + 2 saves work: the median caption is 14 words.
    """
    images, ids, lengths = zip(*batch)
    tokens = pad_sequence(ids, batch_first=True, padding_value=pad_id)
    return torch.stack(images), tokens, torch.tensor(lengths, dtype=torch.long)


class CaptionReferenceDataset(Dataset):
    """Evaluation view for captioning: one sample per image.

    Returns (image tensor, row index). The reference captions of that image are self.references[index]
    (cleaned strings, not truncated), which BLEU and ROUGE-L compare a generated caption against.
    Returning the index keeps the default collate working although images have 7 to 10 references.
    """

    def __init__(self, split, transform):
        self.images = split.select_columns(["image"])
        self.transform = transform
        self.references = list(split["captions"])

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        return self.transform(self.images[index]["image"]), index
