"""PyTorch datasets over the Hugging Face splits."""
import torch
from torch.utils.data import Dataset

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


class CaptionDataset(Dataset):
    """Training pairs for captioning: one sample per (image, caption), so an image appears once per caption.

    Returns (image tensor, caption ids). The ids are [<start>, words..., <end>] padded with <pad> to a
    fixed length of max_words + 2, so the default collate can stack them; captions longer than max_words
    are cut (their <end> is kept). Use a vocabulary built from the train split only.
    """

    def __init__(self, split, vocab, transform, max_words: int = DEFAULT_MAX_WORDS):
        self.images = split.select_columns(["image"])
        self.vocab = vocab
        self.transform = transform
        self.length = max_words + 2
        self.max_words = max_words
        # (row, caption) pairs; the captions column is small, so it is read once here
        self.pairs = [(row, caption) for row, captions in enumerate(split["captions"]) for caption in captions]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        row, caption = self.pairs[index]
        ids = self.vocab.encode(caption, self.max_words)
        ids += [self.vocab.pad_id] * (self.length - len(ids))
        return self.transform(self.images[row]["image"]), torch.tensor(ids, dtype=torch.long)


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
