"""Cache the frozen encoder's region features, so caption training reads numbers instead of images.

Without a cache, every caption of an image is a separate sample, so each epoch opens, resizes and encodes the same
photo about 10 times, and the next epoch does it all again, although the frozen encoder (with no augmentation)
gives exactly the same (49, 1280) features every time. With the cache:

    once:         every image -> eval_transform -> frozen encoder -> features saved in data/features/
    every epoch:  saved features + caption ids -> decoder      (no image decoding, no encoder)

The cached datasets give the same samples, in the same order, as CaptionDataset and CaptionReferenceDataset, only
with features where the image tensor was. The training loop and the caption helpers already accept that: they are
called with encoder=None, which means "the batch already holds the features".

A cache file is named after the encoder checkpoint's contents, the split's contents, the image size and the
storage type, so a different encoder, a re-cleaned split or a --limit run never reuses stale features.
"""
from functools import partial
import hashlib
import os
from pathlib import Path
import tempfile
import time

import torch
from torch.utils.data import DataLoader, Dataset

from src.data.dataset import DEFAULT_MAX_WORDS, CaptionReferenceDataset, caption_collate
from src.data.transforms import eval_transform
from src.training.checkpoints import PROJECT_ROOT

CACHE_DIR = PROJECT_ROOT / "data" / "features"   # data/ is ignored by git
DTYPES = {"float16": torch.float16, "float32": torch.float32}


def file_digest(path, length: int = 12) -> str:
    """Short SHA-256 of a file's bytes: the same checkpoint copied to Colab or Drive keeps the same digest."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:length]


def cache_path(encoder_config: dict, split, split_name: str, image_size: int, dtype: str = "float16",
               directory=None) -> Path:
    """Where the features of one split are stored, e.g.
    data/features/efficientnet_b0_3f2a9c1d04be_train_224_d8abcbff3b0f_float16.pt
    (encoder name, encoder checkpoint digest, split name, image size, split fingerprint, storage type)."""
    directory = Path(directory) if directory is not None else CACHE_DIR
    encoder_digest = file_digest(encoder_config["encoder_checkpoint"])
    split_digest = str(split._fingerprint)[:12]
    name = f"{encoder_config['encoder']}_{encoder_digest}_{split_name}_{image_size}_{split_digest}_{dtype}.pt"
    return directory / name


@torch.no_grad()
def compute_features(encoder, split, image_size: int = 224, batch_size: int = 64, device="cpu",
                     num_workers: int = 0, dtype: str = "float16") -> torch.Tensor:
    """Run the frozen encoder once over every image of a split -> features (num images, N, D) on the CPU.

    Same preprocessing as validation (eval_transform), in the split's row order, so features[i] belongs to row i.
    float16 halves the memory (about 125 KB per image for EfficientNet-B0) and is cast back to float32 per batch.
    """
    # Its own generator: iterating a DataLoader draws a seed, and from the global generator that would shift the
    # decoder's random initialization, so a run that computes the cache would differ from one that loads it.
    loader = DataLoader(CaptionReferenceDataset(split, eval_transform(image_size)), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                        generator=torch.Generator())
    parts = []
    for images, _rows in loader:
        parts.append(encoder(images.to(device, non_blocking=True)).to("cpu", DTYPES[dtype]))
    return torch.cat(parts)


def load_or_compute_features(encoder, split, split_name: str, image_size: int = 224, batch_size: int = 64,
                             device="cpu", num_workers: int = 0, dtype: str = "float16",
                             directory=None) -> torch.Tensor:
    """The split's features from the cache file if it exists, otherwise computed now and saved for the next run.

    encoder: a FrozenCaptionEncoder from from_checkpoint (its checkpoint_config names the checkpoint file).
    """
    if dtype not in DTYPES:
        raise ValueError(f"unknown feature dtype '{dtype}', choose from {sorted(DTYPES)}")
    path = cache_path(encoder.checkpoint_config, split, split_name, image_size, dtype, directory)
    if path.is_file():
        features = torch.load(path, map_location="cpu", weights_only=True)
        if features.size(0) != len(split):
            raise ValueError(f"{path} holds {features.size(0)} images, the {split_name} split has {len(split)}; "
                             "delete it to recompute")
        print(f"features: loaded {split_name} {tuple(features.shape)} from {path}")
        return features
    started = time.perf_counter()
    features = compute_features(encoder, split, image_size, batch_size, device, num_workers, dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    # write to a temporary file, then rename: an interrupted save never leaves a half-written cache behind
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".features-", suffix=".tmp", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(features, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"features: computed {split_name} {tuple(features.shape)} in {time.perf_counter() - started:.0f}s, "
          f"saved to {path}")
    return features


class CachedCaptionDataset(Dataset):
    """CaptionDataset with cached features: (features (N, D), caption ids, length), one sample per caption, in the
    same order. features is the split's cache, features[row] belonging to row `row` of `split`."""

    def __init__(self, features: torch.Tensor, split, vocab, max_words: int = DEFAULT_MAX_WORDS):
        if features.size(0) != len(split):
            raise ValueError(f"{features.size(0)} feature rows for {len(split)} images")
        self.features = features
        self.vocab = vocab
        self.max_words = max_words
        self.pairs = [(row, caption) for row, captions in enumerate(split["captions"]) for caption in captions]

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        row, caption = self.pairs[index]
        ids = self.vocab.encode(caption, self.max_words)
        return self.features[row].float(), torch.tensor(ids, dtype=torch.long), len(ids)


class CachedReferenceDataset(Dataset):
    """CaptionReferenceDataset with cached features: (features (N, D), row index), one sample per image; all the
    reference captions of row i are self.references[i]."""

    def __init__(self, features: torch.Tensor, split):
        if features.size(0) != len(split):
            raise ValueError(f"{features.size(0)} feature rows for {len(split)} images")
        self.features = features
        self.references = list(split["captions"])

    def __len__(self) -> int:
        return len(self.references)

    def __getitem__(self, index: int):
        return self.features[index].float(), index


def build_cached_caption_dataloaders(features: dict, data, vocab, batch_size: int = 32, seed: int = 42,
                                     max_words: int = DEFAULT_MAX_WORDS) -> dict:
    """The same loaders as build_caption_dataloaders (train; validation and validation_references; ...), over
    cached features. features[name] is the cache of data[name].

    No worker processes: a sample is a slice of a tensor already in memory, and workers would each copy it.
    """
    collate = partial(caption_collate, pad_id=vocab.pad_id)
    common = dict(num_workers=0, pin_memory=torch.cuda.is_available())
    loaders = {}
    for name, split in data.items():
        is_train = name == "train"
        loaders[name] = DataLoader(
            CachedCaptionDataset(features[name], split, vocab, max_words),
            batch_size=batch_size,
            shuffle=is_train,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(seed) if is_train else None,
            **common,
        )
        if not is_train:
            loaders[f"{name}_references"] = DataLoader(
                CachedReferenceDataset(features[name], split), batch_size=batch_size, shuffle=False, **common)
    return loaders
