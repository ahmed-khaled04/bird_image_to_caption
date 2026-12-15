"""DataLoaders for the classification, captioning, and colorization tasks."""
from functools import partial

import torch
from torch.utils.data import DataLoader

from src.data.dataset import (DEFAULT_MAX_WORDS, CaptionDataset, CaptionReferenceDataset, ClassificationDataset,
                              ColorizationDataset, caption_collate)
from src.data.transforms import colorization_transform, eval_transform, train_transform


def build_dataloaders(data, image_size: int = 224, batch_size: int = 32, num_workers: int = 4,
                      seed: int = 42) -> dict:
    """One DataLoader per split in `data` (a DatasetDict with "train", and "validation" and/or "test").

    Train gets the augmentation and is shuffled. The other splits get the deterministic transform and keep
    their order. No split drops its last incomplete batch, so every image is used in every epoch.
    The seed always fixes the shuffling. It also fixes the random augmentation when num_workers > 0, because
    each worker is seeded from the loader's generator; with num_workers=0 the augmentation uses torch's global
    random state, so call torch.manual_seed(seed) too if you need identical images.
    """
    loaders = {}
    for name, split in data.items():
        is_train = name == "train"
        transform = train_transform(image_size) if is_train else eval_transform(image_size)
        loaders[name] = DataLoader(
            ClassificationDataset(split, transform),
            batch_size=batch_size,
            shuffle=is_train,
            drop_last=False,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,  # keep workers alive between epochs
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(seed) if is_train else None,
        )
    return loaders


def build_colorization_dataloaders(data, image_size: int = 224, batch_size: int = 32, num_workers: int = 4,
                                  seed: int = 42, augment: bool = True) -> dict:
    """Wrap the prepared splits as (grayscale, RGB) batches without changing membership.

    Only train is shuffled or augmented. Validation and test retain their order
    and all splits keep the last batch. The seed controls train shuffling and
    worker RNGs. With zero workers, seed torch's global RNG for repeatable augmentation.
    """
    training_transform = colorization_transform(image_size, augment=augment)
    evaluation_transform = colorization_transform(image_size)
    loaders = {}
    for name, split in data.items():
        is_train = name == "train"
        transform = training_transform if is_train else evaluation_transform
        loaders[name] = DataLoader(
            ColorizationDataset(split, transform),
            batch_size=batch_size,
            shuffle=is_train,
            drop_last=False,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(seed) if is_train else None,
        )
    return loaders


def build_caption_dataloaders(data, vocab, image_size: int = 224, batch_size: int = 32, num_workers: int = 4,
                              seed: int = 42, max_words: int = DEFAULT_MAX_WORDS, augment: bool = False) -> dict:
    """Captioning DataLoaders for every split in `data` (a DatasetDict with a cleaned "captions" column).

    For each split name, e.g. "validation":
    - loaders["validation"]: CaptionDataset batches of (images, tokens, lengths), one sample per caption.
      Training uses the train one; the validation one gives the teacher-forced validation loss.
    - loaders["validation_references"] (not for train): one sample per image as (images, row indices), with
      .dataset.references[index] holding all reference captions. Generation, BLEU and ROUGE-L use this.

    `vocab` must be built from the train split only. Train is shuffled with a fixed seed; the other loaders keep
    their order. By default every split gets the deterministic eval_transform: the M1 augmentation flips images
    and jitters colours, which can contradict a caption that names a side or a colour. augment=True applies it
    to train anyway.
    """
    collate = partial(caption_collate, pad_id=vocab.pad_id)
    common = dict(num_workers=num_workers, persistent_workers=num_workers > 0, pin_memory=torch.cuda.is_available())
    loaders = {}
    for name, split in data.items():
        is_train = name == "train"
        transform = train_transform(image_size) if is_train and augment else eval_transform(image_size)
        loaders[name] = DataLoader(
            CaptionDataset(split, vocab, transform, max_words),
            batch_size=batch_size,
            shuffle=is_train,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(seed) if is_train else None,
            **common,
        )
        if not is_train:
            loaders[f"{name}_references"] = DataLoader(
                CaptionReferenceDataset(split, transform), batch_size=batch_size, shuffle=False, **common)
    return loaders
