"""Write captions with a trained decoder: for a whole split (evaluation), a few images (progress checks)
or one image file (the CLI's predict command). make_caption_score_fn also scores them, for the training loop.

The decoding itself lives in each decoder's generate(features, max_len, beam_size): greedy when beam_size is 1,
beam search above. These helpers only run the frozen encoder, call generate, and turn ids back into words.
"""
from pathlib import Path

import torch
from PIL import Image

from src.data.dataset import DEFAULT_MAX_WORDS
from src.data.transforms import eval_transform
from src.evaluation.captioning import caption_scores

DEFAULT_MAX_LEN = DEFAULT_MAX_WORDS + 1  # the longest training caption plus its <eos>


def _features(encoder, images, device):
    images = images.to(device, non_blocking=True)
    return images if encoder is None else encoder(images)


@torch.no_grad()
def generate_captions(encoder, decoder, loader, vocab, device, max_len: int = DEFAULT_MAX_LEN,
                      beam_size: int = 1, limit: int = None) -> dict:
    """Caption every image of a references loader (loaders["validation_references"] or ["test_references"]).

    The loader yields (images, row indices) and its dataset holds .references, every human caption per image.
    limit: stop after this many images (for a quick check).
    Returns {"indices": row of each image, "hypotheses": generated caption strings,
             "references": the lists of reference captions, in the same order}: what BLEU and ROUGE-L take.
    """
    decoder.eval()
    indices, hypotheses = [], []
    for images, rows in loader:
        if limit is not None and len(indices) >= limit:
            break
        ids = decoder.generate(_features(encoder, images, device), max_len=max_len, beam_size=beam_size)
        hypotheses += [vocab.decode(row) for row in ids.tolist()]
        indices += [int(row) for row in rows]
    if limit is not None:
        indices, hypotheses = indices[:limit], hypotheses[:limit]
    references = [loader.dataset.references[index] for index in indices]
    return {"indices": indices, "hypotheses": hypotheses, "references": references}


# The keys caption_scores returns: what make_caption_score_fn gives fit_caption, and what `metric` can pick.
CAPTION_METRICS = ("bleu1", "bleu2", "bleu3", "bleu4", "rouge_l", "cider")


def make_caption_score_fn(encoder, loader, vocab, device, max_len: int = DEFAULT_MAX_LEN, beam_size: int = 1,
                          limit: int = None):
    """A score_fn for fit_caption: after each epoch, caption the images of a references loader and score them.

    The returned function takes the decoder and gives caption_scores' dict (BLEU-1..4, ROUGE-L, CIDEr; higher is
    better), computed against every reference caption of each image. Unlike the validation loss, this measures
    the captions the model writes on its own, which is what we actually care about.
    beam_size 1 (greedy) keeps it fast enough for every epoch; the final scores use beam search separately.
    limit: score only the first N images, to save time on a slow GPU.
    """
    def score_fn(decoder) -> dict:
        result = generate_captions(encoder, decoder, loader, vocab, device, max_len=max_len, beam_size=beam_size,
                                   limit=limit)
        return caption_scores(result["hypotheses"], result["references"])
    return score_fn


def sample_captions(encoder, decoder, loader, vocab, device, n: int = 5, max_len: int = DEFAULT_MAX_LEN) -> list:
    """(generated, first reference) pairs for the first n images, greedy: a quick look after each epoch."""
    result = generate_captions(encoder, decoder, loader, vocab, device, max_len=max_len, beam_size=1, limit=n)
    return [(hypothesis, references[0]) for hypothesis, references in zip(result["hypotheses"], result["references"])]


@torch.no_grad()
def caption_image(image, encoder, decoder, vocab, device="cpu", image_size: int = 224,
                  max_len: int = DEFAULT_MAX_LEN, beam_size: int = 3) -> str:
    """One image (a file path or a PIL image) -> its caption.

    The image gets the same preprocessing as validation and test (resize, centre crop, ImageNet normalization),
    so the frozen encoder sees what it saw in Milestone 1.
    """
    if isinstance(image, (str, Path)):
        with Image.open(image) as file:
            image = file.convert("RGB")
    batch = eval_transform(image_size)(image).unsqueeze(0)       # (1, 3, H, W)
    decoder.eval()
    ids = decoder.generate(_features(encoder, batch, device), max_len=max_len, beam_size=beam_size)
    return vocab.decode(ids[0].tolist())
