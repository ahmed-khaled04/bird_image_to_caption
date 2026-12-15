"""One epoch of caption training and the validation loss, for any decoder.

The loop only uses what every caption decoder has (src.models.factory.DECODERS):
    decoder(features, tokens) -> logits (B, T, V)     teacher forcing
    decoder.extra_loss(tokens) -> scalar              0, or the attention decoders' attention loss
so the LSTM, GRU, attention and Transformer decoders all train through the same code.

Teacher forcing: the decoder reads the true caption shifted right and predicts it shifted left.

    tokens   <sos> this bird has red wings <eos> <pad>
    inputs   <sos> this bird has red wings <eos>          tokens[:, :-1]
    targets  this  bird has  red wings <eos> <pad>        tokens[:, 1:]

Position t of the logits is scored against targets[:, t]; <pad> targets are ignored.
"""
import math

import torch
from torch.nn import functional as F


def caption_loss(decoder, features, tokens, pad_id: int, label_smoothing: float = 0.0):
    """Teacher-forced loss of one batch: features (B, N, D) and padded tokens (B, T) with <sos> and <eos>.

    Returns (loss, cross_entropy, words):
    - loss: what to backpropagate, the cross-entropy plus the decoder's extra_loss.
    - cross_entropy: mean over the real (non-<pad>) target words only.
    - words: how many real target words the batch has, to average epochs correctly.
    """
    inputs, targets = tokens[:, :-1], tokens[:, 1:]
    logits = decoder(features, inputs)                                    # (B, T-1, V)
    cross_entropy = F.cross_entropy(logits.reshape(-1, logits.size(-1)),  # (B*(T-1), V)
                                    targets.reshape(-1),                  # (B*(T-1),)
                                    ignore_index=pad_id, label_smoothing=label_smoothing)
    words = int((targets != pad_id).sum())
    return cross_entropy + decoder.extra_loss(inputs), cross_entropy, words


def _features(encoder, images, device):
    """Region features of a batch. encoder=None means the loader already gives cached features (B, N, D)."""
    images = images.to(device, non_blocking=True)
    return images if encoder is None else encoder(images)


def train_one_epoch(encoder, decoder, loader, optimizer, device, pad_id: int, *, grad_clip: float = None,
                    label_smoothing: float = 0.0, scheduler=None) -> dict:
    """One pass over the training captions; only the decoder learns (the encoder is frozen).

    loader yields (images, tokens, lengths), the caption_collate batch format.
    grad_clip: largest allowed gradient norm (None: no clipping). Keeps one bad batch from blowing up the RNN.
    scheduler: stepped after every batch, for per-step schedules such as Transformer warmup. Per-epoch
    schedules are stepped by the caller instead.
    Returns the epoch's mean loss and mean cross-entropy, each averaged over target words.
    """
    decoder.train()
    totals = {"loss": 0.0, "cross_entropy": 0.0, "words": 0}
    for images, tokens, _lengths in loader:
        features = _features(encoder, images, device)
        tokens = tokens.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        loss, cross_entropy, words = caption_loss(decoder, features, tokens, pad_id, label_smoothing)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss became {loss.item()}; lower the learning rate or check the batch")
        loss.backward()
        if grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        totals["loss"] += loss.item() * words
        totals["cross_entropy"] += cross_entropy.item() * words
        totals["words"] += words
    if totals["words"] == 0:
        raise ValueError("training loader is empty")
    return {"loss": totals["loss"] / totals["words"], "cross_entropy": totals["cross_entropy"] / totals["words"]}


@torch.no_grad()
def evaluate_loss(encoder, decoder, loader, device, pad_id: int) -> dict:
    """Teacher-forced validation cross-entropy and perplexity, averaged over target words.

    No label smoothing and no extra_loss, so the number means the same thing for every decoder and run.
    Perplexity = exp(cross-entropy): roughly how many words the model is choosing between at each step.
    """
    decoder.eval()
    total, words_seen = 0.0, 0
    for images, tokens, _lengths in loader:
        features = _features(encoder, images, device)
        tokens = tokens.to(device, non_blocking=True)
        _, cross_entropy, words = caption_loss(decoder, features, tokens, pad_id)
        total += cross_entropy.item() * words
        words_seen += words
    if words_seen == 0:
        raise ValueError("validation loader is empty")
    mean = total / words_seen
    return {"loss": mean, "perplexity": math.exp(mean)}
