"""Caption training for any decoder: one epoch, the validation loss, and the whole run (fit_caption).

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
import time

import torch
from torch.nn import functional as F

OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
SCHEDULERS = ("none", "plateau", "cosine", "warmup")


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


def build_optimizer(decoder, training: dict) -> torch.optim.Optimizer:
    """The config's `training` section -> optimizer over the decoder's trainable weights.

    Keys: optimizer (adam | adamw, default adam), lr, weight_decay (default 0).
    """
    name = training.get("optimizer", "adam")
    if name not in OPTIMIZERS:
        raise ValueError(f"unknown optimizer '{name}', choose from {sorted(OPTIMIZERS)}")
    trainable = [p for p in decoder.parameters() if p.requires_grad]
    return OPTIMIZERS[name](trainable, lr=training["lr"], weight_decay=training.get("weight_decay", 0.0))


def build_scheduler(optimizer, training: dict, steps_per_epoch: int):
    """The config's `training.scheduler` -> (scheduler or None, whether it steps every batch).

    none     constant learning rate.
    plateau  halve the rate (lr_factor) when the validation loss has not improved for lr_patience epochs.
    cosine   smooth decay from lr to almost 0 over all the epochs.
    warmup   for the Transformer: rise linearly from ~0 to lr over warmup_steps batches (default: one epoch),
             then decay as 1/sqrt(step). Large early steps on random attention weights can wreck training.
    """
    kind = training.get("scheduler", "none")
    if kind == "none":
        return None, False
    if kind == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=training.get("lr_factor", 0.5), patience=training.get("lr_patience", 1)), False
    if kind == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training["epochs"]), False
    if kind == "warmup":
        warmup = max(1, int(training.get("warmup_steps", steps_per_epoch)))
        factor = lambda step: min((step + 1) / warmup, math.sqrt(warmup / (step + 1)))
        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor), True
    raise ValueError(f"unknown scheduler '{kind}', choose from {SCHEDULERS}")


def fit_caption(encoder, decoder, loaders, optimizer, device, epochs: int, pad_id: int, *, grad_clip: float = None,
                label_smoothing: float = 0.0, scheduler=None, scheduler_per_step: bool = False, score_fn=None,
                metric: str = "val_loss", early_stopping: int = None, tracker=None) -> dict:
    """Train for `epochs`, check validation after each, and keep the best epoch's weights.

    loaders: "train" and "validation" (caption batches, from build_caption_dataloaders).
    score_fn: optional, called as score_fn(decoder) after each epoch; returns a dict of scores where higher is
        better, e.g. {"bleu4": 0.21} from Mohamed's metrics on generated captions. They join the epoch's row.
    metric: what picks the best epoch. "val_loss" (lower is better, the default), or a key of score_fn's dict
        (higher is better), e.g. "cider". Ties on a score go to the lower validation loss: early on CIDEr can be
        exactly 0 for several epochs, and the model is still improving.
    early_stopping: stop after this many epochs without improvement (None: always run every epoch).
    tracker: optional, gets tracker.log_epoch(row) after every epoch (see CaptionTensorBoardRun).

    Stopping by hand (Ctrl+C, or interrupting the Colab cell) ends training after the epochs already done,
    so a run cut short still returns its best weights. At the end the decoder holds the best epoch's weights.
    Returns history (one row per epoch), best_epoch, best_value, metric, best_state, seconds, stopped_early.
    """
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if metric != "val_loss" and score_fn is None:
        raise ValueError(f"metric '{metric}' needs a score_fn that returns it")
    lower_is_better = metric == "val_loss"
    history, best_value, best_epoch, best_state, best_val_loss = [], None, 0, None, None
    stopped_early = False
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        try:
            epoch_start = time.perf_counter()
            train = train_one_epoch(encoder, decoder, loaders["train"], optimizer, device, pad_id,
                                    grad_clip=grad_clip, label_smoothing=label_smoothing,
                                    scheduler=scheduler if scheduler_per_step else None)
            val = evaluate_loss(encoder, decoder, loaders["validation"], device, pad_id)
            scores = score_fn(decoder) if score_fn is not None else {}
        except KeyboardInterrupt:
            print(f"interrupted during epoch {epoch}; keeping the best of the {epoch - 1} finished epochs")
            stopped_early = True
            break

        row = {"epoch": epoch, "train_loss": train["loss"], "train_cross_entropy": train["cross_entropy"],
               "val_loss": val["loss"], "val_perplexity": val["perplexity"], **scores,
               "lr": optimizer.param_groups[0]["lr"], "seconds": time.perf_counter() - epoch_start}
        history.append(row)
        if scheduler is not None and not scheduler_per_step:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val["loss"])
            else:
                scheduler.step()

        value = row[metric]
        if best_value is None:
            improved = True
        elif lower_is_better:
            improved = value < best_value
        else:
            improved = value > best_value or (value == best_value and val["loss"] < best_val_loss)
        if improved:
            best_value, best_epoch, best_val_loss = value, epoch, val["loss"]
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in decoder.state_dict().items()}
        extra = "".join(f" {key} {value:.4f}" for key, value in scores.items())
        print(f"epoch {epoch}/{epochs} | train loss {train['loss']:.4f} ce {train['cross_entropy']:.4f} | "
              f"val loss {val['loss']:.4f} ppl {val['perplexity']:.2f}{extra} | lr {row['lr']:.2e} | "
              f"{row['seconds']:.0f}s{' *' if improved else ''}")
        if tracker is not None:
            tracker.log_epoch(row)

        if early_stopping is not None and epoch - best_epoch >= early_stopping:
            print(f"no improvement in {metric} for {early_stopping} epochs: stopping after epoch {epoch}")
            stopped_early = True
            break

    if best_state is None:
        raise RuntimeError("training stopped before the first epoch finished; nothing to keep")
    decoder.load_state_dict(best_state)
    print(f"best epoch {best_epoch}: {metric} {best_value:.4f}")
    return {"history": history, "best_epoch": best_epoch, "best_value": best_value, "metric": metric,
            "best_state": best_state, "seconds": time.perf_counter() - started, "stopped_early": stopped_early}
