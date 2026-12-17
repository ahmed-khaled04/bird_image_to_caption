"""Save and load trained caption decoders.

A caption checkpoint holds everything needed to caption a new image later, without the dataset:
- the decoder's weights and the settings to rebuild it (decoder.checkpoint_config from build_decoder);
- the vocabulary, because the decoder's output ids only mean something with the exact same word list;
- which Milestone 1 encoder checkpoint produced the features it was trained on;
- the run's config, its best epoch, the metric that chose it, and the whole epoch history.

The encoder weights are not copied: they are the frozen Milestone 1 file, named in the checkpoint.
Files go under models/ like the classifier checkpoints, with a unique name, and are never overwritten.
"""
import copy
from datetime import datetime, timezone
import json
import math
import re
from uuid import uuid4

import torch

from src.data.vocabulary import SPECIALS, Vocabulary
from src.training.checkpoints import _json_default, checkpoint_directory, write_checkpoint

FORMAT = "caption-decoder-v1"


def _slug(value) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")[:64] or "run"


def _plain(value):
    """JSON round trip: torch.load(weights_only=True) then needs no custom classes to read the metadata."""
    return json.loads(json.dumps(value, default=_json_default))


def save_caption_checkpoint(decoder, vocab, run: dict, *, epoch: int, metric_name: str, metric_value: float,
                            history: list = None, encoder_config: dict = None, state_dict=None,
                            directory=None):
    """Write one caption checkpoint and return its path.

    run: the run's config (at least `name`; the decoder name comes from the decoder itself).
    metric_name / metric_value: what chose this epoch, e.g. "val_loss" 2.31.
    encoder_config: FrozenCaptionEncoder.checkpoint_config (the encoder name and its checkpoint path).
    state_dict: the weights to save (the best epoch's); the decoder's current weights by default.
    directory: a folder inside models/ (default models/).
    """
    if not math.isfinite(metric_value):
        raise ValueError(f"cannot save a checkpoint with {metric_name}={metric_value}")
    if not hasattr(decoder, "checkpoint_config"):
        raise ValueError("build the decoder with src.models.factory.build_decoder, which records how to rebuild it")
    directory = checkpoint_directory(directory)
    created = datetime.now(timezone.utc)
    run_id = uuid4().hex
    decoder_config = decoder.checkpoint_config
    filename = (f"caption_{_slug(decoder_config['decoder'])}_{_slug(run.get('name', 'run'))}_"
                f"{created:%Y%m%dT%H%M%S%fZ}_{run_id}_best.pth")
    state = copy.copy(decoder.state_dict() if state_dict is None else state_dict)
    state = {name: tensor.detach().cpu() for name, tensor in state.items()}
    checkpoint = {
        "format": FORMAT,
        "state_dict": state,
        **_plain({
            "decoder_config": decoder_config,
            "vocab": vocab.itos,
            "encoder": encoder_config or {},
            "run": run,
            "history": history or [],
        }),
        "epoch": int(epoch),
        "metric_name": metric_name,
        "metric_value": float(metric_value),
        "run_id": run_id,
        "created_at": created.isoformat(),
    }
    return write_checkpoint(checkpoint, directory / filename)


def load_caption_checkpoint(path, device="cpu"):
    """Rebuild a saved decoder -> (decoder in eval mode on `device`, its Vocabulary, the checkpoint's metadata).

    The metadata has everything but the weights: decoder_config, encoder (which encoder file to pair it with),
    run, history, epoch, metric_name, metric_value.
    """
    from src.models.factory import build_decoder  # the factory imports the models; keep this module light

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != FORMAT:
        raise ValueError(f"{path} is not a caption decoder checkpoint (a Milestone 1 classifier, perhaps?)")
    config = dict(checkpoint["decoder_config"])
    decoder = build_decoder(config.pop("decoder"), **config)
    decoder.load_state_dict(checkpoint["state_dict"], strict=True)
    vocab = Vocabulary(checkpoint["vocab"][len(SPECIALS):])
    if vocab.itos != checkpoint["vocab"]:
        raise ValueError(f"{path}: the saved vocabulary does not start with the special tokens")
    metadata = {key: value for key, value in checkpoint.items() if key != "state_dict"}
    return decoder.to(device).eval(), vocab, metadata
