"""Single-image captioning: a trained caption decoder plus the frozen Milestone 1 encoder it was trained on.

The caption checkpoint records which encoder checkpoint the decoder was trained with, so normally only the
caption checkpoint is needed. The caption-training modules (src.training.caption_checkpoints,
src.training.generation, src.models.caption_encoder) are imported when a caption is requested, so the rest of
the CLI works without them.
"""
import json
from pathlib import Path

import torch

from src.experiment import pick_device


def _caption_code():
    try:
        from src.models.caption_encoder import FrozenCaptionEncoder
        from src.training.caption_checkpoints import load_caption_checkpoint
        from src.training.generation import caption_image
    except ModuleNotFoundError as error:
        raise ImportError(f"Caption inference needs the caption training code ({error.name} is missing). "
                          "It comes with the caption training framework (branch feat/caption-training).") from error
    return FrozenCaptionEncoder, load_caption_checkpoint, caption_image


@torch.inference_mode()
def predict_caption(checkpoint, image_path, device="cpu", encoder_checkpoint=None, beam_size=None, max_len=None):
    """Caption one image. beam_size and max_len default to the checkpoint's generation settings;
    encoder_checkpoint overrides the encoder path the checkpoint recorded (e.g. after moving the file)."""
    FrozenCaptionEncoder, load_caption_checkpoint, caption_image = _caption_code()
    device = pick_device() if device == "auto" else torch.device(device)
    decoder, vocab, metadata = load_caption_checkpoint(checkpoint, device)
    run = metadata.get("run", {})
    encoder_info = metadata.get("encoder", {})
    encoder_path = encoder_checkpoint or encoder_info.get("encoder_checkpoint") or run.get("encoder_checkpoint")
    if not encoder_path:
        raise ValueError(f"{checkpoint} does not record its encoder checkpoint; pass --encoder-checkpoint")
    encoder = FrozenCaptionEncoder.from_checkpoint(encoder_path, expected_encoder=encoder_info.get("encoder"),
                                                   device=device)
    generation = run.get("generation", {})
    beam_size = beam_size or generation.get("beam_size", 3)
    max_len = max_len or generation.get("max_len", 33)
    image_size = run.get("data", {}).get("image_size", 224)
    caption = caption_image(image_path, encoder, decoder, vocab, device, image_size=image_size, max_len=max_len,
                            beam_size=beam_size)
    return {
        "image": str(Path(image_path)), "checkpoint": str(Path(checkpoint)),
        "decoder": metadata.get("decoder_config", {}).get("decoder"), "encoder_checkpoint": str(encoder_path),
        "device": str(device), "beam_size": beam_size, "max_len": max_len, "caption": caption,
    }


def run_caption_prediction(args):
    result = predict_caption(args.checkpoint, args.image, args.device, args.encoder_checkpoint, args.beam_size,
                             args.max_len)
    content = json.dumps(result, indent=2)
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content + "\n")
    print(content)
    return result
