"""Single-image colorization with a trained colorization checkpoint (best.pth or latest.pth).

The image gets the deterministic preprocessing of validation (resize, centre crop), is turned to grayscale
exactly like the training pairs (PIL "L" mode), and the model predicts its colours. The checkpoint holds the
whole model, encoder included, so the Phase 1 classifier checkpoint is not needed here.
"""
import json
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torchvision.transforms.functional import to_pil_image, to_tensor

from src.data.transforms import colorization_transform, to_rgb
from src.experiment import pick_device
from src.models.colorization_model import build_colorization_model
from src.models.pretrained import EfficientNetEncoder
from src.training.colorization_checkpoints import load_colorization_checkpoint


def load_colorization_model(checkpoint, device):
    """Rebuild the model a colorization checkpoint was trained with -> (model in eval mode, image size)."""
    saved = load_colorization_checkpoint(checkpoint)
    settings = saved["metadata"].get("run_config", {}).get("cli_settings", {})
    image_size = settings.get("image_size", 224)
    # Same EfficientNet-B0 stages as the training encoder; weights=None because the checkpoint brings them.
    model = build_colorization_model(EfficientNetEncoder(weights=None, freeze=True), image_size=image_size)
    model.load_state_dict(saved["model_state"], strict=True)
    return model.to(device).eval(), image_size


@torch.inference_mode()
def colorize_image(checkpoint, image_path, output=None, device="cpu"):
    """Colorize one image; save the colorized image and a grayscale | colorized | original comparison.

    output: where to save the colorized PNG (default outputs/predictions/<image name>_colorized.png); the
    comparison goes next to it as <name>_comparison.png.
    """
    device = pick_device() if device == "auto" else torch.device(device)
    model, image_size = load_colorization_model(checkpoint, device)
    with Image.open(image_path) as original:
        image = colorization_transform(image_size)(to_rgb(ImageOps.exif_transpose(original)))
    grayscale = image.convert("L")
    colorized = to_pil_image(model(to_tensor(grayscale).unsqueeze(0).to(device))[0].clamp(0, 1).cpu())

    output = Path(output) if output else Path("outputs/predictions") / f"{Path(image_path).stem}_colorized.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    colorized.save(output)
    comparison = Image.new("RGB", (image_size * 3, image_size))
    for position, panel in enumerate([grayscale.convert("RGB"), colorized, image]):
        comparison.paste(panel, (position * image_size, 0))
    comparison_path = output.with_name(f"{output.stem.removesuffix('_colorized')}_comparison.png")
    comparison.save(comparison_path)
    return {"image": str(Path(image_path)), "checkpoint": str(Path(checkpoint)), "device": str(device),
            "image_size": image_size, "colorized": str(output), "comparison": str(comparison_path)}


def run_colorization_prediction(args):
    result = colorize_image(args.checkpoint, args.image, args.output, args.device)
    print(json.dumps(result, indent=2))
    return result
