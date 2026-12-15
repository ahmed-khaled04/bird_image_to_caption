"""Image preprocessing for training, validation, and test."""
import torch
from torchvision import transforms as T


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_rgb(image):
    """8 images are stored as grayscale (mode L); the models expect three channels."""
    return image.convert("RGB")


def _train_geometry(image_size: int) -> list:
    return [
        T.RandomRotation(15),
        T.RandomResizedCrop(image_size, scale=(0.5, 1.0), ratio=(3 / 4, 4 / 3)),
        T.RandomHorizontalFlip(),
    ]


def _eval_geometry(image_size: int) -> list:
    resize = round(image_size * 256 / 224)
    return [T.Resize(resize), T.CenterCrop(image_size)]


def colorization_transform(image_size: int = 224, *, augment: bool = False) -> T.Compose:
    """Spatial preprocessing for the RGB image before the grayscale/RGB pair is made.

    Training can opt into rotation, crop, and flip. The deterministic path
    uses resize and center crop. Both preserve the source colors.
    """
    geometry = _train_geometry(image_size) if augment else _eval_geometry(image_size)
    return T.Compose(geometry)


def prepare_colorization_input(grayscale: torch.Tensor) -> torch.Tensor:
    """Convert a floating-point (B, 1, H, W) grayscale batch in [0, 1] for EfficientNet.

    Repeat luminance across three channels and apply the Phase 1 ImageNet
    normalization. The output keeps the input device and dtype.
    """
    if grayscale.ndim != 4 or grayscale.shape[1] != 1:
        raise ValueError(f"Expected grayscale input of shape (B, 1, H, W), got {tuple(grayscale.shape)}")
    if not grayscale.is_floating_point():
        raise TypeError(f"Expected floating-point grayscale input, got {grayscale.dtype}")

    channels = grayscale.expand(-1, 3, -1, -1)
    mean = grayscale.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = grayscale.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (channels - mean) / std


def train_augmentation(image_size: int = 224) -> T.Compose:
    """Random changes a bird photo could plausibly have. PIL image in, PIL image out.

    - rotation: small tilt of the camera (before the crop, so the crop often cuts off the black corners)
    - random resized crop: different framing and distance; scale starts at 0.5, not torchvision's 0.08,
      because a small bird in the photo could be cropped out completely
    - horizontal flip: a bird facing left or right is the same species
    - colour jitter: lighting changes only; hue is almost untouched because plumage colour identifies the species
    - no vertical flip: birds are never photographed upside down
    """
    return T.Compose([
        T.Lambda(to_rgb),
        *_train_geometry(image_size),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
    ])


def to_model_input() -> T.Compose:
    """PIL image to a normalized float tensor of shape (3, H, W)."""
    return T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def train_transform(image_size: int = 224) -> T.Compose:
    """Augmentation followed by tensor conversion: what the train loader applies to every image."""
    return T.Compose([train_augmentation(image_size), to_model_input()])


def eval_transform(image_size: int = 224) -> T.Compose:
    """Validation and test: no randomness, so scores are comparable between runs and models.

    Resize the shorter side to 256 (for 224), then take the central crop. The 256-to-224 ratio is the
    standard ImageNet evaluation setup, which keeps the bird in the frame and matches what the pretrained
    models saw. Same normalization as train.
    """
    return T.Compose([T.Lambda(to_rgb), *_eval_geometry(image_size), to_model_input()])
