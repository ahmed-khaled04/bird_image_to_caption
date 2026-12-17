"""Image metrics for colorization (COL-14).

All images are (B, 3, H, W) RGB floats in [0, 1]. MAE and PSNR are computed per image over every pixel and
channel, so each image counts the same in a split's average. Higher PSNR and lower MAE are better.
"""
import torch

MIN_MSE = 1e-10  # an exact reconstruction would give infinite PSNR; this caps it at 100 dB
LUMINANCE = (0.299, 0.587, 0.114)  # the weights of PIL's "L" mode, which makes the model's input


def _check(prediction: torch.Tensor, target: torch.Tensor) -> None:
    if prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[1] != 3:
        raise ValueError(f"Expected two (B, 3, H, W) batches of equal shape, got {tuple(prediction.shape)} "
                         f"and {tuple(target.shape)}")


def mae(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean absolute error of each image -> (B,)."""
    _check(prediction, target)
    return (prediction - target).abs().flatten(1).mean(1)


def psnr(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Peak signal-to-noise ratio in dB of each image, for a data range of 1 -> (B,)."""
    _check(prediction, target)
    mse = (prediction - target).square().flatten(1).mean(1)
    return -10 * torch.log10(mse.clamp_min(MIN_MSE))


def colorfulness(images: torch.Tensor) -> torch.Tensor:
    """Hasler and Suesstrunk colorfulness of each image -> (B,). 0 for gray; larger means more vivid.

    Comparing prediction with target shows washed-out outputs, which MAE and PSNR barely punish.
    """
    _check(images, images)
    red, green, blue = (images * 255).unbind(1)
    rg = (red - green).flatten(1)
    yb = (0.5 * (red + green) - blue).flatten(1)
    spread = (rg.var(1, unbiased=False) + yb.var(1, unbiased=False)).sqrt()
    offset = (rg.mean(1).square() + yb.mean(1).square()).sqrt()
    return spread + 0.3 * offset


def gray_baseline(target: torch.Tensor) -> torch.Tensor:
    """The "no colorization" prediction: the target's luminance repeated on all three channels."""
    _check(target, target)
    weights = target.new_tensor(LUMINANCE).view(1, 3, 1, 1)
    return (target * weights).sum(1, keepdim=True).expand_as(target)


def image_metrics(prediction: torch.Tensor, grayscale: torch.Tensor, target: torch.Tensor) -> list[dict]:
    """One row per image: model scores, the same scores for leaving the image gray, and colorfulness.

    grayscale is the (B, 1, H, W) model input; the baseline is that input shown as RGB.
    """
    baseline = grayscale.expand_as(target)
    columns = {
        "mae": mae(prediction, target),
        "psnr": psnr(prediction, target),
        "gray_mae": mae(baseline, target),
        "gray_psnr": psnr(baseline, target),
        "colorfulness": colorfulness(prediction),
        "target_colorfulness": colorfulness(target),
    }
    columns = {name: values.cpu().tolist() for name, values in columns.items()}
    return [dict(zip(columns, row)) for row in zip(*columns.values())]
