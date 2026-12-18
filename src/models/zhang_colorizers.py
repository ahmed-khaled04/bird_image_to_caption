"""Open-source colorizers of Zhang et al., used only to benchmark ours (src/colorization_benchmark.py).

- eccv16: "Colorful Image Colorization", ECCV 2016. Classifies each pixel's color into 313 bins.
- siggraph17: "Real-Time User-Guided Image Colorization with Learned Deep Priors", SIGGRAPH 2017, without user hints.

Same layers and weight names as the authors' code, https://github.com/richzhang/colorization (BSD 2-Clause,
Copyright (c) 2016, Richard Zhang, Phillip Isola, Alexei A. Efros), so their released ImageNet-trained weights
load strictly. Both take the Lab lightness (B, 1, H, W) in [0, 100] and return the ab color channels (B, 2, H, W).
"""
import torch
from torch import nn

WEIGHTS = {  # the last part of each name is the start of the file's SHA-256, which torch.hub checks
    "eccv16": "https://colorizers.s3.us-east-2.amazonaws.com/colorization_release_v2-9b330a0b.pth",
    "siggraph17": "https://colorizers.s3.us-east-2.amazonaws.com/siggraph17-df00044c.pth",
}


def _block(*channels: int, dilation: int = 1, last_stride: int = 1) -> nn.Sequential:
    """3x3 convolutions, each followed by a ReLU, then one batch normalization."""
    layers = []
    for i in range(len(channels) - 1):
        stride = last_stride if i == len(channels) - 2 else 1
        layers += [nn.Conv2d(channels[i], channels[i + 1], 3, stride, dilation, dilation), nn.ReLU()]
    return nn.Sequential(*layers, nn.BatchNorm2d(channels[-1]))


def _up(inputs: int, outputs: int) -> nn.ConvTranspose2d:
    return nn.ConvTranspose2d(inputs, outputs, 4, 2, 1)


class ECCV16(nn.Module):
    def __init__(self):
        super().__init__()
        self.model1 = _block(1, 64, 64, last_stride=2)
        self.model2 = _block(64, 128, 128, last_stride=2)
        self.model3 = _block(128, 256, 256, 256, last_stride=2)
        self.model4 = _block(256, 512, 512, 512)
        self.model5 = _block(512, 512, 512, 512, dilation=2)
        self.model6 = _block(512, 512, 512, 512, dilation=2)
        self.model7 = _block(512, 512, 512, 512)
        self.model8 = nn.Sequential(_up(512, 256), nn.ReLU(), nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(),
                                    nn.Conv2d(256, 256, 3, 1, 1), nn.ReLU(), nn.Conv2d(256, 313, 1))
        self.model_out = nn.Conv2d(313, 2, 1, bias=False)
        self.upsample = nn.Upsample(scale_factor=4, mode="bilinear")

    def forward(self, lightness: torch.Tensor) -> torch.Tensor:
        x = (lightness - 50) / 100
        for i in range(1, 9):
            x = getattr(self, f"model{i}")(x)
        return self.upsample(self.model_out(x.softmax(1))) * 110


class SIGGRAPH17(nn.Module):
    def __init__(self):
        super().__init__()
        self.model1 = _block(4, 64, 64)
        self.model2 = _block(64, 128, 128)
        self.model3 = _block(128, 256, 256, 256)
        self.model4 = _block(256, 512, 512, 512)
        self.model5 = _block(512, 512, 512, 512, dilation=2)
        self.model6 = _block(512, 512, 512, 512, dilation=2)
        self.model7 = _block(512, 512, 512, 512)
        self.model8up = nn.Sequential(_up(512, 256))
        self.model3short8 = nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1))
        self.model8 = nn.Sequential(nn.ReLU(), *_block(256, 256, 256))
        self.model9up = nn.Sequential(_up(256, 128))
        self.model2short9 = nn.Sequential(nn.Conv2d(128, 128, 3, 1, 1))
        self.model9 = nn.Sequential(nn.ReLU(), *_block(128, 128))
        self.model10up = nn.Sequential(_up(128, 128))
        self.model1short10 = nn.Sequential(nn.Conv2d(64, 128, 3, 1, 1))
        self.model10 = nn.Sequential(nn.ReLU(), nn.Conv2d(128, 128, 3, 1, 1), nn.LeakyReLU(0.2))
        self.model_class = nn.Sequential(nn.Conv2d(256, 529, 1))  # training only; kept so the weights load strictly
        self.model_out = nn.Sequential(nn.Conv2d(128, 2, 1), nn.Tanh())

    def forward(self, lightness: torch.Tensor) -> torch.Tensor:
        no_hints = torch.zeros_like(lightness).expand(-1, 3, -1, -1)
        x1 = self.model1(torch.cat([(lightness - 50) / 100, no_hints], 1))
        x2 = self.model2(x1[:, :, ::2, ::2])
        x3 = self.model3(x2[:, :, ::2, ::2])
        x = self.model4(x3[:, :, ::2, ::2])
        x = self.model7(self.model6(self.model5(x)))
        x = self.model8(self.model8up(x) + self.model3short8(x3))
        x = self.model9(self.model9up(x) + self.model2short9(x2))
        x = self.model10(self.model10up(x) + self.model1short10(x1))
        return self.model_out(x) * 110


MODELS = {"eccv16": ECCV16, "siggraph17": SIGGRAPH17}


def load_zhang_colorizer(name: str, weights=None) -> nn.Module:
    """The pretrained model in eval mode. weights: a local .pth file; None downloads the official one."""
    if name not in MODELS:
        raise ValueError(f"Unknown colorizer {name!r}; choose from {', '.join(MODELS)}")
    if weights is None:
        state = torch.hub.load_state_dict_from_url(WEIGHTS[name], map_location="cpu", check_hash=True,
                                                   weights_only=True)
    else:
        state = torch.load(weights, map_location="cpu", weights_only=True)
    model = MODELS[name]()
    model.load_state_dict(state)
    return model.eval()
