"""Build models by name, so a config line can swap the encoder or the caption decoder without touching the
training code."""
from functools import partial

from torch import nn

from src.models.classifier import BirdClassifier
from src.models.encoder import ScratchEncoder
from src.models.pretrained import EfficientNetEncoder, ResNetEncoder
from src.models.attention_decoder import AttentionGRUDecoder, AttentionLSTMDecoder
from src.models.rnn_decoder import GRUDecoder, LSTMDecoder
from src.models.transformer_decoder import TransformerCaptionDecoder

ENCODERS = {
    "scratch": ScratchEncoder,
    "resnet18": partial(ResNetEncoder, depth=18),
    "resnet50": partial(ResNetEncoder, depth=50),
    "efficientnet_b0": EfficientNetEncoder,
}

# Caption decoders, picked by the config key `decoder`.
DECODERS = {
    "lstm": LSTMDecoder,
    "gru": GRUDecoder,
    "lstm_attention": AttentionLSTMDecoder,
    "gru_attention": AttentionGRUDecoder,
    "transformer": TransformerCaptionDecoder,
}


def build_encoder(name: str, **kwargs) -> nn.Module:
    """`kwargs` go to the encoder, e.g. freeze=True or weights=None for the pretrained ones."""
    if name not in ENCODERS:
        raise ValueError(f"unknown encoder '{name}', choose from {sorted(ENCODERS)}")
    return ENCODERS[name](**kwargs)


def build_classifier(encoder: str = "scratch", num_classes: int = 200, dropout: float = 0.3,
                     **encoder_kwargs) -> BirdClassifier:
    model = BirdClassifier(encoder=build_encoder(encoder, **encoder_kwargs), num_classes=num_classes, dropout=dropout)
    # Reconstruction metadata only: no changes to parameters or the forward pass.
    model.checkpoint_config = {
        "architecture": "BirdClassifier", "encoder": encoder, "num_classes": num_classes,
        "dropout": dropout, "freeze": bool(getattr(model.encoder, "frozen", False)),
        "encoder_kwargs": {key: value for key, value in encoder_kwargs.items()
                           if key not in {"weights", "freeze"}},
    }
    return model


def build_decoder(name: str, feature_dim: int, vocab_size: int, **kwargs) -> nn.Module:
    """Caption decoder by name. feature_dim is the encoder's last out_channels (1280 for EfficientNet-B0);
    vocab_size is vocab.vocab_size. `kwargs` are the decoder's own settings (config `decoder_args`)."""
    if name not in DECODERS:
        raise ValueError(f"unknown decoder '{name}', choose from {sorted(DECODERS)}")
    decoder = DECODERS[name](feature_dim=feature_dim, vocab_size=vocab_size, **kwargs)
    # Reconstruction metadata, like build_classifier: enough to rebuild the decoder before loading its weights.
    decoder.checkpoint_config = {"decoder": name, "feature_dim": feature_dim, "vocab_size": vocab_size, **kwargs}
    return decoder
