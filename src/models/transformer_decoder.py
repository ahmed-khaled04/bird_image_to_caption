"""Transformer caption decoder: writes the caption by attending to all earlier words and all image regions.

An RNN decoder squeezes everything it has read into one memory vector and reads the words one by one. This
decoder keeps every position and, in each layer, lets every word look at:
    - every earlier word of the caption (masked self-attention: never at later words), and
    - every one of the N image regions (cross-attention), so each word can pick the regions it needs.

    features (B, N, D) --Linear + LayerNorm + region position--> memory (B, N, d_model)
    tokens (B, T) --Embedding * sqrt(d_model) + sine/cosine position--> (B, T, d_model)
        --num_layers x [masked self-attention, cross-attention to memory, feed-forward]--> (B, T, d_model)
        --LayerNorm, Linear--> logits (B, T, V)

Training sees the whole caption at once and computes every position in parallel; the causal mask keeps
position t from seeing words after t, so it still learns to predict the next word honestly.
"""
import math

import torch
from torch import nn


class SinusoidalPositions(nn.Module):
    """The fixed sine/cosine position signal of "Attention Is All You Need": position p, dimension pair i gets
    sin(p / 10000^(2i/d)) and cos(p / 10000^(2i/d)). Attention alone ignores word order; adding this makes
    "this bird has" and "bird this has" look different. Fixed, so it needs no training."""

    def __init__(self, d_model: int, max_len: int = 64):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(1)                                    # (max_len, 1)
        frequency = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))  # (d_model / 2,)
        table = torch.zeros(max_len, d_model)
        table[:, 0::2] = torch.sin(position * frequency)
        table[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer("table", table, persistent=False)  # moves with .to(device), not saved: it is fixed

    def forward(self, length: int) -> torch.Tensor:
        if length > self.table.size(0):
            raise ValueError(f"caption of {length} tokens is longer than max_len={self.table.size(0)}")
        return self.table[:length]                                                       # (length, d_model)


class TransformerCaptionDecoder(nn.Module):
    """Same interface as the RNN decoders (src.models.rnn_decoder), so it trains and runs through the same code.

    feature_dim: D, the size of each region vector (1280 for EfficientNet-B0).
    vocab_size: V, the number of word ids.
    d_model: the size every word and region vector is turned into; num_heads must divide it.
    num_layers / ff_dim / dropout: how many decoder layers, the feed-forward width inside each, dropout rate.
    num_regions: N, how many image regions (7 x 7 = 49); each gets its own learned position vector.
    max_len: the longest token sequence the position table covers (<sos> + 32 words + <eos> fits easily).
    tie_weights: share the word embedding with the output layer: the same vector says what a word means
        when reading it and when choosing it. Fewer weights, which helps with only ~5,000 training images.
    """

    def __init__(self, feature_dim: int, vocab_size: int, d_model: int = 256, num_heads: int = 8,
                 num_layers: int = 3, ff_dim: int = 1024, dropout: float = 0.2, num_regions: int = 49,
                 max_len: int = 64, tie_weights: bool = True, pad_id: int = 0, sos_id: int = 1, eos_id: int = 2):
        super().__init__()
        self.pad_id, self.sos_id, self.eos_id = pad_id, sos_id, eos_id
        self.d_model, self.num_regions = d_model, num_regions
        # image side: each region vector to d_model, plus "where in the 7x7 grid this region is"
        self.feature_proj = nn.Sequential(nn.Linear(feature_dim, d_model), nn.LayerNorm(d_model))
        self.region_positions = nn.Parameter(torch.randn(1, num_regions, d_model) * 0.02)
        # text side: word vectors plus fixed positions
        self.embedding = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embedding.weight, std=d_model ** -0.5)  # times sqrt(d_model) below: unit scale
        self.positions = SinusoidalPositions(d_model, max_len)
        self.dropout = nn.Dropout(dropout)
        # norm_first (pre-LayerNorm) trains more stably than the original post-norm layout
        layer = nn.TransformerDecoderLayer(d_model, num_heads, ff_dim, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.layers = nn.TransformerDecoder(layer, num_layers, norm=nn.LayerNorm(d_model))
        self.output = nn.Linear(d_model, vocab_size)
        if tie_weights:
            self.output.weight = self.embedding.weight

    def encode_image(self, features: torch.Tensor) -> torch.Tensor:
        """Region features (B, N, D) -> the memory the words attend to (B, N, d_model)."""
        if features.size(1) != self.num_regions:
            raise ValueError(f"expected {self.num_regions} image regions, got {features.size(1)}")
        return self.dropout(self.feature_proj(features) + self.region_positions)

    def embed_words(self, tokens: torch.Tensor) -> torch.Tensor:
        """Word ids (B, T) -> word vectors with positions (B, T, d_model)."""
        scaled = self.embedding(tokens) * math.sqrt(self.d_model)
        return self.dropout(scaled + self.positions(tokens.size(1)))

    @staticmethod
    def causal_mask(length: int, device) -> torch.Tensor:
        """(T, T), True above the diagonal: position t may not look at positions after t."""
        return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)

    def decode(self, memory: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """The layers over already-encoded image memory: tokens (B, T) -> logits (B, T, V)."""
        length = tokens.size(1)
        hidden = self.layers(self.embed_words(tokens), memory,
                             tgt_mask=self.causal_mask(length, tokens.device), tgt_is_causal=True,
                             tgt_key_padding_mask=tokens == self.pad_id)  # never attend to <pad>
        return self.output(hidden)

    def forward(self, features: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Teacher forcing, as in RNNDecoder.forward: features (B, N, D) and input tokens (B, T) -> logits (B, T, V).
        logits[:, t] scores the word after tokens[:, t]; the caller shifts the caption."""
        return self.decode(self.encode_image(features), tokens)

    def extra_loss(self, tokens: torch.Tensor) -> torch.Tensor:
        """No loss term beyond the cross-entropy (the attention decoders add one; this one does not)."""
        return torch.zeros((), device=tokens.device)
