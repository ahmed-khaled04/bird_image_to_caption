"""RNN caption decoders with attention over the image regions ("Show, Attend and Tell", Xu et al. 2015).

The plain decoders average the N regions once and only use the image as their starting memory. Here, before
every word, the decoder looks at all N regions again and decides which ones matter for the next word:

    previous memory h ──┐
                        ├─> one score per region ─softmax─> weights (N, sum to 1)
    each region (D) ────┘
    context = weighted average of the regions (D)       e.g. mostly the head regions when writing "crown"
    RNN input = [word vector ; context]

The rest (embedding, starting state from the averaged image, output layer, generate, beam search) is the
same as RNNDecoder. The RNN runs one step at a time, because each step's attention needs the previous memory.
"""
import torch
from torch import nn

from src.models.rnn_decoder import RNNDecoder


class AdditiveAttention(nn.Module):
    """Scores each region against the decoder memory: score = v . tanh(W_f region + W_h h) (Bahdanau-style).

    Both are projected to attention_dim so they can be added; tanh mixes them; v turns the result into one
    number per region. Softmax over the regions turns the scores into weights.
    """

    def __init__(self, feature_dim: int, hidden_dim: int, attention_dim: int):
        super().__init__()
        self.feature_proj = nn.Linear(feature_dim, attention_dim)
        self.hidden_proj = nn.Linear(hidden_dim, attention_dim)
        self.score = nn.Linear(attention_dim, 1)

    def forward(self, features: torch.Tensor, hidden: torch.Tensor, projected: torch.Tensor = None):
        """features (B, N, D), hidden (B, H) -> context (B, D) and weights (B, N).

        The regions do not change while a caption is written, so a caller running many steps can project them
        once (projected = self.feature_proj(features), (B, N, A)) and pass that in instead of redoing it.
        """
        if projected is None:
            projected = self.feature_proj(features)
        energy = torch.tanh(projected + self.hidden_proj(hidden).unsqueeze(1))                  # (B, N, A)
        weights = torch.softmax(self.score(energy).squeeze(2), dim=1)                           # (B, N)
        context = (weights.unsqueeze(2) * features).sum(dim=1)                                  # (B, D)
        return context, weights


class AttentionRNNDecoder(RNNDecoder):
    """Shared base for the attention LSTM and GRU. One RNN layer (a cell run step by step).

    After forward, last_attention holds the weights it used, (B, T, N): for the attention loss and for
    showing which regions each word looked at.

    attention_reg: weight of the attention loss (see extra_loss); 1.0 as in Show, Attend and Tell, 0 turns it off.
    """

    def __init__(self, feature_dim: int, vocab_size: int, embed_dim: int = 256, hidden_dim: int = 512,
                 attention_dim: int = 256, attention_reg: float = 1.0, dropout: float = 0.3,
                 pad_id: int = 0, sos_id: int = 1, eos_id: int = 2):
        super().__init__(feature_dim, vocab_size, embed_dim, hidden_dim, num_layers=1, dropout=dropout,
                         pad_id=pad_id, sos_id=sos_id, eos_id=eos_id)
        self.attention = AdditiveAttention(feature_dim, hidden_dim, attention_dim)
        self.attention_reg = attention_reg
        self.last_attention = None

    def _rnn_input_size(self, embed_dim, feature_dim):
        return embed_dim + feature_dim  # word vector and context, side by side

    def _hidden(self, state) -> torch.Tensor:
        """The h part of the state, (B, H): what the attention compares the regions with."""
        raise NotImplementedError

    def _attend_step(self, words, state, features, projected=None):
        context, weights = self.attention(features, self._hidden(state), projected)  # look, using the previous memory
        rnn_input = torch.cat([self.dropout(self.embedding(words)), context], dim=1)
        state = self.rnn(rnn_input, state)
        return self.output(self.dropout(self._hidden(state))), state, weights

    def step(self, words, state, features):
        scores, state, _ = self._attend_step(words, state, features)
        return scores, state

    def forward(self, features: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Teacher forcing, as in RNNDecoder.forward: input tokens (B, T) -> logits (B, T, V)."""
        state = self.init_state(features)
        projected = self.attention.feature_proj(features)  # once per caption, not once per word
        logits, weights = [], []
        for t in range(tokens.size(1)):
            scores, state, attention = self._attend_step(tokens[:, t], state, features, projected)
            logits.append(scores)
            weights.append(attention)
        self.last_attention = torch.stack(weights, dim=1)  # (B, T, N)
        return torch.stack(logits, dim=1)

    def extra_loss(self, tokens: torch.Tensor) -> torch.Tensor:
        """Attention loss ("doubly stochastic attention", Show, Attend and Tell) for the last forward call.

        Each step's weights already sum to 1 over the regions. This term also pushes each region's weights,
        summed over the words of the caption, towards 1, so that over the whole caption the decoder looks at every
        region instead of staring at one spot:  attention_reg * mean over captions of sum over regions of
        (1 - sum over words of weight)^2.
        tokens are the input tokens given to forward; steps whose input is <pad> or <eos> are not real words
        (their target is padding), so their weights are left out.
        """
        real = (tokens != self.pad_id) & (tokens != self.eos_id)                 # (B, T)
        per_region = (self.last_attention * real.unsqueeze(2)).sum(dim=1)        # (B, N)
        return self.attention_reg * ((1 - per_region) ** 2).sum(dim=1).mean()

    @staticmethod
    def _select_state(state, index):
        """Cells keep their state as (B, H), so beams are rows on dim 0 (not dim 1 as in nn.LSTM / nn.GRU)."""
        if isinstance(state, tuple):
            return tuple(part[index] for part in state)
        return state[index]


class AttentionLSTMDecoder(AttentionRNNDecoder):
    def _make_rnn(self, input_size, hidden_size, num_layers, dropout):
        return nn.LSTMCell(input_size, hidden_size)

    def _initial_state(self, hidden):
        h = hidden[0]  # (B, H): a cell has no layer dimension
        return h, torch.zeros_like(h)

    def _hidden(self, state):
        return state[0]


class AttentionGRUDecoder(AttentionRNNDecoder):
    def _make_rnn(self, input_size, hidden_size, num_layers, dropout):
        return nn.GRUCell(input_size, hidden_size)

    def _initial_state(self, hidden):
        return hidden[0]

    def _hidden(self, state):
        return state
