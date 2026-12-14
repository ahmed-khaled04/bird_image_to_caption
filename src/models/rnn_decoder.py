"""RNN caption decoders: an LSTM or GRU writes the caption one word at a time from the image features.

The image enters once, as the decoder's starting memory:

    features (B, N, D) --mean over the N regions--> (B, D) --Linear + tanh--> initial hidden state (B, H)

Then every step reads one word and predicts the next:

    word id --Embedding--> (E) --LSTM/GRU cell--> hidden (H) --Linear--> one score per vocabulary word (V)

RNNDecoder holds everything the LSTM and GRU share; a subclass only says which RNN to use and how to turn
the projected image into that RNN's starting state.
"""
import torch
from torch import nn

from src.data.dataset import DEFAULT_MAX_WORDS


class RNNDecoder(nn.Module):
    """Shared base for the LSTM and GRU decoders.

    feature_dim: D, the size of each region vector the encoder returns.
    vocab_size: V, the number of word ids (vocab.vocab_size).
    embed_dim: E, the size of a word vector.
    hidden_dim: H, the size of the RNN memory.
    pad_id, sos_id, eos_id: the special token ids; the defaults are the ones Vocabulary gives them.
    """

    def __init__(self, feature_dim: int, vocab_size: int, embed_dim: int = 256, hidden_dim: int = 512,
                 num_layers: int = 1, dropout: float = 0.3, pad_id: int = 0, sos_id: int = 1, eos_id: int = 2):
        super().__init__()
        self.pad_id, self.sos_id, self.eos_id = pad_id, sos_id, eos_id
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        # Image-to-decoder bridge: projects the pooled image vector to the size of the RNN memory.
        self.init_hidden = nn.Linear(feature_dim, hidden_dim)
        # padding_idx: the <pad> vector stays all zeros and gets no gradient.
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.rnn = self._make_rnn(self._rnn_input_size(embed_dim, feature_dim), hidden_dim, num_layers,
                                  dropout=dropout if num_layers > 1 else 0.0)  # torch only drops between layers
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def _rnn_input_size(self, embed_dim: int, feature_dim: int) -> int:
        """What the RNN reads each step: here only the word vector (the image came in through the state)."""
        return embed_dim

    def _make_rnn(self, input_size: int, hidden_size: int, num_layers: int, dropout: float) -> nn.Module:
        raise NotImplementedError

    def _initial_state(self, hidden: torch.Tensor):
        """hidden is (num_layers, B, H); return the state this RNN type starts from."""
        raise NotImplementedError

    def init_state(self, features: torch.Tensor):
        """Image features (B, N, D) -> the RNN's starting state.

        Averaging the N regions gives one vector per image (the plain, no-attention decoder looks at the whole
        image at once). tanh keeps the values in [-1, 1], the same range the RNN's own hidden state has.
        Every layer starts from the same vector.
        """
        pooled = features.mean(dim=1)                                        # (B, D)
        hidden = torch.tanh(self.init_hidden(pooled))                        # (B, H)
        hidden = hidden.unsqueeze(0).repeat(self.num_layers, 1, 1).contiguous()  # (num_layers, B, H)
        return self._initial_state(hidden)

    def forward(self, features: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Teacher forcing: features (B, N, D) and input tokens (B, T) -> logits (B, T, V).

        logits[:, t] scores the word that should come after tokens[:, t]. The caller shifts the caption:
        give tokens[:, :-1] (starts with <sos>) and compare the logits with tokens[:, 1:] (ends with <eos>),
        with a loss that ignores <pad>. The RNN reads left to right, so position t never sees later words.
        """
        state = self.init_state(features)
        embedded = self.dropout(self.embedding(tokens))   # (B, T, E)
        hidden, _ = self.rnn(embedded, state)             # (B, T, H)
        return self.output(self.dropout(hidden))          # (B, T, V)

    def extra_loss(self, tokens: torch.Tensor) -> torch.Tensor:
        """Any loss term the decoder adds to the cross-entropy, for the last forward call on these input tokens.
        None here; the attention decoders return their attention loss. The training loop can always do
        loss = cross_entropy + decoder.extra_loss(inputs), whatever the decoder."""
        return torch.zeros((), device=tokens.device)

    def step(self, words: torch.Tensor, state, features: torch.Tensor):
        """One generation step: the previous word of each caption (B,), the RNN state and the image features
        (B, N, D) -> scores for the next word (B, V) and the new state. The same layers as forward, one position
        at a time. This decoder only used the features for its starting state; attention decoders read them
        at every step."""
        embedded = self.dropout(self.embedding(words)).unsqueeze(1)  # (B, 1, E): a sequence of length 1
        hidden, state = self.rnn(embedded, state)                    # (B, 1, H)
        return self.output(self.dropout(hidden.squeeze(1))), state   # (B, V)

    @torch.no_grad()
    def generate(self, features: torch.Tensor, max_len: int = DEFAULT_MAX_WORDS + 1, beam_size: int = 1):
        """Write captions with no real caption to copy: features (B, N, D) -> word ids (B, L), L <= max_len.

        Starts every caption from <sos> and feeds each chosen word back in as the next input. A row stops at
        its <eos>; the positions after it are <pad>. The loop ends when every row has its <eos> or after
        max_len words (the default fits the longest training caption: 32 words + <eos>).
        vocab.decode(row) turns a row into text. Call decoder.eval() first, or dropout makes the output random.

        beam_size=1 is greedy: always the single best next word. beam_size=k > 1 is beam search (see
        _beam_search), run one image at a time.
        """
        if beam_size > 1:
            captions = [self._beam_search(features[i:i + 1], max_len, beam_size) for i in range(features.size(0))]
            longest = max(len(caption) for caption in captions)
            rows = [caption + [self.pad_id] * (longest - len(caption)) for caption in captions]
            return torch.tensor(rows, dtype=torch.long, device=features.device)
        state = self.init_state(features)
        words = torch.full((features.size(0),), self.sos_id, dtype=torch.long, device=features.device)
        finished = torch.zeros_like(words, dtype=torch.bool)
        generated = []
        for _ in range(max_len):
            scores, state = self.step(words, state, features)
            words = scores.argmax(dim=-1)                                 # greedy: the single best word
            words = words.masked_fill(finished, self.pad_id)              # rows already done only get <pad>
            generated.append(words)
            finished |= words == self.eos_id
            if finished.all():
                break
        return torch.stack(generated, dim=1)

    def _beam_search(self, features: torch.Tensor, max_len: int, beam_size: int) -> list:
        """Beam search for one image (features (1, N, D)) -> its best caption as a list of ids.

        Keeps the beam_size best unfinished captions ("beams"). Each step, every beam is extended by every word;
        of all those candidates, the beam_size with the highest total log-probability survive. A candidate that
        ends with <eos> is finished: it is set aside and the beam gets one slot smaller, so the search ends when
        beam_size captions are finished (or after max_len words).
        The winner is the finished caption with the highest log-probability per word. Without dividing by the
        length, short captions would win: every extra word adds a negative log-probability.
        """
        state = self.init_state(features)                                    # one beam to start with
        words = torch.tensor([self.sos_id], device=features.device)          # last word of each beam
        scores = torch.zeros(1, device=features.device)                      # total log-prob of each beam
        beams = [[]]                                                          # words of each beam so far
        finished = []                                                         # (score per word, caption)
        for _ in range(max_len):
            log_probs, state = self.step(words, state, features.expand(words.size(0), -1, -1))  # same image per beam
            log_probs = torch.log_softmax(log_probs, dim=-1)                  # (beams, V)
            vocab_size = log_probs.size(1)
            candidates = (scores.unsqueeze(1) + log_probs).flatten()          # every beam x every next word
            scores, best = candidates.topk(min(beam_size, candidates.numel()))
            parent, words = best // vocab_size, best % vocab_size             # which beam, which word
            beams = [beams[b] + [w] for b, w in zip(parent.tolist(), words.tolist())]
            state = self._select_state(state, parent)                         # each survivor gets its parent's memory

            ended = words == self.eos_id
            for i in ended.nonzero().flatten().tolist():
                finished.append((scores[i].item() / len(beams[i]), beams[i]))
            beam_size -= int(ended.sum())
            if beam_size == 0:
                break
            alive = ~ended
            beams = [beam for beam, keep in zip(beams, alive.tolist()) if keep]
            words, scores, state = words[alive], scores[alive], self._select_state(state, alive)
        else:  # max_len reached: the unfinished beams compete too
            finished += [(score / len(beam), beam) for score, beam in zip(scores.tolist(), beams)]
        return max(finished, key=lambda item: item[0])[1]

    @staticmethod
    def _select_state(state, index):
        """Pick beams out of an RNN state (rows on dim 1). Works for the GRU's h and the LSTM's (h, c)."""
        if isinstance(state, tuple):
            return tuple(part[:, index] for part in state)
        return state[:, index]


class LSTMDecoder(RNNDecoder):
    """LSTM memory: a hidden state h (what it outputs) and a cell state c (its long-term memory)."""

    def _make_rnn(self, input_size, hidden_size, num_layers, dropout):
        return nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)

    def _initial_state(self, hidden):
        # The image sets h; c starts empty and the LSTM fills it as it writes.
        return hidden, torch.zeros_like(hidden)


class GRUDecoder(RNNDecoder):
    """GRU memory: one hidden state h only. Fewer gates than the LSTM (2 instead of 3, no cell state), so about
    a quarter fewer RNN weights and a faster step; whether it captions worse is what the comparison measures."""

    def _make_rnn(self, input_size, hidden_size, num_layers, dropout):
        return nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)

    def _initial_state(self, hidden):
        # The GRU has no cell state, so the image sets its only memory.
        return hidden
