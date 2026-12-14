"""RNN decoders on random features and token ids; no encoder or data needed."""
from pathlib import Path
import unittest

import torch
import yaml
from torch import nn

from src.models.factory import DECODERS, build_decoder
from src.models.rnn_decoder import GRUDecoder, LSTMDecoder

B, N, D, V, T = 4, 49, 64, 30, 9  # batch, image regions, feature size, vocabulary size, caption length
H = 32                            # hidden size


class SharedDecoderTests:
    """Behaviour every RNN decoder must have. Subclasses set decoder_class (not a TestCase itself, so
    unittest does not run it without one)."""
    decoder_class = None
    state_rows = (1, B, H)  # shape of h: (layers, batch, hidden) for nn.LSTM / nn.GRU

    def make_decoder(self, **kwargs):
        torch.manual_seed(0)
        return self.decoder_class(feature_dim=D, vocab_size=V, embed_dim=16, hidden_dim=H, **kwargs)

    def setUp(self):
        self.decoder = self.make_decoder()
        self.features = torch.randn(B, N, D)
        self.tokens = torch.randint(1, V, (B, T))

    def hidden(self, state):
        """The h part of a state: LSTM states are (h, c), GRU states are just h."""
        return state[0] if isinstance(state, tuple) else state

    def test_logits_shape(self):
        logits = self.decoder(self.features, self.tokens)
        self.assertEqual(tuple(logits.shape), (B, T, V))

    def test_initial_state_comes_from_the_image(self):
        h = self.hidden(self.decoder.init_state(self.features))
        self.assertEqual(tuple(h.shape), self.state_rows)
        self.assertTrue((h.abs() <= 1).all())  # tanh range
        other_h = self.hidden(self.decoder.init_state(torch.randn(B, N, D)))
        self.assertFalse(torch.allclose(h, other_h))

    def test_two_layers_start_from_the_same_vector(self):
        h = self.hidden(self.make_decoder(num_layers=2).init_state(self.features))
        self.assertEqual(tuple(h.shape), (2, B, H))
        self.assertTrue(torch.equal(h[0], h[1]))

    def test_position_t_does_not_see_later_words(self):
        self.decoder.eval()  # no dropout, so both runs are deterministic
        changed = self.tokens.clone()
        changed[:, 5:] = (changed[:, 5:] % (V - 1)) + 1  # different words from position 5 on
        before, after = self.decoder(self.features, self.tokens), self.decoder(self.features, changed)
        self.assertTrue(torch.allclose(before[:, :5], after[:, :5]))
        self.assertFalse(torch.allclose(before[:, 5:], after[:, 5:]))

    def test_extra_loss_is_zero_for_plain_decoders(self):
        if hasattr(self.decoder, "attention"):
            self.skipTest("attention decoders have an attention loss")
        self.decoder(self.features, self.tokens)
        self.assertEqual(self.decoder.extra_loss(self.tokens).item(), 0.0)

    def test_pad_embedding_is_zero(self):
        self.assertTrue((self.decoder.embedding.weight[0] == 0).all())

    def test_overfits_a_tiny_batch(self):
        """Sanity check: with teacher forcing and the shifted targets, the loss on one batch goes near 0."""
        decoder = self.make_decoder(dropout=0.0)
        tokens = self.tokens.clone()
        tokens[:, -2:] = 0  # some padding at the end
        loss_fn = nn.CrossEntropyLoss(ignore_index=0)
        optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-2)
        for _ in range(200):
            logits = decoder(self.features, tokens[:, :-1])
            loss = loss_fn(logits.reshape(-1, V), tokens[:, 1:].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.assertLess(loss.item(), 0.05)

    # --- greedy generation (sos=1, eos=2, pad=0 are the defaults)

    def test_generate_returns_ids_without_gradients(self):
        self.decoder.eval()
        ids = self.decoder.generate(self.features, max_len=6)
        self.assertEqual(ids.dtype, torch.long)
        self.assertEqual(ids.shape[0], B)
        self.assertLessEqual(ids.shape[1], 6)
        self.assertFalse(ids.requires_grad)

    def test_generate_stops_early_when_every_row_ends(self):
        self.decoder.eval()
        with torch.no_grad():
            self.decoder.output.bias[2] = 100.0  # <eos> always wins
        ids = self.decoder.generate(self.features, max_len=6)
        self.assertEqual(ids.tolist(), [[2]] * B)

    def test_generate_stops_at_max_len_without_eos(self):
        self.decoder.eval()
        with torch.no_grad():
            self.decoder.output.bias[5] = 100.0  # word 5 always wins, <eos> never comes
        ids = self.decoder.generate(self.features, max_len=6)
        self.assertEqual(ids.tolist(), [[5] * 6] * B)

    def test_greedy_picks_what_forward_scores_highest(self):
        """step() and forward() are the same network: feeding the generated words back through forward must
        give the same best word at every position up to each row's <eos>."""
        self.decoder.eval()
        ids = self.decoder.generate(self.features, max_len=8)
        inputs = torch.cat([torch.full((B, 1), 1), ids[:, :-1]], dim=1)  # <sos> + generated, shifted right
        best = self.decoder(self.features, inputs).argmax(dim=-1)
        is_eos = (ids == 2).long()
        before_or_at_eos = (is_eos.cumsum(dim=1) - is_eos) == 0
        self.assertTrue(torch.equal(best[before_or_at_eos], ids[before_or_at_eos]))

    def test_generate_reproduces_memorised_captions(self):
        """After overfitting 4 captions of different lengths, greedy writes them back exactly, with <pad>
        after each row's <eos>."""
        tokens = torch.tensor([[1, 5, 6, 7, 2, 0, 0],
                               [1, 8, 9, 2, 0, 0, 0],
                               [1, 10, 11, 12, 13, 14, 2],
                               [1, 15, 2, 0, 0, 0, 0]])
        decoder = self.memorise(tokens)
        self.assertEqual(decoder.generate(self.features, max_len=10).tolist(), tokens[:, 1:].tolist())

    # --- beam search

    def memorise(self, tokens, steps=300):
        decoder = self.make_decoder(dropout=0.0)
        loss_fn = nn.CrossEntropyLoss(ignore_index=0)
        optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-2)
        for _ in range(steps):
            logits = decoder(self.features, tokens[:, :-1])
            loss = loss_fn(logits.reshape(-1, V), tokens[:, 1:].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return decoder.eval()

    def test_beam_output_format(self):
        self.decoder.eval()
        ids = self.decoder.generate(self.features, max_len=6, beam_size=3)
        self.assertEqual(ids.dtype, torch.long)
        self.assertEqual(ids.shape[0], B)
        self.assertLessEqual(ids.shape[1], 6)
        for row in ids.tolist():  # after a row's <eos> there is only <pad>
            if 2 in row:
                self.assertTrue(all(w == 0 for w in row[row.index(2) + 1:]))

    def test_beam_stops_at_eos_and_at_max_len(self):
        self.decoder.eval()
        with torch.no_grad():
            self.decoder.output.bias[2] = 100.0
        self.assertEqual(self.decoder.generate(self.features, max_len=6, beam_size=3).tolist(), [[2]] * B)
        with torch.no_grad():
            self.decoder.output.bias[2] = 0.0
            self.decoder.output.bias[5] = 100.0
        self.assertEqual(self.decoder.generate(self.features, max_len=6, beam_size=3).tolist(), [[5] * 6] * B)

    def test_beam_reproduces_memorised_captions(self):
        tokens = torch.tensor([[1, 5, 6, 7, 2, 0, 0],
                               [1, 8, 9, 2, 0, 0, 0],
                               [1, 10, 11, 12, 13, 14, 2],
                               [1, 15, 2, 0, 0, 0, 0]])
        decoder = self.memorise(tokens)
        self.assertEqual(decoder.generate(self.features, max_len=10, beam_size=4).tolist(), tokens[:, 1:].tolist())

    def test_wide_beam_finds_the_best_caption(self):
        """With a 6-word vocabulary and at most 3 words, a beam of 1000 never drops anything, so it must return
        the caption that scores best (log-probability per word) among all 6 + 36 + 216 possible ones."""
        torch.manual_seed(0)
        decoder = self.decoder_class(feature_dim=D, vocab_size=6, embed_dim=8, hidden_dim=8).eval()
        features = torch.randn(1, N, D)

        def score(caption):
            inputs = torch.tensor([[1] + caption[:-1]])
            log_probs = torch.log_softmax(decoder(features, inputs), dim=-1)[0]
            return log_probs[range(len(caption)), caption].sum().item() / len(caption)

        def all_captions(prefix=()):  # every caption that ends at <eos> or reaches 3 words
            for word in range(6):
                caption = list(prefix) + [word]
                if word == 2 or len(caption) == 3:
                    yield caption
                else:
                    yield from all_captions(caption)

        best = max(all_captions(), key=score)
        found = decoder.generate(features, max_len=3, beam_size=1000)[0].tolist()
        found = [w for w in found if w != 0] if 2 in found else found
        self.assertEqual(found, best)


class LSTMDecoderTests(SharedDecoderTests, unittest.TestCase):
    decoder_class = LSTMDecoder

    def test_state_is_h_and_empty_c(self):
        h, c = self.decoder.init_state(self.features)
        self.assertEqual(h.shape, c.shape)
        self.assertTrue((c == 0).all())


class GRUDecoderTests(SharedDecoderTests, unittest.TestCase):
    decoder_class = GRUDecoder

    def test_state_is_only_h(self):
        state = self.decoder.init_state(self.features)
        self.assertIsInstance(state, torch.Tensor)
        self.assertEqual(tuple(state.shape), (1, B, H))

    def test_gru_has_fewer_rnn_weights_than_lstm(self):
        """GRU: 3 weight blocks per layer (2 gates + candidate); LSTM: 4 (3 gates + candidate)."""
        lstm = LSTMDecoder(feature_dim=D, vocab_size=V, embed_dim=16, hidden_dim=H)
        count = lambda rnn: sum(p.numel() for p in rnn.parameters())
        self.assertEqual(count(self.decoder.rnn) * 4, count(lstm.rnn) * 3)



CONFIGS = Path(__file__).resolve().parent.parent / "configs"


class DecoderFactoryTests(unittest.TestCase):
    def test_names_build_the_right_class(self):
        self.assertIsInstance(build_decoder("lstm", feature_dim=D, vocab_size=V), LSTMDecoder)
        self.assertIsInstance(build_decoder("gru", feature_dim=D, vocab_size=V), GRUDecoder)

    def test_unknown_name_lists_the_choices(self):
        with self.assertRaisesRegex(ValueError, "gru"):
            build_decoder("rnn", feature_dim=D, vocab_size=V)

    def test_checkpoint_config_rebuilds_the_same_decoder(self):
        decoder = build_decoder("gru", feature_dim=D, vocab_size=V, hidden_dim=H, num_layers=2)
        config = dict(decoder.checkpoint_config)
        rebuilt = build_decoder(config.pop("decoder"), **config)
        rebuilt.load_state_dict(decoder.state_dict())  # same layers and shapes, or this raises
        self.assertEqual(rebuilt.num_layers, 2)

    def test_config_files_build_their_decoder(self):
        for name in ["lstm", "gru", "lstm_attention", "gru_attention"]:
            config = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
            self.assertEqual(config["decoder"], name)
            self.assertIn(config["decoder"], DECODERS)
            decoder = build_decoder(config["decoder"], feature_dim=1280, vocab_size=1124, **config["decoder_args"])
            self.assertIsInstance(decoder, DECODERS[name])

    def test_lstm_and_gru_configs_differ_only_in_the_decoder(self):
        for pair in [("lstm", "gru"), ("lstm_attention", "gru_attention")]:
            lstm, gru = (yaml.safe_load((CONFIGS / f"{n}.yaml").read_text()) for n in pair)
            lstm.pop("decoder"), gru.pop("decoder")
            self.assertEqual(lstm, gru)

    def test_attention_configs_only_add_attention_settings(self):
        plain, attention = (yaml.safe_load((CONFIGS / f"{n}.yaml").read_text()) for n in ["lstm", "lstm_attention"])
        plain_args, attention_args = plain.pop("decoder_args"), attention.pop("decoder_args")
        plain.pop("decoder"), attention.pop("decoder")
        self.assertEqual(plain, attention)  # same encoder, data, training and generation
        plain_args.pop("num_layers")
        self.assertEqual({k: v for k, v in attention_args.items() if not k.startswith("attention_")}, plain_args)

if __name__ == "__main__":
    unittest.main()
