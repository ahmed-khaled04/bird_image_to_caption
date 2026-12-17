"""Transformer caption decoder on random features and token ids; no encoder or data needed."""
import math
import unittest

import torch

from src.models.transformer_decoder import SinusoidalPositions, TransformerCaptionDecoder
from src.training.caption_trainer import caption_loss, evaluate_loss, train_one_epoch

B, N, D, V, T = 3, 4, 12, 25, 7   # batch, image regions, feature size, vocabulary size, caption length
PAD, SOS, EOS = 0, 1, 2


def make_decoder(**kwargs):
    torch.manual_seed(0)
    settings = dict(feature_dim=D, vocab_size=V, d_model=16, num_heads=4, num_layers=2, ff_dim=32, dropout=0.0,
                    num_regions=N)
    return TransformerCaptionDecoder(**{**settings, **kwargs})


class TransformerDecoderTests(unittest.TestCase):
    def setUp(self):
        self.decoder = make_decoder().eval()
        generator = torch.Generator().manual_seed(1)
        self.features = torch.randn(B, N, D, generator=generator)
        self.tokens = torch.randint(3, V, (B, T), generator=generator)
        self.tokens[:, 0] = SOS

    def test_logits_shape(self):
        self.assertEqual(tuple(self.decoder(self.features, self.tokens).shape), (B, T, V))

    def test_a_position_never_sees_later_words(self):
        """The causal mask: changing word 4 changes the logits at positions 4.. but not at 0..3."""
        changed = self.tokens.clone()
        changed[:, 4] = (changed[:, 4] + 1 - 3) % (V - 3) + 3
        before, after = self.decoder(self.features, self.tokens), self.decoder(self.features, changed)
        torch.testing.assert_close(before[:, :4], after[:, :4])
        self.assertFalse(torch.allclose(before[:, 4:], after[:, 4:]))

    def test_padding_changes_no_real_position(self):
        padded = torch.cat([self.tokens, torch.full((B, 5), PAD)], dim=1)
        torch.testing.assert_close(self.decoder(self.features, padded)[:, :T], self.decoder(self.features, self.tokens))

    def test_the_image_matters_at_every_position(self):
        other = self.decoder(torch.randn(B, N, D), self.tokens)
        difference = (other - self.decoder(self.features, self.tokens)).abs().amax(dim=-1)   # (B, T)
        self.assertTrue(bool((difference > 1e-4).all()))

    def test_every_weight_gets_a_gradient(self):
        decoder = make_decoder().train()
        loss, _, _ = caption_loss(decoder, self.features, self.tokens, PAD)
        loss.backward()
        missing = [name for name, p in decoder.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
        self.assertEqual(missing, [])

    def test_tied_weights(self):
        self.assertIs(self.decoder.output.weight, self.decoder.embedding.weight)
        untied = make_decoder(tie_weights=False)
        self.assertIsNot(untied.output.weight, untied.embedding.weight)
        self.assertGreater(sum(p.numel() for p in untied.parameters()), sum(p.numel() for p in self.decoder.parameters()))

    def test_wrong_number_of_regions_is_refused(self):
        with self.assertRaisesRegex(ValueError, "regions"):
            self.decoder(torch.randn(B, N + 1, D), self.tokens)

    def test_extra_loss_is_zero(self):
        self.assertEqual(self.decoder.extra_loss(self.tokens).item(), 0.0)

    def test_memorizes_a_tiny_set_through_the_training_step(self):
        """The same overfit check as the LSTM: through the shared training step, the loss must reach ~0."""
        decoder = make_decoder()
        captions = torch.tensor([[SOS, 5, 6, 7, EOS, PAD], [SOS, 8, 9, EOS, PAD, PAD], [SOS, 10, 11, 12, 13, EOS]])
        loader = [(self.features, captions, torch.tensor([5, 4, 6]))]
        optimizer = torch.optim.Adam(decoder.parameters(), lr=3e-3)
        start = evaluate_loss(None, decoder, loader, "cpu", PAD)["loss"]
        for _ in range(150):
            train_one_epoch(None, decoder, loader, optimizer, "cpu", PAD, grad_clip=1.0)
        self.assertGreater(start, 2.0)
        self.assertLess(evaluate_loss(None, decoder, loader, "cpu", PAD)["loss"], 0.05)


class TransformerGenerationTests(unittest.TestCase):
    def setUp(self):
        self.decoder = make_decoder().eval()
        self.features = torch.randn(B, N, D, generator=torch.Generator().manual_seed(2))

    def test_step_matches_the_last_position_of_forward(self):
        state = self.decoder.init_state(self.features)
        prefix = torch.tensor([[SOS, 5, 6], [SOS, 7, 8], [SOS, 9, 10]])
        for t in range(prefix.size(1)):
            scores, state = self.decoder.step(prefix[:, t], state, self.features)
        torch.testing.assert_close(scores, self.decoder(self.features, prefix)[:, -1])
        torch.testing.assert_close(state[1], prefix)

    def test_greedy_picks_what_forward_scores_highest(self):
        """Every generated word is the argmax of forward on <sos> + the words before it."""
        generated = self.decoder.generate(self.features, max_len=8, beam_size=1)
        for row in range(B):
            words = generated[row].tolist()
            for t, word in enumerate(words):
                if t > 0 and words[t - 1] in (EOS, PAD):
                    self.assertEqual(word, PAD)                     # after <eos>, only padding
                    continue
                prefix = torch.tensor([[SOS] + words[:t]])
                self.assertEqual(word, self.decoder(self.features[row:row + 1], prefix)[0, -1].argmax().item())

    def test_stops_at_eos_or_max_len(self):
        decoder = make_decoder().eval()
        with torch.no_grad():
            decoder.output.bias.zero_()
            decoder.output.bias[EOS] = 100.0                         # <eos> always wins
        generated = decoder.generate(self.features, max_len=8)
        self.assertEqual(generated.tolist(), [[EOS]] * B)
        long = self.decoder.generate(self.features, max_len=5)
        self.assertLessEqual(long.size(1), 5)

    def test_beam_search(self):
        greedy = self.decoder.generate(self.features, max_len=8, beam_size=1)
        beam = self.decoder.generate(self.features, max_len=8, beam_size=3)
        self.assertEqual(beam.size(0), B)
        self.assertLessEqual(beam.size(1), 8)
        self.assertEqual(beam.dtype, torch.long)
        torch.testing.assert_close(self.decoder.generate(self.features, max_len=8, beam_size=3), beam)  # deterministic
        self.assertEqual(greedy.size(0), B)

    def test_beam_search_keeps_the_most_likely_caption_per_word(self):
        """With length normalization, beam search's caption is at least as likely per word as greedy's."""
        def per_word_log_prob(caption, row):
            words = [w for w in caption if w != PAD]
            prefix = torch.tensor([[SOS] + words[:-1]])
            log_probs = torch.log_softmax(self.decoder(self.features[row:row + 1], prefix)[0], dim=-1)
            return sum(log_probs[t, w].item() for t, w in enumerate(words)) / len(words)
        greedy = self.decoder.generate(self.features, max_len=6, beam_size=1).tolist()
        beam = self.decoder.generate(self.features, max_len=6, beam_size=4).tolist()
        for row in range(B):
            self.assertGreaterEqual(per_word_log_prob(beam[row], row) + 1e-5, per_word_log_prob(greedy[row], row))


class SinusoidalPositionsTests(unittest.TestCase):
    def test_values_and_length_limit(self):
        table = SinusoidalPositions(8, max_len=10)(10)
        self.assertEqual(tuple(table.shape), (10, 8))
        self.assertAlmostEqual(table[3, 0].item(), math.sin(3), places=5)            # dimension 0: sin(p)
        self.assertAlmostEqual(table[3, 1].item(), math.cos(3), places=5)            # dimension 1: cos(p)
        self.assertEqual(len({tuple(row.tolist()) for row in table}), 10)            # every position differs
        with self.assertRaises(ValueError):
            SinusoidalPositions(8, max_len=10)(11)


if __name__ == "__main__":
    unittest.main()
