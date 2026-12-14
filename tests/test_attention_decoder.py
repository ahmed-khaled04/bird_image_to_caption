"""Attention decoders: the shared decoder behaviour plus attention-specific checks; no encoder or data needed."""
import unittest

import torch

from src.models.attention_decoder import AdditiveAttention, AttentionGRUDecoder, AttentionLSTMDecoder
from tests.test_rnn_decoder import B, D, H, N, T, V, SharedDecoderTests


class AttentionChecks(SharedDecoderTests):
    state_rows = (B, H)  # cells keep h as (batch, hidden), no layer dimension

    def test_two_layers_start_from_the_same_vector(self):
        """Replaces the shared test: attention decoders have exactly one layer."""
        self.assertEqual(self.decoder.num_layers, 1)
        with self.assertRaises(TypeError):
            self.make_decoder(num_layers=2)

    def test_attention_weights_are_a_distribution_over_regions(self):
        self.decoder(self.features, self.tokens)
        weights = self.decoder.last_attention
        self.assertEqual(tuple(weights.shape), (B, T, N))
        self.assertTrue((weights >= 0).all())
        self.assertTrue(torch.allclose(weights.sum(dim=2), torch.ones(B, T)))

    def test_attention_moves_between_words(self):
        """The weights depend on the memory, which changes with every word read."""
        self.decoder.eval()
        self.decoder(self.features, self.tokens)
        weights = self.decoder.last_attention
        self.assertFalse(torch.allclose(weights[:, 0], weights[:, 1]))

    def test_each_step_reads_the_image_again(self):
        """Unlike the plain decoders, changing the image changes a step even when the state is the same."""
        self.decoder.eval()
        state = self.decoder.init_state(self.features)
        words = torch.full((B,), 1)
        same, _ = self.decoder.step(words, state, self.features)
        other, _ = self.decoder.step(words, state, torch.randn(B, N, D))
        self.assertFalse(torch.allclose(same, other))

    # --- attention loss

    def test_attention_loss_matches_the_formula(self):
        decoder = self.make_decoder()
        tokens = torch.tensor([[1, 5, 6, 2, 0]])  # <sos> two words <eos> <pad>: 3 real steps
        weights = torch.zeros(1, 5, N)
        weights[0, :, 0] = 1.0                    # every step looks only at region 0
        decoder.last_attention = weights
        # region 0 gets 3 (one per real step) -> (1 - 3)^2 = 4; the other N - 1 regions get 0 -> 1 each
        self.assertAlmostEqual(decoder.extra_loss(tokens).item(), 4 + (N - 1))

    def test_attention_loss_skips_pad_and_eos_steps(self):
        decoder = self.make_decoder()
        decoder.last_attention = torch.rand(1, 5, N).softmax(dim=2)
        short = decoder.extra_loss(torch.tensor([[1, 5, 2, 0, 0]]))
        decoder.last_attention[0, 2:] = torch.rand(3, N).softmax(dim=1)  # change only the <eos>/<pad> steps
        self.assertAlmostEqual(decoder.extra_loss(torch.tensor([[1, 5, 2, 0, 0]])).item(), short.item(), places=6)

    def test_attention_loss_trains_the_attention_and_can_be_turned_off(self):
        self.decoder(self.features, self.tokens)
        self.decoder.extra_loss(self.tokens).backward()
        self.assertIsNotNone(self.decoder.attention.score.weight.grad)
        off = self.make_decoder(attention_reg=0.0)
        off(self.features, self.tokens)
        self.assertEqual(off.extra_loss(self.tokens).item(), 0.0)


class AdditiveAttentionTests(unittest.TestCase):
    def test_projecting_once_gives_the_same_result(self):
        torch.manual_seed(0)
        attention = AdditiveAttention(feature_dim=D, hidden_dim=H, attention_dim=16)
        features, hidden = torch.randn(B, N, D), torch.randn(B, H)
        context, weights = attention(features, hidden)
        cached_context, cached_weights = attention(features, hidden, attention.feature_proj(features))
        self.assertTrue(torch.allclose(context, cached_context) and torch.allclose(weights, cached_weights))

    def test_context_is_the_weighted_average_of_the_regions(self):
        torch.manual_seed(0)
        attention = AdditiveAttention(feature_dim=D, hidden_dim=H, attention_dim=16)
        features, hidden = torch.randn(B, N, D), torch.randn(B, H)
        context, weights = attention(features, hidden)
        self.assertEqual(tuple(context.shape), (B, D))
        self.assertTrue(torch.allclose(context, torch.einsum("bn,bnd->bd", weights, features), atol=1e-6))

    def test_identical_regions_give_that_region_back(self):
        attention = AdditiveAttention(feature_dim=D, hidden_dim=H, attention_dim=16)
        region = torch.randn(B, 1, D)
        context, weights = attention(region.expand(B, N, D), torch.randn(B, H))
        self.assertTrue(torch.allclose(weights, torch.full((B, N), 1 / N)))
        self.assertTrue(torch.allclose(context, region.squeeze(1), atol=1e-6))


class AttentionLSTMDecoderTests(AttentionChecks, unittest.TestCase):
    decoder_class = AttentionLSTMDecoder


class AttentionGRUDecoderTests(AttentionChecks, unittest.TestCase):
    decoder_class = AttentionGRUDecoder


if __name__ == "__main__":
    unittest.main()
