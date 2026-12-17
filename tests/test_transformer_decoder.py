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
