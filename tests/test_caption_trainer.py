"""Caption training step on a dummy decoder and tiny fake batches; no data, encoder weights or GPU needed."""
import math
import unittest

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from src.models.caption_encoder import FrozenCaptionEncoder
from src.models.factory import build_classifier
from src.models.rnn_decoder import LSTMDecoder
from src.training.caption_trainer import caption_loss, evaluate_loss, train_one_epoch

PAD, SOS, EOS = 0, 1, 2
V, D = 20, 8  # vocabulary size, region feature size


class DummyDecoder(nn.Module):
    """The smallest thing with the decoder interface: each position's logits come from its input word and
    the mean image feature. No recurrence, so a test can predict exactly what the loss sees."""

    def __init__(self, extra: float = 0.0):
        super().__init__()
        self.embedding = nn.Embedding(V, V)
        self.image = nn.Linear(D, V)
        self.extra = extra
        self.seen_inputs = None

    def forward(self, features, tokens):
        self.seen_inputs = tokens
        return self.embedding(tokens) + self.image(features.mean(1)).unsqueeze(1)

    def extra_loss(self, tokens):
        return torch.tensor(self.extra)


def make_batch(lengths, seed=0):
    """Fake caption_collate output: features (B, 4, D) and padded [<sos>, words..., <eos>] tokens."""
    generator = torch.Generator().manual_seed(seed)
    captions = [torch.tensor([SOS] + torch.randint(3, V, (n,), generator=generator).tolist() + [EOS])
                for n in lengths]
    tokens = pad_sequence(captions, batch_first=True, padding_value=PAD)
    features = torch.randn(len(lengths), 4, D, generator=generator)
    return features, tokens, torch.tensor([len(c) for c in captions])


class CaptionLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.decoder = DummyDecoder()
        self.features, self.tokens, self.lengths = make_batch([3, 5, 1])

    def test_decoder_reads_the_caption_without_its_last_token(self):
        caption_loss(self.decoder, self.features, self.tokens, PAD)
        torch.testing.assert_close(self.decoder.seen_inputs, self.tokens[:, :-1])

    def test_counts_real_target_words_only(self):
        _, _, words = caption_loss(self.decoder, self.features, self.tokens, PAD)
        self.assertEqual(words, int((self.lengths - 1).sum()))  # every token after <sos>, <eos> included

    def test_matches_a_hand_computed_cross_entropy(self):
        _, cross_entropy, _ = caption_loss(self.decoder, self.features, self.tokens, PAD)
        logits = self.decoder(self.features, self.tokens[:, :-1])
        losses = [-torch.log_softmax(logits[b, t], -1)[self.tokens[b, t + 1]]
                  for b in range(len(self.lengths)) for t in range(int(self.lengths[b]) - 1)]
        torch.testing.assert_close(cross_entropy, torch.stack(losses).mean())

    def test_padding_changes_nothing(self):
        padded = torch.cat([self.tokens, torch.full((3, 6), PAD)], dim=1)
        loss_a, ce_a, words_a = caption_loss(self.decoder, self.features, self.tokens, PAD)
        loss_b, ce_b, words_b = caption_loss(self.decoder, self.features, padded, PAD)
        torch.testing.assert_close(ce_a, ce_b)
        self.assertEqual(words_a, words_b)

    def test_extra_loss_is_added_to_the_loss_only(self):
        self.decoder.extra = 1.5
        loss, cross_entropy, _ = caption_loss(self.decoder, self.features, self.tokens, PAD)
        torch.testing.assert_close(loss, cross_entropy + 1.5)

    def test_label_smoothing_raises_the_loss_of_a_confident_model(self):
        with torch.no_grad():
            self.decoder.embedding.weight.mul_(50)  # very confident logits
        _, plain, _ = caption_loss(self.decoder, self.features, self.tokens, PAD)
        _, smoothed, _ = caption_loss(self.decoder, self.features, self.tokens, PAD, label_smoothing=0.1)
        self.assertNotAlmostEqual(plain.item(), smoothed.item(), places=3)


class TrainOneEpochTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.decoder = DummyDecoder()
        self.optimizer = torch.optim.SGD(self.decoder.parameters(), lr=0.1)
        self.loader = [make_batch([2, 4], seed=1), make_batch([3], seed=2)]

    def test_updates_the_decoder(self):
        before = [p.clone() for p in self.decoder.parameters()]
        result = train_one_epoch(None, self.decoder, self.loader, self.optimizer, "cpu", PAD)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, self.decoder.parameters())))
        self.assertEqual(set(result), {"loss", "cross_entropy"})
        self.assertTrue(self.decoder.training)

    def test_epoch_mean_is_weighted_by_words(self):
        """A batch with more real words counts more, so the mean is per word, not per batch."""
        decoder = DummyDecoder()
        optimizer = torch.optim.SGD(decoder.parameters(), lr=0.0)  # nothing changes between batches
        per_batch = [caption_loss(decoder, f, t, PAD) for f, t, _ in self.loader]
        expected = sum(ce.item() * n for _, ce, n in per_batch) / sum(n for _, _, n in per_batch)
        result = train_one_epoch(None, decoder, self.loader, optimizer, "cpu", PAD)
        self.assertAlmostEqual(result["cross_entropy"], expected, places=5)

    def test_frozen_encoder_gets_no_gradient(self):
        encoder = FrozenCaptionEncoder(build_classifier("scratch", num_classes=5, widths=[4, D]).encoder)
        images = torch.randn(2, 3, 32, 32)
        _, tokens, lengths = make_batch([2, 3])
        train_one_epoch(encoder, self.decoder, [(images, tokens, lengths)], self.optimizer, "cpu", PAD)
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))
        self.assertFalse(encoder.training)

    def test_gradient_clipping(self):
        with torch.no_grad():
            self.decoder.embedding.weight.mul_(1000)  # huge loss, huge gradient
        optimizer = torch.optim.SGD(self.decoder.parameters(), lr=1.0)
        before = [p.clone() for p in self.decoder.parameters()]
        train_one_epoch(None, self.decoder, self.loader[:1], optimizer, "cpu", PAD, grad_clip=0.01)
        step = torch.cat([(a - b).flatten() for a, b in zip(self.decoder.parameters(), before)])
        self.assertLessEqual(step.norm().item(), 0.01 + 1e-6)  # SGD step = lr * clipped gradient

    def test_per_step_scheduler_is_stepped_every_batch(self):
        scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lambda step: 1.0)
        train_one_epoch(None, self.decoder, self.loader, self.optimizer, "cpu", PAD, scheduler=scheduler)
        self.assertEqual(scheduler.last_epoch, len(self.loader))

    def test_non_finite_loss_stops_training(self):
        self.decoder.extra = float("nan")
        with self.assertRaises(FloatingPointError):
            train_one_epoch(None, self.decoder, self.loader, self.optimizer, "cpu", PAD)

    def test_empty_loader_is_refused(self):
        with self.assertRaises(ValueError):
            train_one_epoch(None, self.decoder, [], self.optimizer, "cpu", PAD)


class EvaluateLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.decoder = DummyDecoder(extra=3.0)
        self.loader = [make_batch([2, 4], seed=1), make_batch([3], seed=2)]

    def test_perplexity_is_exp_of_the_loss_and_ignores_extra_loss(self):
        result = evaluate_loss(None, self.decoder, self.loader, "cpu", PAD)
        self.assertAlmostEqual(result["perplexity"], math.exp(result["loss"]), places=5)
        self.assertLess(result["loss"], 3.0 + math.log(V))  # the extra 3.0 is not in it
        self.assertFalse(self.decoder.training)

    def test_changes_no_weights(self):
        before = [p.clone() for p in self.decoder.parameters()]
        evaluate_loss(None, self.decoder, self.loader, "cpu", PAD)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, self.decoder.parameters())))


class OverfitTest(unittest.TestCase):
    def test_lstm_memorizes_a_tiny_set(self):
        """The classic sanity check: a real decoder must drive the loss towards zero on 4 captions it sees
        again and again. If it cannot, the loop (shifting, padding, gradients) is broken."""
        torch.manual_seed(0)
        decoder = LSTMDecoder(feature_dim=D, vocab_size=V, embed_dim=16, hidden_dim=32, dropout=0.0)
        optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-2)
        loader = [make_batch([3, 5, 4, 2], seed=3)]
        start = evaluate_loss(None, decoder, loader, "cpu", PAD)["loss"]
        for _ in range(200):
            train_one_epoch(None, decoder, loader, optimizer, "cpu", PAD, grad_clip=5.0)
        end = evaluate_loss(None, decoder, loader, "cpu", PAD)["loss"]
        self.assertGreater(start, 2.0)
        self.assertLess(end, 0.05)


if __name__ == "__main__":
    unittest.main()
