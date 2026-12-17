"""fit_caption, the optimizer and scheduler builders, and caption checkpoints, on tiny decoders and fake batches."""
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.data.vocabulary import Vocabulary
from src.models.factory import build_decoder
from src.training import checkpoints
from src.training.caption_checkpoints import load_caption_checkpoint, save_caption_checkpoint
from src.training.caption_trainer import build_optimizer, build_scheduler, evaluate_loss, fit_caption
from tests.test_caption_trainer import PAD, V, D, DummyDecoder, make_batch


def tiny_decoder(name="lstm", **kwargs):
    torch.manual_seed(0)
    return build_decoder(name, feature_dim=D, vocab_size=V, embed_dim=16, hidden_dim=32, dropout=0.0, **kwargs)


class FitCaptionTests(unittest.TestCase):
    def setUp(self):
        self.loaders = {"train": [make_batch([3, 5, 4, 2], seed=3)], "validation": [make_batch([4, 3], seed=4)]}

    def fit(self, decoder, epochs=3, **kwargs):
        optimizer = torch.optim.Adam(decoder.parameters(), lr=1e-2)
        return fit_caption(None, decoder, self.loaders, optimizer, "cpu", epochs, PAD, **kwargs)

    def test_history_has_one_row_per_epoch(self):
        result = self.fit(tiny_decoder(), epochs=3)
        self.assertEqual([row["epoch"] for row in result["history"]], [1, 2, 3])
        for key in ["train_loss", "train_cross_entropy", "val_loss", "val_perplexity", "lr", "seconds"]:
            self.assertIn(key, result["history"][0])

    def test_keeps_the_best_epoch_by_validation_loss(self):
        decoder = tiny_decoder()
        result = self.fit(decoder, epochs=6)
        losses = [row["val_loss"] for row in result["history"]]
        self.assertEqual(result["best_epoch"], losses.index(min(losses)) + 1)
        # the decoder ends with the best epoch's weights, not the last epoch's
        self.assertAlmostEqual(evaluate_loss(None, decoder, self.loaders["validation"], "cpu", PAD)["loss"],
                               min(losses), places=5)

    def test_score_fn_can_pick_the_best_epoch(self):
        scores = iter([0.1, 0.5, 0.3])
        result = self.fit(tiny_decoder(), epochs=3, score_fn=lambda decoder: {"bleu4": next(scores)}, metric="bleu4")
        self.assertEqual(result["best_epoch"], 2)                     # highest, not lowest
        self.assertEqual([row["bleu4"] for row in result["history"]], [0.1, 0.5, 0.3])

    def test_score_ties_go_to_the_lower_validation_loss(self):
        """CIDEr stuck at 0 in the first epochs must not freeze the best epoch at 1 (or trigger early stopping)."""
        with patch("src.training.caption_trainer.evaluate_loss",
                   side_effect=[{"loss": 3.0, "perplexity": 20.1}, {"loss": 2.5, "perplexity": 12.2},
                                {"loss": 2.8, "perplexity": 16.4}, {"loss": 2.4, "perplexity": 11.0}]):
            result = self.fit(tiny_decoder(), epochs=4, score_fn=lambda decoder: {"cider": 0.0}, metric="cider",
                              early_stopping=2)
        self.assertEqual(result["best_epoch"], 4)
        self.assertFalse(result["stopped_early"])

    def test_a_score_metric_needs_a_score_fn(self):
        with self.assertRaises(ValueError):
            self.fit(tiny_decoder(), metric="bleu4")

    def test_early_stopping(self):
        scores = iter([0.5, 0.4, 0.3, 0.2, 0.1])
        result = self.fit(tiny_decoder(), epochs=5, score_fn=lambda decoder: {"bleu4": next(scores)},
                          metric="bleu4", early_stopping=2)
        self.assertEqual(len(result["history"]), 3)
        self.assertTrue(result["stopped_early"])

    def test_interrupt_keeps_the_finished_epochs(self):
        calls = iter([{"bleu4": 0.2}, KeyboardInterrupt])

        def score_fn(decoder):
            value = next(calls)
            if value is KeyboardInterrupt:
                raise KeyboardInterrupt
            return value
        result = self.fit(tiny_decoder(), epochs=5, score_fn=score_fn, metric="bleu4")
        self.assertEqual(len(result["history"]), 1)
        self.assertTrue(result["stopped_early"])

    def test_plateau_scheduler_gets_the_validation_loss(self):
        decoder = DummyDecoder()
        optimizer = torch.optim.SGD(decoder.parameters(), lr=0.0)      # validation loss never improves
        for group in optimizer.param_groups:
            group["lr"] = 1.0
            group["initial_lr"] = 1.0
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=0)
        with patch("src.training.caption_trainer.train_one_epoch", return_value={"loss": 1.0, "cross_entropy": 1.0}):
            result = fit_caption(None, decoder, self.loaders, optimizer, "cpu", 3, PAD, scheduler=scheduler)
        self.assertEqual([row["lr"] for row in result["history"]], [1.0, 1.0, 0.5])

    def test_tracker_gets_every_row(self):
        rows = []
        tracker = type("Tracker", (), {"log_epoch": lambda self, row: rows.append(row)})()
        self.fit(tiny_decoder(), epochs=2, tracker=tracker)
        self.assertEqual([row["epoch"] for row in rows], [1, 2])


class BuildersTests(unittest.TestCase):
    def test_optimizer_trains_only_trainable_weights(self):
        decoder = tiny_decoder()
        decoder.embedding.weight.requires_grad_(False)
        optimizer = build_optimizer(decoder, {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 0.01})
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        trained = {id(p) for group in optimizer.param_groups for p in group["params"]}
        self.assertNotIn(id(decoder.embedding.weight), trained)

    def test_unknown_names_are_refused(self):
        decoder = tiny_decoder()
        with self.assertRaises(ValueError):
            build_optimizer(decoder, {"optimizer": "lion", "lr": 1e-3})
        with self.assertRaises(ValueError):
            build_scheduler(build_optimizer(decoder, {"lr": 1e-3}), {"scheduler": "step"}, 10)

    def test_warmup_rises_then_decays(self):
        optimizer = build_optimizer(tiny_decoder(), {"lr": 1.0})
        scheduler, per_step = build_scheduler(optimizer, {"scheduler": "warmup", "warmup_steps": 4}, 100)
        self.assertTrue(per_step)
        rates = []
        for _ in range(16):
            rates.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        self.assertEqual(rates[:4], [0.25, 0.5, 0.75, 1.0])          # linear warmup to the peak
        self.assertAlmostEqual(rates[15], math.sqrt(4 / 16))          # then 1/sqrt(step)

    def test_none_means_no_scheduler(self):
        self.assertEqual(build_scheduler(build_optimizer(tiny_decoder(), {"lr": 1e-3}), {}, 10), (None, False))


class CaptionCheckpointTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.models = Path(temporary.name).resolve() / "models"
        directory_patch = patch.object(checkpoints, "MODELS_DIR", self.models)
        directory_patch.start()
        self.addCleanup(directory_patch.stop)
        self.vocab = Vocabulary([f"w{i}" for i in range(V - 4)])

    def save(self, decoder, **kwargs):
        return save_caption_checkpoint(decoder, self.vocab, {"name": "test", "training": {"lr": 1e-3}},
                                       epoch=3, metric_name="val_loss", metric_value=2.5,
                                       history=[{"epoch": 1, "val_loss": 3.0}],
                                       encoder_config={"encoder": "efficientnet_b0", "encoder_checkpoint": "x.pth"},
                                       **kwargs)

    def test_round_trip_for_every_rnn_decoder(self):
        features, tokens, _ = make_batch([3, 4])
        for name in ["lstm", "gru", "lstm_attention", "gru_attention"]:
            with self.subTest(name):
                decoder = tiny_decoder(name).eval()
                path = self.save(decoder)
                self.assertTrue(path.name.startswith(f"caption_{name}_test_"))
                loaded, vocab, metadata = load_caption_checkpoint(path)
                torch.testing.assert_close(loaded(features, tokens), decoder(features, tokens))
                self.assertEqual(vocab.itos, self.vocab.itos)
                self.assertEqual(metadata["epoch"], 3)
                self.assertEqual(metadata["encoder"]["encoder"], "efficientnet_b0")
                self.assertEqual(metadata["history"], [{"epoch": 1, "val_loss": 3.0}])
                self.assertFalse(loaded.training)

    def test_saves_the_given_best_state(self):
        decoder = tiny_decoder()
        best = {name: torch.zeros_like(tensor) for name, tensor in decoder.state_dict().items()}
        loaded, _, _ = load_caption_checkpoint(self.save(decoder, state_dict=best))
        self.assertTrue(all(torch.count_nonzero(t) == 0 for t in loaded.state_dict().values()))

    def test_refuses_non_finite_metrics_and_plain_modules(self):
        with self.assertRaises(ValueError):
            save_caption_checkpoint(tiny_decoder(), self.vocab, {}, epoch=1, metric_name="val_loss",
                                    metric_value=float("nan"))
        with self.assertRaises(ValueError):
            save_caption_checkpoint(DummyDecoder(), self.vocab, {}, epoch=1, metric_name="val_loss", metric_value=1.0)

    def test_refuses_to_load_a_classifier_checkpoint(self):
        self.models.mkdir(parents=True)
        path = self.models / "classifier.pth"
        torch.save({"run": {"encoder": "scratch"}, "state_dict": {}}, path)
        with self.assertRaisesRegex(ValueError, "not a caption decoder checkpoint"):
            load_caption_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
