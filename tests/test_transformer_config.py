"""The Transformer as a configured decoder: factory, configs/transformer.yaml, a full training run, checkpoints."""
from pathlib import Path
import unittest

import torch
import yaml

from src.captioning import run_caption_training
from src.models.factory import DECODERS, build_decoder
from src.models.transformer_decoder import TransformerCaptionDecoder
from src.training.caption_checkpoints import load_caption_checkpoint
from tests.test_captioning_run import RunCaptionTrainingTests

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def load(name):
    return yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())


class TransformerFactoryTests(unittest.TestCase):
    def test_factory_builds_it_by_name(self):
        self.assertIs(DECODERS["transformer"], TransformerCaptionDecoder)
        decoder = build_decoder("transformer", feature_dim=12, vocab_size=30, d_model=16, num_heads=4,
                                num_layers=1, ff_dim=32, num_regions=4)
        self.assertIsInstance(decoder, TransformerCaptionDecoder)
        config = dict(decoder.checkpoint_config)
        rebuilt = build_decoder(config.pop("decoder"), **config)
        rebuilt.load_state_dict(decoder.state_dict())          # same layers and shapes, or this raises

    def test_config_builds_a_model_about_the_lstms_size(self):
        config = load("transformer")
        self.assertEqual(config["decoder"], "transformer")
        decoder = build_decoder("transformer", feature_dim=1280, vocab_size=1124, **config["decoder_args"])
        lstm = build_decoder("lstm", feature_dim=1280, vocab_size=1124, **load("lstm")["decoder_args"])
        weights = sum(p.numel() for p in decoder.parameters())
        lstm_weights = sum(p.numel() for p in lstm.parameters())
        self.assertLess(weights, 2 * lstm_weights)              # the comparison is about the architecture
        features = torch.randn(2, 49, 1280)
        self.assertEqual(tuple(decoder.eval()(features, torch.ones(2, 5, dtype=torch.long)).shape), (2, 5, 1124))

    def test_config_shares_everything_but_the_decoder_settings_with_lstm(self):
        transformer, lstm = load("transformer"), load("lstm")
        for key in ["task", "encoder", "encoder_checkpoint", "data", "generation"]:
            self.assertEqual(transformer[key], lstm[key], key)
        for key in ["epochs", "score_captions", "metric", "seed"]:
            self.assertEqual(transformer["training"][key], lstm["training"][key], key)
        self.assertEqual((transformer["training"]["scheduler"], transformer["training"]["label_smoothing"]),
                         ("warmup", 0.1))
        self.assertGreater(transformer["training"]["early_stopping"], lstm["training"]["early_stopping"])


class TransformerTrainingRunTests(RunCaptionTrainingTests):
    """The whole training run (commits 7-9) with the Transformer, on the tiny dataset of test_captioning_run."""

    def setUp(self):
        super().setUp()
        # the tiny scratch encoder gives an 8 x 8 grid of 8-number regions for 32 x 32 images
        self.config.update(decoder="transformer", decoder_args={
            "d_model": 16, "num_heads": 4, "num_layers": 1, "ff_dim": 32, "dropout": 0.0, "num_regions": 64})
        self.config["training"].update(optimizer="adamw", scheduler="warmup", warmup_steps=2, label_smoothing=0.1)

    def test_checkpoint_rebuilds_a_transformer_that_generates(self):
        result = run_caption_training(self.config, device="cpu", samples=2)
        decoder, vocab, metadata = load_caption_checkpoint(result["checkpoint_path"])
        self.assertIsInstance(decoder, TransformerCaptionDecoder)
        self.assertEqual(metadata["decoder_config"]["decoder"], "transformer")
        features = torch.randn(2, 64, 8)
        torch.testing.assert_close(decoder.generate(features, max_len=6, beam_size=2),
                                   decoder.generate(features, max_len=6, beam_size=2))
        self.assertTrue(all(row["lr"] > 0 for row in result["history"]))


if __name__ == "__main__":
    unittest.main()
