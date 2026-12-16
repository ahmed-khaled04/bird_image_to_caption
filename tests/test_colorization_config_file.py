"""COL-13 coverage for the shipped configs/colorization.yaml."""

from pathlib import Path
import unittest
from unittest.mock import patch

import yaml

from src import colorization_config
from src.colorization_config import DEFAULTS, resolve_settings

CONFIG = Path(__file__).resolve().parent.parent / "configs" / "colorization.yaml"
EXPECTED = {
    "device": "auto",
    "seed": 42,
    "num_workers": 2,
    "epochs": 30,
    "batch_size": 32,
    "image_size": 224,
    "augment": True,
    "loss": "l1",
    "optimizer": "adamw",
    "lr": 0.001,
    "weight_decay": 0.0001,
    "scheduler": "reduce_on_plateau",
    "factor": 0.5,
    "patience": 3,
    "freeze": True,
}


class ColorizationConfigFileTests(unittest.TestCase):
    def test_file_parses_to_a_flat_mapping(self):
        values = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        self.assertIsInstance(values, dict)
        self.assertTrue(values)

    def test_every_key_is_an_allowed_setting(self):
        values = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(set(values) - set(DEFAULTS), set())

    def test_file_resolves_to_validated_settings(self):
        settings = resolve_settings(CONFIG)
        for key, value in EXPECTED.items():
            self.assertEqual(settings[key], value, key)
        self.assertEqual(settings.keys(), DEFAULTS.keys())
        self.assertIsNone(settings["limit"])
        self.assertIsNone(settings["encoder_lr"])
        self.assertNotEqual(settings["checkpoint_dir"], settings["log_dir"])

    def test_cli_overrides_take_precedence_over_the_file(self):
        settings = resolve_settings(CONFIG, {"epochs": 2, "batch_size": 4, "device": "cpu", "num_workers": 0})
        self.assertEqual(
            (settings["epochs"], settings["batch_size"], settings["device"], settings["num_workers"]),
            (2, 4, "cpu", 0),
        )
        self.assertEqual(settings["lr"], 0.001)
        self.assertEqual(settings["loss"], "l1")

    def test_default_config_path_picks_up_the_file(self):
        self.assertEqual(colorization_config.DEFAULT_CONFIG.resolve(), CONFIG)
        settings = resolve_settings()
        self.assertEqual(settings["epochs"], 30)
        self.assertEqual(settings["num_workers"], 2)

    def test_defaults_apply_without_the_file(self):
        with patch.object(colorization_config, "DEFAULT_CONFIG", CONFIG.with_name("missing.yaml")):
            settings = resolve_settings()
        self.assertEqual(settings["epochs"], DEFAULTS["epochs"])
        self.assertEqual(settings["num_workers"], DEFAULTS["num_workers"])


if __name__ == "__main__":
    unittest.main()
