"""Vocabulary building, encoding/decoding and save/load; no downloads."""
from pathlib import Path
import tempfile
import unittest

import torch

from src.data.vocabulary import SPECIALS, UNK, Vocabulary


class VocabularyTests(unittest.TestCase):
    def setUp(self):
        captions = ["a red bird", "a small red bird", "a bird with a black crown"]
        # counts: a=4, bird=3, red=2, small/with/black/crown=1
        self.vocab = Vocabulary.build(captions, min_freq=2)

    def test_specials_come_first_with_pad_zero(self):
        self.assertEqual(tuple(self.vocab.itos[:4]), SPECIALS)
        self.assertEqual(SPECIALS, ("<pad>", "<sos>", "<eos>", "<unk>"))
        self.assertEqual(self.vocab.pad_id, 0)

    def test_min_freq_and_frequency_order(self):
        self.assertEqual(self.vocab.itos[4:], ["a", "bird", "red"])
        self.assertEqual(len(self.vocab), 7)
        self.assertEqual(self.vocab.vocab_size, 7)

    def test_encode_wraps_and_maps_unknown(self):
        ids = self.vocab.encode("a small red bird")
        self.assertEqual(ids[0], self.vocab.sos_id)
        self.assertEqual(ids[-1], self.vocab.eos_id)
        self.assertEqual(self.vocab.itos[ids[2]], UNK)

    def test_decode_round_trip_stops_at_eos_and_skips_pad(self):
        ids = self.vocab.encode("a red bird") + [self.vocab.pad_id] * 3
        self.assertEqual(self.vocab.decode(ids), "a red bird")
        self.assertEqual(self.vocab.decode(torch.tensor(ids)), "a red bird")
        self.assertEqual(self.vocab.decode([self.vocab.stoi["a"], self.vocab.eos_id, self.vocab.stoi["bird"]]), "a")

    def test_save_load_keeps_ids(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vocab.json"
            self.vocab.save(path)
            loaded = Vocabulary.load(path)
        self.assertEqual(loaded.itos, self.vocab.itos)
        self.assertEqual(loaded.encode("a red bird"), self.vocab.encode("a red bird"))

    def test_build_is_deterministic(self):
        captions = ["b a", "a b", "c c"]
        self.assertEqual(Vocabulary.build(captions, 1).itos, Vocabulary.build(list(reversed(captions)), 1).itos)


if __name__ == "__main__":
    unittest.main()
