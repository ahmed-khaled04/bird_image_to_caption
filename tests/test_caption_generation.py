"""Caption generation helpers on a tiny decoder; no data or trained weights needed."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.vocabulary import Vocabulary
from src.models.caption_encoder import FrozenCaptionEncoder
from src.models.factory import build_classifier, build_decoder
from src.evaluation.captioning import caption_scores
from src.training.generation import (CAPTION_METRICS, caption_image, generate_captions, make_caption_score_fn,
                                     sample_captions)

V, D, N = 20, 8, 4


class FakeReferences(Dataset):
    """Like CaptionReferenceDataset, but the 'images' are already region features (encoder=None)."""

    def __init__(self, count):
        self.features = torch.randn(count, N, D, generator=torch.Generator().manual_seed(0))
        self.references = [[f"reference {i} a", f"reference {i} b"] for i in range(count)]

    def __len__(self):
        return len(self.features)

    def __getitem__(self, index):
        return self.features[index], index


class GenerationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.vocab = Vocabulary([f"w{i}" for i in range(V - 4)])
        self.decoder = build_decoder("lstm", feature_dim=D, vocab_size=V, embed_dim=16, hidden_dim=32)
        self.loader = DataLoader(FakeReferences(7), batch_size=3)

    def test_one_caption_per_image_in_order(self):
        result = generate_captions(None, self.decoder, self.loader, self.vocab, "cpu", max_len=6)
        self.assertEqual(result["indices"], list(range(7)))
        self.assertEqual(result["references"][4], ["reference 4 a", "reference 4 b"])
        self.assertEqual(len(result["hypotheses"]), 7)
        for caption in result["hypotheses"]:
            self.assertIsInstance(caption, str)
            self.assertLessEqual(len(caption.split()), 6)
            self.assertNotIn("<", caption)                          # no <sos>, <eos> or <pad> in the text
        self.assertFalse(self.decoder.training)

    def test_matches_the_decoder_directly(self):
        result = generate_captions(None, self.decoder, self.loader, self.vocab, "cpu", max_len=6, beam_size=2)
        ids = self.decoder.generate(self.loader.dataset.features, max_len=6, beam_size=2)
        self.assertEqual(result["hypotheses"], [self.vocab.decode(row) for row in ids.tolist()])

    def test_limit_and_samples(self):
        self.assertEqual(len(generate_captions(None, self.decoder, self.loader, self.vocab, "cpu", limit=4)["indices"]), 4)
        samples = sample_captions(None, self.decoder, self.loader, self.vocab, "cpu", n=2, max_len=5)
        self.assertEqual([reference for _, reference in samples], ["reference 0 a", "reference 1 a"])

    def test_score_fn_scores_the_generated_captions(self):
        score_fn = make_caption_score_fn(None, self.loader, self.vocab, "cpu", max_len=6, limit=5)
        scores = score_fn(self.decoder)
        self.assertEqual(tuple(scores), CAPTION_METRICS)
        result = generate_captions(None, self.decoder, self.loader, self.vocab, "cpu", max_len=6, limit=5)
        self.assertEqual(scores, caption_scores(result["hypotheses"], result["references"]))

    def test_caption_one_image_file(self):
        encoder = FrozenCaptionEncoder(build_classifier("scratch", num_classes=5, widths=[4, D]).encoder)
        pixels = np.random.default_rng(0).integers(0, 255, (40, 50), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bird.png"
            Image.fromarray(pixels, mode="L").save(path)           # grayscale on purpose: must become RGB
            caption = caption_image(path, encoder, self.decoder, self.vocab, image_size=32, max_len=5)
        self.assertIsInstance(caption, str)
        self.assertLessEqual(len(caption.split()), 5)


if __name__ == "__main__":
    unittest.main()
