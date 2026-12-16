"""Synthetic coverage for the colorization decoder using the EfficientNet-B0 channel/stride layout."""
import math
import unittest

import torch

from src.models.colorization_decoder import ColorizationDecoder

CHANNELS = [16, 24, 40, 112, 1280]
STRIDES = [2, 4, 8, 16, 32]


def make_features(batch=2, size=(224, 224), channels=CHANNELS, strides=STRIDES):
    return [torch.randn(batch, c, math.ceil(size[0] / s), math.ceil(size[1] / s))
            for c, s in zip(channels, strides)]


class ColorizationDecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def make_decoder(self, seed=0, **kwargs):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return ColorizationDecoder(CHANNELS, STRIDES, **kwargs)

    def test_defaults_and_parameter_count(self):
        decoder = self.make_decoder()
        count = sum(p.numel() for p in decoder.parameters())
        self.assertGreater(count, 100_000)
        self.assertLess(count, 6_000_000)

    def test_output_shape_range_and_dtype(self):
        decoder = self.make_decoder().eval()
        for size in [(224, 224), (200, 200), (200, 168), (33, 47)]:
            with self.subTest(size=size), torch.no_grad():
                output = decoder(make_features(size=size), size)
            self.assertEqual(output.shape, (2, 3, *size))
            self.assertEqual(output.dtype, torch.float32)
            self.assertTrue(torch.isfinite(output).all())
            self.assertGreaterEqual(output.min().item(), 0.0)
            self.assertLessEqual(output.max().item(), 1.0)

    def test_output_size_can_differ_from_feature_resolution(self):
        decoder = self.make_decoder().eval()
        with torch.no_grad():
            output = decoder(make_features(size=(64, 64)), (96, 80))
        self.assertEqual(output.shape, (2, 3, 96, 80))

    def test_custom_out_channels(self):
        decoder = self.make_decoder(out_channels=2).eval()
        with torch.no_grad():
            self.assertEqual(decoder(make_features(), (224, 224)).shape, (2, 2, 224, 224))

    def test_gradients_reach_every_parameter_and_every_feature(self):
        decoder = self.make_decoder().train()
        features = [f.requires_grad_() for f in make_features(size=(64, 64))]
        decoder(features, (64, 64)).sum().backward()
        for name, parameter in decoder.named_parameters():
            with self.subTest(parameter=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
        for i, feature in enumerate(features):
            with self.subTest(feature=i):
                self.assertIsNotNone(feature.grad)
                self.assertGreater(feature.grad.abs().sum().item(), 0.0)

    def test_every_skip_feature_changes_the_output(self):
        decoder = self.make_decoder().eval()
        features = make_features(size=(64, 64))
        with torch.no_grad():
            baseline = decoder(features, (64, 64))
            for i in range(len(features)):
                changed = [f.clone() for f in features]
                changed[i] = torch.randn_like(changed[i])
                with self.subTest(feature=i):
                    self.assertGreater((decoder(changed, (64, 64)) - baseline).abs().max().item(), 1e-6)

    def test_train_and_eval_modes_differ_and_eval_is_stable(self):
        decoder = self.make_decoder()
        features = make_features(size=(64, 64))
        decoder.train()
        with torch.no_grad():
            train_output = decoder(features, (64, 64))
        decoder.eval()
        with torch.no_grad():
            first = decoder(features, (64, 64))
            second = decoder(features, (64, 64))
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertGreater((train_output - first).abs().max().item(), 1e-6)

    def test_eval_is_independent_of_batch_composition(self):
        decoder = self.make_decoder().eval()
        features = make_features(batch=3, size=(64, 64))
        with torch.no_grad():
            batched = decoder(features, (64, 64))
            single = decoder([f[:1] for f in features], (64, 64))
        torch.testing.assert_close(batched[:1], single, rtol=1e-4, atol=1e-5)

    def test_deterministic_under_seed(self):
        features = make_features(size=(64, 64))
        outputs = []
        for _ in range(2):
            decoder = self.make_decoder(seed=5).eval()
            with torch.no_grad():
                outputs.append(decoder(features, (64, 64)))
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)

    def test_two_map_minimal_configuration(self):
        decoder = ColorizationDecoder([8, 32], [2, 4], decoder_channels=[16], final_channels=4).eval()
        features = make_features(size=(20, 20), channels=[8, 32], strides=[2, 4])
        with torch.no_grad():
            output = decoder(features, (20, 20))
        self.assertEqual(output.shape, (2, 3, 20, 20))

    def test_three_map_configuration(self):
        decoder = ColorizationDecoder([4, 8, 16], [2, 4, 8], decoder_channels=[8, 6]).eval()
        features = make_features(size=(30, 30), channels=[4, 8, 16], strides=[2, 4, 8])
        with torch.no_grad():
            self.assertEqual(decoder(features, (30, 30)).shape, (2, 3, 30, 30))

    def test_batch_of_one_works_in_eval_mode(self):
        decoder = self.make_decoder().eval()
        with torch.no_grad():
            self.assertEqual(decoder(make_features(batch=1, size=(64, 64)), (64, 64)).shape, (1, 3, 64, 64))

    def test_constructor_validation(self):
        invalid = {
            "empty": dict(encoder_channels=[], strides=[]),
            "single map": dict(encoder_channels=[8], strides=[2], decoder_channels=[]),
            "length mismatch": dict(encoder_channels=[8, 16], strides=[2]),
            "non-positive channel": dict(encoder_channels=[8, 0], strides=[2, 4], decoder_channels=[4]),
            "non-int channel": dict(encoder_channels=[8, 1.5], strides=[2, 4], decoder_channels=[4]),
            "bool channel": dict(encoder_channels=[8, True], strides=[2, 4], decoder_channels=[4]),
            "non-positive stride": dict(encoder_channels=[8, 16], strides=[2, -4], decoder_channels=[4]),
            "unordered strides": dict(encoder_channels=[8, 16], strides=[4, 2], decoder_channels=[4]),
            "decoder channel count": dict(encoder_channels=[8, 16], strides=[2, 4], decoder_channels=[4, 4]),
            "non-positive decoder channel": dict(encoder_channels=[8, 16], strides=[2, 4], decoder_channels=[0]),
            "final channels": dict(encoder_channels=[8, 16], strides=[2, 4], decoder_channels=[4], final_channels=0),
            "out channels": dict(encoder_channels=[8, 16], strides=[2, 4], decoder_channels=[4], out_channels=0),
        }
        for name, kwargs in invalid.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                ColorizationDecoder(**kwargs)

    def test_forward_validation(self):
        decoder = self.make_decoder().eval()
        features = make_features(batch=2, size=(64, 64))
        wrong_channels = [f.clone() for f in features]
        wrong_channels[1] = torch.randn(2, 25, *features[1].shape[2:])
        wrong_batch = list(features)
        wrong_batch[2] = features[2][:1]
        cases = {
            "too few maps": (features[:-1], (64, 64)),
            "too many maps": (features + features[:1], (64, 64)),
            "wrong channels": (wrong_channels, (64, 64)),
            "batch mismatch": (wrong_batch, (64, 64)),
            "not 4d": ([f[0] for f in features], (64, 64)),
            "zero size": (features, (0, 64)),
            "negative size": (features, (64, -1)),
            "float size": (features, (64.0, 64)),
            "wrong arity": (features, (64, 64, 3)),
            "scalar size": (features, 64),
        }
        for name, (inputs, size) in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                decoder(inputs, size)

    def test_runs_on_available_accelerator(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            self.skipTest("no accelerator available")
        decoder = self.make_decoder().to(device).eval()
        features = [f.to(device) for f in make_features(size=(64, 64))]
        with torch.no_grad():
            output = decoder(features, (64, 64))
        self.assertEqual(output.device.type, device.type)
        self.assertEqual(output.shape, (2, 3, 64, 64))


if __name__ == "__main__":
    unittest.main()
