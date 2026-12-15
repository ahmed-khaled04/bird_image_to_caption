"""Unit tests for batched grayscale input preparation."""
import unittest

import torch

from src.data.transforms import prepare_colorization_input


class ColorizationPreprocessingTests(unittest.TestCase):
    def test_replicates_each_grayscale_value_across_channels(self):
        grayscale = torch.linspace(0, 1, 30).reshape(2, 1, 3, 5).transpose(-1, -2)
        prepared = prepare_colorization_input(grayscale)

        self.assertEqual(prepared.shape, (2, 3, 5, 3))
        parameters = [(0.485, 0.229), (0.456, 0.224), (0.406, 0.225)]
        for channel, (mean, std) in zip(prepared.unbind(dim=1), parameters):
            torch.testing.assert_close(channel * std + mean, grayscale[:, 0])

    def test_applies_imagenet_normalization(self):
        grayscale = torch.tensor([[[[0.0, 0.5, 1.0]]]], dtype=torch.float64)
        expected = torch.tensor(
            [[[[-2.117904, 0.065502, 2.248908]],
              [[-2.035714, 0.196429, 2.428571]],
              [[-1.804444, 0.417778, 2.640000]]]],
            dtype=torch.float64,
        )
        torch.testing.assert_close(prepare_colorization_input(grayscale), expected, atol=1e-6, rtol=0)

    def test_preserves_device_and_floating_point_dtype(self):
        devices = {"cpu": (torch.float16, torch.bfloat16, torch.float32, torch.float64)}
        if torch.backends.mps.is_available():
            devices["mps"] = (torch.float16, torch.float32)
        if torch.cuda.is_available():
            devices["cuda"] = (torch.float16, torch.float32, torch.float64)

        for device, dtypes in devices.items():
            for dtype in dtypes:
                with self.subTest(device=device, dtype=dtype):
                    grayscale = torch.full((1, 1, 2, 3), 0.5, device=device, dtype=dtype)
                    prepared = prepare_colorization_input(grayscale)
                    self.assertEqual(prepared.device, grayscale.device)
                    self.assertEqual(prepared.dtype, dtype)
                    reference = prepare_colorization_input(grayscale.cpu())
                    torch.testing.assert_close(prepared.cpu(), reference)

    def test_rejects_invalid_dimensions_and_channel_counts(self):
        for shape in ((1, 3, 4), (1, 1, 3, 4, 1), (2, 0, 3, 4), (2, 3, 3, 4)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "shape"):
                    prepare_colorization_input(torch.zeros(shape))

    def test_rejects_integer_pixels(self):
        with self.assertRaisesRegex(TypeError, "floating-point"):
            prepare_colorization_input(torch.zeros(2, 1, 3, 4, dtype=torch.uint8))

    def test_output_can_be_changed_without_touching_original_input(self):
        grayscale = torch.full((2, 1, 3, 5), 0.5)
        prepared = prepare_colorization_input(grayscale)
        prepared.zero_()
        torch.testing.assert_close(grayscale, torch.full_like(grayscale, 0.5), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
