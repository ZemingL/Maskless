"""Standalone checks for the BGR loader and packed integer contour dilation."""
from io import BytesIO
import unittest

import numpy as np
from PIL import Image

from bench import read_frame
from metrics import _dilate, _pack


class NativeMetrics(unittest.TestCase):
    def test_bgr_channels(self):
        # Distinct red and blue, plus an asymmetric shape, expose channel
        # swaps and row/column transposition independently of JPEG losses.
        rgb = np.arange(2 * 5 * 3, dtype=np.uint8).reshape(2, 5, 3)
        file = BytesIO()
        Image.fromarray(rgb).save(file, format="PNG")
        frame = read_frame(file)
        self.assertTrue(frame.flags.c_contiguous)
        np.testing.assert_array_equal(frame, rgb[:, :, ::-1])

    def test_dilation_matches_euclidean_tolerance(self):
        for width in (1, 7, 8, 9, 16, 21, 45):
            mask = np.zeros((23, width), bool)
            mask[0, 0] = mask[5, -1] = mask[-1, width // 2] = True
            y, x = np.indices(mask.shape)
            distance = np.minimum.reduce([(y-i)**2 + (x-j)**2 for i, j in np.argwhere(mask)])
            for radius in (1, 2, 5, 8, 13):
                stride = (width + radius + 7) // 8 * 8
                real_pixels = _pack(np.ones_like(mask), stride)
                expanded = _dilate(_pack(mask, stride), stride, radius)
                expected = _pack(distance <= radius**2, stride)
                self.assertEqual(expanded & real_pixels, expected, (width, radius))
