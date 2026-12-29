"""Synthetic parity, causality and source checks for the preprint tracker."""

import hashlib
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

import refine
import refine_readable

ROOT = Path(__file__).resolve().parents[1]


class RefineTests(unittest.TestCase):
    def test_frozen_source(self):
        source = (ROOT / "refine.py").read_bytes()
        records = (ROOT / "paper/freeze.sha256").read_text().splitlines()
        digests = {name: digest for digest, name in map(str.split, records)}
        self.assertEqual(len(source), 1829)
        self.assertEqual(hashlib.sha256(source).hexdigest(), digests["refine.py"])

    def test_source_qr(self):
        try:
            import zxingcpp
        except ImportError:
            self.skipTest("install film/requirements.txt for independent QR decoding")
        with Image.open(ROOT / "paper/figures/refine.png") as image:
            qr = zxingcpp.read_barcode(image)
        self.assertIsNotNone(qr)
        self.assertEqual(qr.bytes, (ROOT / "refine.py").read_bytes())

    def test_equivalence_and_causality(self):
        rng = np.random.default_rng(1903)
        for count, shape in ((1, (87, 145)), (3, (103, 221)), (6, (134, 118))):
            with self.subTest(count=count, shape=shape):
                initial = np.zeros(shape, np.uint8)
                frame = rng.integers(0, 64, (*shape, 3), dtype=np.uint8)
                for i in range(count):
                    patch = np.s_[8:62, i * 16 + 4 : i * 16 + 16]
                    initial[patch] = i + 1
                    frame[patch] = rng.integers(110, 255, 3)
                frames = [np.roll(frame, (i, 2 * i), axis=(0, 1)) for i in range(5)]
                frames[2][18:39, 7:37] = 40  # temporary occlusion

                def stream(history, sequence):
                    for index, image in enumerate(sequence):
                        history.append(index)
                        yield image

                seen, expanded_seen = [], []
                compact = refine.track(stream(seen, frames), initial.copy())
                expanded = refine_readable.track(
                    stream(expanded_seen, frames), initial.copy()
                )
                self.assertEqual(seen, [])
                self.assertEqual(expanded_seen, [])
                for index in range(1, len(frames)):
                    got, expected = next(compact), next(expanded)
                    self.assertEqual(seen, list(range(index + 1)))
                    self.assertEqual(expanded_seen, seen)
                    np.testing.assert_array_equal(got, expected, strict=True)
                    self.assertEqual(got.shape, shape)
                    self.assertEqual(got.dtype, np.uint8)
                    self.assertTrue(0 < got.max() <= count)
                self.assertRaises(StopIteration, next, compact)
                self.assertRaises(StopIteration, next, expanded)

    def test_single_frame_and_uniform_background(self):
        initial = np.zeros((55, 91), dtype=np.uint8)
        blank = np.full((*initial.shape, 3), 70, dtype=np.uint8)
        for tracker in (refine.track, refine_readable.track):
            self.assertEqual(list(tracker(iter([blank]), initial)), [])
            masks = list(tracker(iter([blank, blank]), initial))
            self.assertEqual(len(masks), 1)
            np.testing.assert_array_equal(masks[0], initial, strict=True)
