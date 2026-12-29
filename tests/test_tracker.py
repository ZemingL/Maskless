"""Byte accounting, causal input contract, and expanded/compact equivalence."""
from pathlib import Path
import hashlib
import unittest
from importlib.util import find_spec
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


class Tracker(unittest.TestCase):
    def test_frozen_sources(self):
        for name in ['freeze.sha256', 'followup.sha256']:
            for line in (ROOT/name).read_text().splitlines():
                digest, filename = line.split()
                self.assertEqual(hashlib.sha256((ROOT/filename).read_bytes()).hexdigest(), digest)

    @unittest.skipUnless(find_spec("cv2"), "optional legacy DIS test")
    def test_equivalence(self):
        import cv2
        import motion
        import readable
        cv2.setNumThreads(1)
        rng = np.random.default_rng(801)
        frame = rng.integers(0, 256, (97, 171, 3), dtype='B')
        for count in (1, 3, 6):
            labels = np.zeros(frame.shape[:2], 'B')
            for i in range(count):
                labels[8+i*9:28+i*9, 6+i*24:21+i*24] = i+1
            images = [np.roll(frame, (i, 2*i), (0, 1)) for i in range(6)]
            copies = list(readable.track(iter(images), labels.copy()))
            consumed = []
            def stream():
                for i, image in enumerate(images):
                    consumed.append(i)
                    yield image
            program = motion.track(stream(), labels.copy())
            for i, expected in enumerate(copies, 1):
                predicted = next(program)
                self.assertEqual(len(consumed), i+1)
                self.assertEqual(predicted.dtype, np.uint8)
                np.testing.assert_array_equal(expected, predicted)
            self.assertEqual(len(copies), len(images)-1)
            self.assertRaises(StopIteration, next, program)
