"""Transport invariants for the current OpenCV-free estimator."""
from pathlib import Path
import ast
import hashlib
import unittest
import zlib

import numpy as np

import kernel
import kernel_readable

ROOT = Path(__file__).resolve().parents[1]


class KernelTests(unittest.TestCase):
    def test_package(self):
        for record in (ROOT/'kernel.sha256').read_text().splitlines():
            digest, name = record.split()
            self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(), digest)
        source = (ROOT/'kernel.py').read_bytes()
        self.assertEqual(zlib.decompress((ROOT/'film/kernel.deflate').read_bytes(), -15), source)
        modules = {n.module for n in ast.walk(ast.parse(source)) if isinstance(n, ast.ImportFrom)}
        self.assertEqual(modules, {'numpy','scipy.ndimage','PIL'})

    def test_equivalence_and_causality(self):
        rng = np.random.default_rng(1903)
        for count, shape in ((1,(87,145)), (3,(103,221)), (6,(134,118))):
            initial = np.zeros(shape, 'B')
            frame = rng.integers(0, 64, (*shape, 3), dtype='B')
            for i in range(count):
                region = np.s_[8:62, i*16+4:i*16+16]
                initial[region] = i+1
                frame[region] = rng.integers(110,255,3)
            sequence = [np.roll(frame, i, 1) for i in range(4)]
            history = []
            def stream():
                for i, image in enumerate(sequence):
                    history.append(i)
                    yield image
            short = kernel.track(stream(), initial.copy())
            long = kernel_readable.track(iter(sequence), initial.copy())
            for i in range(1,4):
                got = next(short)
                self.assertEqual(history, list(range(i+1)))
                np.testing.assert_array_equal(got, next(long))
                self.assertEqual(got.dtype, np.uint8)
                self.assertEqual(got.shape, shape)
                self.assertTrue(0 < got.max() <= count)
            self.assertRaises(StopIteration, next, short)
            self.assertRaises(StopIteration, next, long)
