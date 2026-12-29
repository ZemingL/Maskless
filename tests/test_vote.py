"""The archived voting estimator uses no optical flow, coordinate remap, or tracking API."""
import ast
import hashlib
from pathlib import Path
import unittest
import zlib

from importlib.util import find_spec
import numpy as np

import predict

ROOT = Path(__file__).resolve().parents[1]


class VoteTests(unittest.TestCase):
    def test_sources(self):
        for line in (ROOT/'transport.sha256').read_text().splitlines():
            sha, file = line.split()
            self.assertEqual(sha, hashlib.sha256((ROOT/file).read_bytes()).hexdigest())
        source = (ROOT/'vote.py').read_bytes()
        self.assertEqual(zlib.decompress((ROOT/'film/vote.deflate').read_bytes(), -15), source)
        tree = ast.parse(source)
        ops = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
               and isinstance(node.value, ast.Name) and node.value.id == 'c'}
        self.assertEqual(ops, {'absdiff', 'blur', 'copyMakeBorder', 'cvtColor', 'resize'})

    @unittest.skipUnless(find_spec("cv2"), "optional legacy vote test")
    def test_stream_and_labels(self):
        import cv2
        import vote
        self.assertIs(predict.vote_track, vote.track)
        cv2.setNumThreads(1)
        for count in (1, 3, 6):
            labels = np.zeros((99, 173), np.uint8)
            for i in range(count):
                labels[8:80, 6+26*i:24+26*i] = i+1
            palette = np.random.default_rng(128).integers(30, 255, (count+1, 3), dtype='B')
            palette[0] = 0
            frame = palette[labels]
            seen = []
            def frames():
                for t in range(5):
                    seen.append(t)
                    yield np.roll(frame, t, axis=1)
            tracker = vote.track(frames(), labels.copy())
            for i in range(1, 5):
                got = next(tracker)
                self.assertEqual(len(seen), i+1)
                self.assertEqual(got.shape, labels.shape)
                self.assertEqual(got.dtype, np.uint8)
                self.assertTrue(0 < got.max() <= count)
                np.testing.assert_array_equal(got[35,14:14+26*count:26], np.arange(count)+1)
            self.assertRaises(StopIteration, next, tracker)
