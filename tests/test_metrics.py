"""Fast edge checks, plus an optional comparison against upstream DAVIS.

    python -m unittest discover -s tests -p test_metrics.py
    DAVIS_METRICS=/path/to/davis2017/metrics.py python -m unittest discover -s tests -p test_metrics.py
"""
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import unittest

import numpy as np
from PIL import Image

from metrics import frame_scores

ROOT = Path(__file__).resolve().parents[1]


def cases():
    rng = np.random.default_rng(2509)
    for shape in ((1, 1), (1, 19), (17, 1), (6, 11), (480, 854)):
        full = np.ones(shape, np.uint8)
        empty = np.zeros_like(full)
        yield full, empty
        yield empty, empty
        yield empty, full
        yield full, full
        for _ in range(5):
            truth = rng.choice(np.array([0, 1, 2, 255], np.uint8), shape)
            pred = rng.integers(0, 3, shape, dtype=np.uint8)
            yield truth, pred
        for y, x in ((0, 0), (-1, 0), (0, -1), (-1, -1)):
            corner = empty.copy()
            corner[y, x] = 1
            yield corner, empty
            yield corner, np.roll(corner, (2, 3), axis=(0, 1))


class TestMetrics(unittest.TestCase):
    def test_void_and_empty(self):
        truth = np.zeros((11, 17), np.uint8)
        truth[3, 3] = 255
        pred = truth == 255
        self.assertEqual(frame_scores(truth, pred, 1), (0., 0.))
        self.assertEqual(frame_scores(truth, pred, 1, ignore_void=True), (1., 1.))
        self.assertEqual(frame_scores(truth, pred, 2), (1., 1.))
        # A full image and an empty one both have no internal boundaries.
        self.assertEqual(frame_scores(truth, np.ones_like(truth), 1), (0., 1.))

    def test_distance_threshold(self):
        truth = np.zeros((480, 854), np.uint8)
        truth[10:25, 80:90] = 1
        pred = np.roll(truth, 8, axis=0)
        j, f = frame_scores(truth, pred, 1)
        self.assertAlmostEqual(j, 7 / 23)
        self.assertEqual(f, 1.)
        self.assertLess(frame_scores(truth, np.roll(truth, 9, axis=0), 1)[1], 1.)

    @unittest.skipUnless(os.environ.get("DAVIS_METRICS"), "set DAVIS_METRICS for upstream validation")
    def test_reference(self):
        path = Path(os.environ["DAVIS_METRICS"])
        spec = spec_from_file_location("davis_ref", path)
        ref = module_from_spec(spec)
        spec.loader.exec_module(ref)
        checked = 0

        def compare(truth, pred, label):
            nonlocal checked
            for ignore in (False, True):
                void = truth == 255 if ignore else None
                a, b = truth == label, pred == label
                with np.errstate(invalid="ignore"):
                    j = ref.db_eval_iou(a, b, void)
                    f = ref.db_eval_boundary(a, b, void)
                self.assertEqual(frame_scores(truth, pred, label, ignore_void=ignore), (j, f))
                checked += 1

        for truth, pred in cases():
            compare(truth, pred, 1)
        for seq in ("bmx-trees", "libby", "blackswan"):
            paths = sorted((ROOT / ".work" / seq / "Annotations").glob("*.png"))
            self.assertGreater(len(paths), 2, f"Missing developer clips. Run sample.py ({seq})")
            with Image.open(paths[0]) as im:
                prev = np.array(im)
            ids = np.unique(prev[(prev > 0) & (prev < 255)])
            for p in paths[1:-1]:
                with Image.open(p) as im:
                    truth = np.array(im)
                for label in ids:
                    compare(truth, prev, int(label))
                prev = truth
        print(f"{checked} J/F pairs matched upstream exactly")


if __name__ == "__main__":
    unittest.main()
