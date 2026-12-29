"""Per-object DAVIS 2017 region and contour scores, on indexed masks.

Reference semantics: https://github.com/davisvideochallenge/davis2017-evaluation
The semi-supervised evaluator strips 255 from truth and passes no void mask.
To reproduce the lower-level metrics with an explicit void mask instead, pass
ignore_void=True. Average frames 1 through N-2 per object, then average objects.
"""
from functools import lru_cache
from math import ceil, hypot

import cv2
import numpy as np


@lru_cache(maxsize=16)
def _disk(radius):
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x * x + y * y <= radius * radius).astype(np.uint8)


_SQUARE = np.ones((2, 2), np.uint8)


def _boundary(mask):
    # A DAVIS contour pixel is the upper-left of a nonuniform 2x2 block.
    # Replicating the last row and column implements the one-sided edge rule.
    return cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, _SQUARE,
                            anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)


def frame_scores(truth, pred, label, *, ignore_void=False):
    """Return (J, F) in [0, 1] for one object on two same-sized 2-D arrays."""
    if truth.ndim != 2 or truth.shape != pred.shape or not truth.size:
        raise ValueError("Expected two nonempty same-sized label maps")
    if not 1 <= label < 255:
        raise ValueError("Object labels must be in [1, 254]")

    target = (truth == label).view(np.uint8)
    guess = (pred == label).view(np.uint8)
    if ignore_void:
        guess[truth == 255] = 0

    union = target | guess
    area = cv2.countNonZero(union)
    if not area:
        return 1., 1.
    j = cv2.countNonZero(target & guess) / area
    if j == 1.:
        return 1., 1.

    # Skip background. Keep one pixel on all sides so contour positions are
    # unchanged, and compute the tolerance from the original frame dimensions.
    x, y, w, h = cv2.boundingRect(union)
    crop = np.s_[max(0, y - 1):y + h + 1, max(0, x - 1):x + w + 1]
    a, b = _boundary(target[crop]), _boundary(guess[crop])
    n, m = cv2.countNonZero(a), cv2.countNonZero(b)
    if not n or not m:
        return j, float(n == m)

    kernel = _disk(ceil(.008 * hypot(*truth.shape)))
    recall = cv2.countNonZero(a & cv2.dilate(b, kernel)) / n
    precision = cv2.countNonZero(b & cv2.dilate(a, kernel)) / m
    total = precision + recall
    return j, 2 * precision * recall / total if total else 0.
