"""Per-object DAVIS 2017 region and contour scores, on indexed masks.

Reference semantics: https://github.com/davisvideochallenge/davis2017-evaluation
The semi-supervised evaluator strips 255 from truth and passes no void mask.
To reproduce the lower-level metrics with an explicit void mask instead, pass
ignore_void=True. Average frames 1 through N-2 per object, then average objects.
"""
from math import ceil, hypot, isqrt

import numpy as np


def _boundary(mask):
    # Upper-left position of a nonuniform 2x2 block. At the bottom and
    # right edges only the neighbors inside the image participate.
    edge = np.zeros(mask.shape, dtype=bool)
    edge[:, :-1] = mask[:, :-1] != mask[:, 1:]
    edge[:-1, :] |= mask[:-1, :] != mask[1:, :]
    edge[:-1, :-1] |= mask[:-1, :-1] != mask[1:, 1:]
    return edge


def _pack(mask, stride):
    # Each scanline is followed by a guard band. Horizontal shifts of at
    # most the tolerance cannot reach a real pixel in an adjacent row.
    rows = np.packbits(mask, axis=1, bitorder="little")
    padded = np.zeros((mask.shape[0], stride // 8), np.uint8)
    padded[:, :rows.shape[1]] = rows
    return int.from_bytes(padded, "little")


def _dilate(bits, stride, radius):
    # Draw the exact integer disk as horizontal chords, working from its
    # outer rows to the center so every step can reuse the narrower chord.
    result = width = 0
    for dy in range(radius, -1, -1):
        half = isqrt(radius * radius - dy * dy)
        while width < half:
            bits |= (bits << 1) | (bits >> 1)
            width += 1
        offset = stride * dy
        result |= (bits << offset) | (bits >> offset)
    return result


def frame_scores(truth, pred, label, *, ignore_void=False):
    """Return (J, F) in [0, 1] for one object on two same-sized 2-D arrays."""
    if truth.ndim != 2 or truth.shape != pred.shape or not truth.size:
        raise ValueError("Expected two nonempty same-sized label maps")
    if not 1 <= label < 255:
        raise ValueError("Object labels must be in [1, 254]")

    target = truth == label
    guess = pred == label
    if ignore_void:
        guess[truth == 255] = 0

    union = target | guess
    area = np.count_nonzero(union)
    if not area:
        return 1., 1.
    j = np.count_nonzero(target & guess) / area
    if j == 1.:
        return 1., 1.

    # Skip background. Keep one pixel on all sides so contour positions are
    # unchanged, and compute the tolerance from the original frame dimensions.
    rows = np.flatnonzero(union.any(axis=1))
    cols = np.flatnonzero(union.any(axis=0))
    crop = np.s_[max(0, rows[0]-1):rows[-1]+2, max(0, cols[0]-1):cols[-1]+2]
    radius = ceil(.008 * hypot(*truth.shape))
    left, right = _boundary(target[crop]), _boundary(guess[crop])
    stride = ((left.shape[1] + radius + 7) // 8) * 8
    a, b = _pack(left, stride), _pack(right, stride)
    n, m = a.bit_count(), b.bit_count()
    if not n or not m:
        return j, float(n == m)

    recall = (a & _dilate(b, stride, radius)).bit_count() / n
    precision = (b & _dilate(a, stride, radius)).bit_count() / m
    total = precision + recall
    return j, 2 * precision * recall / total if total else 0.
