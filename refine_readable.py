"""Annotated expansion of the frozen 1,829-byte tracker in refine.py.

Input frames have shape (height, width, 3) and uint8 BGR channels. The initial
mask contains uint8 instance IDs, with zero reserved for the background.
Arrays of beliefs use the axis order (label, height, width).
"""

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

GRID = (480, 270)
SMALL = (160, 90)
OFFSETS = (0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16)  # relative to 8-pixel padding


def resize(values, size, method=Image.Resampling.BILINEAR):
    return np.asarray(Image.fromarray(values).resize(size, method))


def layers(field, size):
    return np.array([resize(channel, size) for channel in field])


def grayscale(frame):
    return np.float32(Image.fromarray(frame[:, :, ::-1]).convert("L"))


def mass(masks):
    return masks.sum((1, 2), keepdims=True)


def normalize(field):
    """Normalize over the first axis, leaving an empty distribution at zero."""
    return field / (field.sum(0) + 1e-10)


def box(field, width):
    return uniform_filter(field, width, axes=(-2, -1))


def appearance(keys, masks):
    # Squaring the soft masks gives more influence to confident assignments.
    weights = masks * masks
    counts = np.float32([np.bincount(keys.flat, p.flat, 4096) for p in weights])
    return (counts + 0.03) / (mass(weights)[:, 0] + 100) ** 0.8


def likelihood(histogram, keys):
    return normalize(histogram)[:, keys] + 0.01


def vote(gray, previous, masks):
    """Pool the same 121 correspondences per pixel and per object."""
    small_masks = layers(masks, SMALL)
    padded = np.pad(small_masks, ((0, 0), (8, 8), (8, 8)), mode="edge")
    costs, proposals = [], []
    for row in OFFSETS:
        for col in OFFSETS:
            error = np.abs(gray - previous[row : row + 90, col : col + 160])
            penalty = ((row - 8) ** 2 + (col - 8) ** 2) / 28
            costs.append(box(error, 5) * 0.8 + penalty)
            proposals.append(padded[:, row : row + 90, col : col + 160])
    costs = np.array(costs)
    affinity = normalize(np.exp(costs.min(0) - costs))
    affinity = normalize(affinity * (box(affinity, 7) + 0.005) ** 0.6)

    # The spatial sum has one row per label and one column per displacement.
    candidates = np.moveaxis(np.array(proposals), 0, 1)
    votes = candidates * affinity
    support = votes.sum((2, 3))

    # Compare labels for each displacement, compensating for different areas.
    by_label = normalize(support / (mass(small_masks)[:, 0] + 5) ** 0.8)
    compatibility = np.einsum("dhw,kd->khw", affinity, by_label)
    consistency = layers(compatibility, GRID) + 0.01

    # Compare displacements within each label. The entire object can now
    # support a shift even where the local texture gives ambiguous matches.
    by_offset = normalize(support.T).T
    pooled = np.einsum("kdhw,kd->khw", candidates, by_offset)
    local = votes.sum(1)
    prior = 0.7 * layers(local, GRID) + 0.2 * layers(pooled, GRID) + 0.1 * masks
    return prior, consistency


def align_edges(masks, gray, width, gain):
    """Correct each label by a local, regularized intensity regression."""
    mean = box(gray, width)
    covariance = box(gray * masks, width) - mean * box(masks, width)
    variance = box(gray * gray, width) - mean * mean
    return masks + gain * (gray - mean) * covariance / (variance + 36)


def track(frames, initial):
    """Use the first frame for initialization and yield all subsequent masks."""
    ids = np.arange(initial.max() + 1)[:, None, None]
    masks = history = np.float32(resize(initial, GRID, Image.Resampling.NEAREST) == ids)
    initial_mass = mass(masks)
    previous = None
    for frame in frames:
        full_gray = grayscale(frame)
        image = resize(frame, GRID)
        gray = grayscale(image)
        color = image // 16 @ [1, 16, 256]
        mean = np.moveaxis(np.int32(box(np.float32(np.moveaxis(image, 2, 0)), 5)), 0, 2)
        detail = box(np.abs(gray - box(gray, 5)), 5)
        texture = mean // 32 @ [1, 8, 64] + 512 * np.int32(np.minimum(detail // 4, 7))
        small = resize(gray, SMALL)
        if previous is None:
            anchor_color = recent_color = appearance(color, masks)
            anchor_tex = recent_tex = appearance(texture, masks)
        else:
            target = 0.85 * mass(masks) + 0.15 * initial_mass
            prior, consistency = vote(small, previous, masks)
            spatial = np.maximum(1.25 * box(prior, 23), 0.2 * box(history, 39)) + prior
            chroma = likelihood(anchor_color + recent_color, color)
            pattern = likelihood(anchor_tex + recent_tex, texture)
            raw = spatial * chroma * np.sqrt(pattern) * consistency**0.75
            score = np.maximum(box(raw, 3), 0) ** 1.5
            factor = np.clip(target / (mass(normalize(score)) + 0.1), 0.2, 6)
            belief = normalize(score * factor)
            masks = (
                0.85 * normalize(belief * (0.4 + box(belief, 5)) ** 0.5) + 0.15 * prior
            )

            # The low-resolution correction feeds the next frame's state.
            masks = normalize(np.clip(align_edges(masks, gray, 11, 1), 0, 1))
            history = np.maximum(masks, 0.82 * history)
            recent_color = 0.8 * recent_color + 0.2 * appearance(color, masks)
            recent_tex = 0.8 * recent_tex + 0.2 * appearance(texture, masks)

            # The second pass adjusts only the emitted, source-resolution labels.
            labels = layers(masks, initial.shape[::-1]).argmax(0)
            hard = np.float32(labels == ids)
            width = 2 * (initial.shape[0] // 64) + 1
            corrected = align_edges(hard, full_gray, width, 5)
            yield corrected.argmax(0).astype("B")
        previous = np.pad(small, 8, mode="edge")
