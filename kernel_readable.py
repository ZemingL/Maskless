"""Annotated expansion of kernel.py. Images are uint8 BGR. Masks are indexed."""
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

GRID = (480, 270)
SMALL = (160, 90)
OFFSETS = (0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16)  # relative to pad at 8


def resize(values, size, method=Image.Resampling.BILINEAR):
    return np.asarray(Image.fromarray(values).resize(size, method))


def layers(field, size):
    return np.array([resize(channel, size) for channel in field])


def mass(masks):
    return masks.sum((1, 2), keepdims=True)


def normalize(field):
    return field / (field.sum(0) + 1e-10)


def box(field, width):
    return uniform_filter(field, width, axes=(-2, -1))


def appearance(keys, masks):
    counts = np.float32([np.bincount(keys.flat, p.flat, 4096) for p in masks])
    return (counts + .03) / (mass(masks)[:, 0] + 100)**.8


def likelihood(histogram, keys):
    return normalize(histogram)[:, keys] + .01


def vote(gray, previous, masks):
    """Marginalize all 121 label proposals without recovering a flow vector."""
    small_masks = layers(masks, SMALL)
    padded = np.pad(small_masks, ((0, 0), (8, 8), (8, 8)), mode='edge')
    costs, proposals = [], []
    for row in OFFSETS:
        for col in OFFSETS:
            error = np.abs(gray - previous[row:row+90, col:col+160])
            penalty = ((row-8)**2 + (col-8)**2) / 28
            costs.append(box(error, 5)*.8 + penalty)
            proposals.append(padded[:, row:row+90, col:col+160])
    costs = np.array(costs)
    affinity = normalize(np.exp(costs.min(0) - costs))
    # A candidate gets a boost if nearby patches also support it.
    affinity = normalize(affinity * (box(affinity, 7) + .005)**.6)
    # Votes have axes [label, candidate, y, x]. Reduce along two different axes.
    votes = np.moveaxis(np.array(proposals), 0, 1) * affinity
    by_label = normalize(votes.sum((2, 3)) / (mass(small_masks)[:, 0]+5)**.8)
    consistency = layers(np.einsum('dhw,kd->khw', affinity, by_label), GRID) + .01
    prior = .85*layers(votes.sum(1), GRID) + .15*masks
    return prior, consistency


def track(frames, initial):
    """Read one labeled frame. Yield one exclusive label map per following frame."""
    ids = np.arange(initial.max()+1)[:, None, None]
    masks = history = np.float32(resize(initial, GRID, Image.Resampling.NEAREST) == ids)
    initial_mass = mass(masks)
    for index, frame in enumerate(frames):
        image = resize(frame, GRID)
        gray = np.float32(Image.fromarray(image[:, :, ::-1]).convert('L'))
        color = image//16 @ [1, 16, 256]
        mean = np.moveaxis(np.int32(box(np.float32(np.moveaxis(image, 2, 0)), 5)), 0, 2)
        detail = box(np.abs(gray-box(gray, 5)), 5)
        texture = mean//32 @ [1, 8, 64] + 512*np.int32(np.minimum(detail//4, 7))
        small = resize(gray, SMALL)
        if not index:
            anchor_color = recent_color = appearance(color, masks)
            anchor_tex = recent_tex = appearance(texture, masks)
        else:
            target = .85*mass(masks) + .15*initial_mass
            prior, consistency = vote(small, previous, masks)
            spatial = np.maximum(1.25*box(prior, 23), .2*box(history, 39)) + prior
            chroma = likelihood(anchor_color + recent_color, color)
            pattern = likelihood(anchor_tex + recent_tex, texture)
            raw = spatial * chroma * np.sqrt(pattern) * consistency**.75
            score = np.maximum(box(raw, 3), 0)**1.5
            factor = np.clip(target / (mass(normalize(score)) + .1), .2, 6)
            belief = normalize(score * factor)
            masks = .85*normalize(belief*(.4+box(belief, 5))**.5) + .15*prior
            history = np.maximum(masks, .82*history)
            recent_color = .8*recent_color + .2*appearance(color, masks)
            recent_tex = .8*recent_tex + .2*appearance(texture, masks)
            yield layers(masks, initial.shape[::-1]).argmax(0).astype('B')
        previous = np.pad(small, 8, mode='edge')
