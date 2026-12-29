"""Expanded version of motion.py. Same operators, precision and order."""
import cv2 as cv
import numpy as np


def track(frames, labels):
    size = (480, 270)
    xy = np.indices(size, 'f').T
    initial = cv.resize(labels, size, interpolation=cv.INTER_NEAREST)
    masks = trace = np.eye(labels.max()+1, dtype='f')[initial]

    def area(field):
        return field.sum((0, 1))

    def normalize(field):
        return field / (field.sum(-1)[..., None] + 1e-9)

    def box(field, width):
        return cv.blur(field, (width, width))

    def histogram(bins):
        # Each pixel votes fractionally for every class, including background.
        counts = np.float32([
            np.bincount(bins.T.flat, layer.flat, 4096) for layer in masks.T
        ]).T
        return (counts + .03) / (area(masks) + 100)**.8

    def likelihood(hist, bins):
        return normalize(hist)[bins] + .01

    first_area = area(masks)
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setFinestScale(0)
    for i, frame in enumerate(frames):
        image = cv.resize(frame, size, interpolation=cv.INTER_AREA)
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        color = image // 16 @ [1, 16, 256]
        detail = box(cv.absdiff(gray, box(gray, 5)), 5)
        texture = box(image, 5) // 32 @ [1, 8, 64] + 512*np.int32(np.minimum(detail // 4, 7))
        if not i:
            first_color = recent_color = histogram(color)
            first_tex = recent_tex = histogram(texture)
            previous = gray
            continue

        expected = .85*area(masks) + .15*first_area
        displacement = flow.calc(gray, previous, None)
        projected = cv.remap(masks, xy+displacement, None, cv.INTER_LINEAR,
                             borderMode=cv.BORDER_REPLICATE)
        masks = .85*projected + .15*masks
        # Same field, second use. A soft class-specific vote for the local motion.
        bins = np.int32(displacement/2 + 64) % 64 @ [1, 64]
        motion = likelihood(histogram(bins), bins)
        look = likelihood(first_color + recent_color, color)
        pattern = likelihood(first_tex + recent_tex, texture)
        prior = np.maximum(box(masks, 23), .2*box(trace, 39)) + masks
        score = np.maximum(box(prior * look * np.sqrt(pattern * motion), 3), 0)**1.5
        ratio = np.clip(expected/(area(normalize(score))+.1), .2, 6)
        posterior = normalize(score * ratio)
        masks = .85*normalize(posterior*(.4+box(posterior, 5))**.5) + .15*masks
        trace = np.maximum(masks, .82*trace)
        recent_color = .8*recent_color + .2*histogram(color)
        recent_tex = .8*recent_tex + .2*histogram(texture)
        yield cv.resize(masks, labels.shape[::-1]).argmax(2).astype('B')
        previous = gray
