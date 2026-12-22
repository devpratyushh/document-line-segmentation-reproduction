import cv2
import numpy as np

from .preprocess import binarize, components, foreground_crop
from .strips import bands, projection_profiles, strip_segmentation, width_estimate


METHODS = ("adaptive", "fixed", "projection", "components", "morphology", "no_cc",
           "no_touch", "no_overlap", "no_alignment", "local", "width_2x", "width_4x")


def baseline(ink, method):
    if method == "projection":
        output = np.zeros(ink.shape, np.int32)
        for index, (top, bottom) in enumerate(bands(ink.sum(axis=1)), 1):
            output[top:bottom] = ink[top:bottom] * np.int32(index)
        return output
    cc, stats = components(ink)
    heights = stats[1:, cv2.CC_STAT_HEIGHT]
    scale = max(3, int(np.median(heights)))
    if method == "morphology":
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, scale * 4 + 1), 1))
        closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, kernel) | ink
        return components(closed)[0] * ink
    midpoint = stats[1:, cv2.CC_STAT_TOP] + heights / 2
    order = np.argsort(midpoint, kind="stable")
    lookup = np.zeros(len(stats), np.int32)
    center, count, group = -np.inf, 0, 0
    for index in order:
        y = midpoint[index]
        if y - center > scale * .75:
            group += 1
            center, count = y, 0
        count += 1
        center += (y - center) / count
        lookup[index + 1] = group
    return lookup[cc]


def segment(image, method="adaptive"):
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}")
    ink = binarize(image, "local" if method == "local" else "otsu")
    crop, region = foreground_crop(ink)
    labels = np.zeros(ink.shape, np.int32)
    if not crop.size:
        return labels, ink, region, [], []
    if method in ("projection", "components", "morphology"):
        labels[region] = baseline(crop, method)
        return labels, ink, region, projection_profiles(crop, crop.shape[1]), []
    width = width_estimate(crop)
    if method == "fixed":
        width = max(1, round(crop.shape[1] / 10))
    if method in ("width_2x", "width_4x"):
        width = max(1, round(width * (2 if method == "width_2x" else 4) / 3))
    labels[region], profiles, boundaries = strip_segmentation(
        crop, width, touching=method != "no_touch", overlap=method != "no_overlap",
        correct=method != "no_cc", align=method != "no_alignment",
    )
    return labels, ink, region, profiles, boundaries
