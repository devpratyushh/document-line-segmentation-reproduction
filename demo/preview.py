import base64
from time import perf_counter

import cv2
import numpy as np

from src.degrade import LEVELS, degrade
from src.segment import METHODS, segment


def as_png(image):
    scale = min(1, 1200/max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    encoded = cv2.imencode(".png", image)[1]
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def displays(image, labels, ink, region, profiles, bounds):
    source = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    strips = source.copy()
    profile_image = np.full_like(source, 250)
    x0, y0 = region[1].start, region[0].start
    for x, profile in profiles:
        left = x0 + x
        end = y0 + len(profile) - 1
        cv2.line(strips, (left, y0), (left, end), (130, 80, 20), 2)
        cv2.line(profile_image, (left, y0), (left, end), (210, 205, 194), 1)
        scale = max(1, image.shape[1]//32) / max(1, profile.max())
        points = np.column_stack((left+profile*scale, y0+np.arange(len(profile)))).astype(np.int32)
        cv2.polylines(profile_image, [points], False, (130, 80, 20), 2, cv2.LINE_AA)
    for x, end_x, y, end_y in bounds:
        cv2.rectangle(strips, (x0+x, y0+y), (x0+end_x-1, y0+end_y-1), (60, 95, 177), 1)
    palette = np.random.default_rng(22).integers(30, 185, (int(labels.max())+1, 3), dtype=np.uint8)
    palette[0] = 255
    return [
        ("Algorithm input", as_png(image)),
        ("Binarised ink", as_png((1-ink)*255)),
        ("Strips and local bounds", as_png(strips)),
        ("Horizontal projection profiles", as_png(profile_image)),
        ("Extracted line labels", as_png(palette[labels])),
    ]


def run_preview(blob, method, degradation, level):
    if method not in METHODS or degradation not in ("clean", *LEVELS):
        raise ValueError("Select a listed algorithm and degradation.")
    if level not in (1, 2, 3):
        raise ValueError("Select a severity from 1 to 3.")
    data = np.frombuffer(blob, np.uint8)
    original = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if original is None:
        raise ValueError("Choose a readable PNG, JPEG, BMP or TIFF image.")
    scale = min(1, 1800/max(original.shape))
    image = cv2.resize(original, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else original
    changed, _ = degrade(image, None, degradation, level, 207710)
    start = perf_counter()
    labels, ink, region, profiles, bounds = segment(changed, method)
    elapsed = (perf_counter()-start)*1000
    pictures = displays(changed, labels, ink, region, profiles, bounds)
    if degradation != "clean":
        pictures.insert(0, ("Original image", as_png(original)))
    return {
        "pictures": pictures,
        "groups": int(np.count_nonzero(np.unique(labels))),
        "ms": round(elapsed, 1),
        "width": image.shape[1],
        "height": image.shape[0],
    }
