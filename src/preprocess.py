import cv2
import numpy as np


def binarize(image, mode="otsu"):
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit grayscale image")
    if np.all((image == 0) | (image == 255)):
        return (image == 0).astype(np.uint8)
    filtered = cv2.blur(image, (3, 3))
    if mode == "local":
        return cv2.adaptiveThreshold(
            filtered, 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 51, 12
        )
    return cv2.threshold(filtered, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]


def foreground_crop(ink):
    points = cv2.findNonZero(ink)
    if points is None:
        return ink[:0, :0], (slice(0, 0), slice(0, 0))
    x, y, w, h = cv2.boundingRect(points)
    region = np.s_[y:y+h, x:x+w]
    return ink[region], region


def components(ink):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    return labels, stats
