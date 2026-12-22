import cv2
import numpy as np


LEVELS = {
    "blur": (0.8, 1.6, 3.2),
    "fade": (0.2, 0.45, 0.7),
    "illumination": (30, 75, 135),
    "gaussian": (8, 20, 40),
    "impulse": (.001, .005, .02),
    "rotation": (1, 3, 6),
    "skew": (.004, .01, .02),
    "bleed": (.08, .18, .32),
}


def degrade(image, truth, name, level, seed):
    if name == "clean":
        return image, truth
    amount = LEVELS[name][level - 1]
    height, width = image.shape
    rng = np.random.default_rng(seed)
    if name == "rotation":
        matrix = cv2.getRotationMatrix2D(((width-1)/2, (height-1)/2), amount, 1)
        return (
            cv2.warpAffine(image, matrix, (width, height), borderValue=255),
            cv2.warpAffine(truth.astype(np.float32), matrix, (width, height),
                           flags=cv2.INTER_NEAREST).astype(truth.dtype) if truth is not None else None,
        )
    if name == "skew":
        yy, xx = np.indices((height, width), dtype=np.float32)
        map_y = yy + (height * amount * np.sin(2*np.pi*xx/width) * np.sin(2*np.pi*yy/height))
        return (
            cv2.remap(image, xx, map_y, cv2.INTER_LINEAR, borderValue=255),
            cv2.remap(truth.astype(np.float32), xx, map_y, cv2.INTER_NEAREST).astype(truth.dtype)
            if truth is not None else None,
        )
    if name == "blur":
        return cv2.GaussianBlur(image, (0, 0), amount), truth
    if name == "fade":
        # Increase ink intensity while independently shrinking photometric range.
        new = 230 - (255 - image.astype(float)) * (1-amount)
    elif name == "illumination":
        x = np.linspace(-1, 1, width)
        y = np.linspace(-1, 1, height)
        new = image.astype(float) - amount * np.exp(-((x+.65)**2 + (y[:, None]-.4)**2)/.4)
    elif name == "gaussian":
        new = image + rng.normal(0, amount, image.shape)
    elif name == "impulse":
        draw = rng.random(image.shape)
        new = np.where(draw < amount/2, 0, np.where(draw > 1-amount/2, 255, image))
    elif name == "bleed":
        offset = np.float32([[1, 0, width*.035], [0, 1, height*.015]])
        ghost = cv2.warpAffine(cv2.flip(255-image, 1), offset, (width, height))
        new = image - amount * cv2.GaussianBlur(ghost, (0, 0), 1.5)
    else:
        raise ValueError(name)
    return np.clip(new, 0, 255).astype(np.uint8), truth
