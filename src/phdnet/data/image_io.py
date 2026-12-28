"""Image and mask I/O with the exact numerics of ``phdnet.training.dataset``."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MASK_THRESHOLD = 128


def read_rgb(path: Path | str) -> np.ndarray | None:
    """Read an image as HxWx3 uint8 RGB; None when the file is missing or unreadable."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def resize_rgb(arr: np.ndarray, target_size: int) -> np.ndarray:
    """Resize to a square; INTER_AREA when shrinking, INTER_LINEAR when enlarging."""
    h, w = arr.shape[:2]
    if h == target_size and w == target_size:
        return arr
    if h > target_size and w > target_size:
        interp = cv2.INTER_AREA
    elif h < target_size and w < target_size:
        interp = cv2.INTER_LINEAR
    else:
        interp = cv2.INTER_AREA if h * w > target_size * target_size else cv2.INTER_LINEAR
    return cv2.resize(arr, (target_size, target_size), interpolation=interp)


def resize_mask(mask: np.ndarray, target_size: int) -> np.ndarray:
    """Nearest-neighbour resize to a square."""
    h, w = mask.shape[:2]
    if h == target_size and w == target_size:
        return mask
    return cv2.resize(mask, (target_size, target_size), interpolation=cv2.INTER_NEAREST)


def load_binary_mask(path: Path | str | None, invert_polarity: bool, target_size: int) -> np.ndarray | None:
    """Load a grayscale mask, optionally invert it, resize, and binarise to {0, 255} uint8.

    Returns None when there is no path or the file cannot be read (reference behaviour: the caller
    then treats the sample as having no mask).
    """
    if path is None:
        return None
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        return None
    if invert_polarity:
        raw = 255 - raw
    raw = resize_mask(raw, target_size)
    return (raw >= MASK_THRESHOLD).astype(np.uint8) * 255
