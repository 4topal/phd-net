"""Synchronized image + mask augmentation (flip, crop, colour, blur, JPEG simulation, erasing).

Draws from the global ``random`` module in the exact order of ``phdnet.training.dataset``.
"""

from __future__ import annotations

import math
import random

import cv2
import numpy as np

from phdnet.data.sbi import brightness_contrast_float


def _as_uint8_rgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    return rgb


def _as_uint8_mask(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    if mask.dtype != np.uint8:
        if mask.size and float(mask.max()) <= 1.0:
            mask = (np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            mask = np.clip(mask, 0, 255).astype(np.uint8)
    return mask


def simulate_jpeg(rgb: np.ndarray) -> np.ndarray:
    """Re-encode as JPEG at a random quality in [35, 95]; returns the input if encoding fails."""
    quality = random.randint(35, 95)
    ok, encoded = cv2.imencode(".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is not None:
            return decoded
    return rgb


def apply_synchronized_augmentations(rgb_np: np.ndarray, mask_np: np.ndarray, jpeg_sim_prob: float = 0.45) -> tuple[np.ndarray, np.ndarray]:
    rgb = _as_uint8_rgb(rgb_np)
    mask = _as_uint8_mask(mask_np)
    h, w = rgb.shape[:2]
    if random.random() < 0.5:
        rgb = cv2.flip(rgb, 1)
        mask = cv2.flip(mask, 1)
    crop_scale = random.uniform(0.82, 1.0)
    ch = max(1, int(round(h * crop_scale)))
    cw = max(1, int(round(w * crop_scale)))
    if ch < h or cw < w:
        y0 = random.randint(0, max(0, h - ch))
        x0 = random.randint(0, max(0, w - cw))
        rgb = cv2.resize(rgb[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_NEAREST)
    rgb = brightness_contrast_float(rgb.astype(np.float32), random.uniform(-0.10, 0.10), random.uniform(-0.10, 0.10)).astype(np.uint8)
    if random.random() < 0.5:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-8.0, 8.0)) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.85, 1.15), 0.0, 255.0)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.85, 1.15), 0.0, 255.0)
        rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if random.random() < 0.2:
        k = random.choice([3, 5])
        rgb = cv2.GaussianBlur(rgb, (k, k), 0)
    if random.random() < float(jpeg_sim_prob):
        rgb = simulate_jpeg(rgb)
    if random.random() < 0.2:
        area = float(h * w)
        erase_area = area * random.uniform(0.02, 0.12)
        aspect = random.uniform(0.3, 3.3)
        eh = max(1, min(h, int(round(math.sqrt(erase_area / aspect)))))
        ew = max(1, min(w, int(round(math.sqrt(erase_area * aspect)))))
        ey = random.randint(0, max(0, h - eh))
        ex = random.randint(0, max(0, w - ew))
        mean_color = np.clip(rgb.reshape(-1, 3).mean(axis=0), 0, 255).astype(np.uint8)
        rgb[ey:ey + eh, ex:ex + ew] = mean_color
        mask[ey:ey + eh, ex:ex + ew] = 0
    return rgb, mask
