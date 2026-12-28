"""SBI-style multi-region self-blending (synthetic fakes made from real frames).

This is NOT the official SBI implementation: it blends a perturbed copy of a real face into the
original inside a random face region (skin, ellipse, rounded box or polygon) with a soft alpha
mask. Randomness comes from the global ``random`` module in the same call order as
``phdnet.training.dataset`` so that results are reproducible against the training pipeline.
"""

from __future__ import annotations

import math
import random

import cv2
import numpy as np

SBI_FACE_14 = [
    (0.50, 0.10), (0.34, 0.15), (0.22, 0.27), (0.16, 0.43), (0.16, 0.58), (0.22, 0.73), (0.34, 0.85),
    (0.50, 0.90), (0.66, 0.85), (0.78, 0.73), (0.84, 0.58), (0.84, 0.43), (0.78, 0.27), (0.66, 0.15),
]
_REGION_NAMES = ["upper", "lower", "center", "left_cheek", "right_cheek"]


def brightness_contrast_float(img_f: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    mean_val = float(img_f.mean()) if img_f.size else 127.5
    out = (img_f - mean_val) * (1.0 + contrast) + mean_val + brightness * 255.0
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def face_hull_mask(h: int, w: int) -> np.ndarray:
    pts = [[int(round(x * (w - 1))), int(round(y * (h - 1)))] for x, y in SBI_FACE_14]
    hull = cv2.convexHull(np.array(pts, dtype=np.int32))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    return ((y > 40) & (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)).astype(np.uint8) * 255


def rounded_rect_mask(h: int, w: int, x0: int, y0: int, x1: int, y1: int, radius: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    x0 = max(0, min(w - 1, int(x0)))
    x1 = max(0, min(w - 1, int(x1)))
    y0 = max(0, min(h - 1, int(y0)))
    y1 = max(0, min(h - 1, int(y1)))
    if x1 <= x0 or y1 <= y0:
        return mask
    radius = int(max(0, min(radius, (x1 - x0) // 2, (y1 - y0) // 2)))
    if radius <= 0:
        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
        return mask
    cv2.rectangle(mask, (x0 + radius, y0), (x1 - radius, y1), 255, -1)
    cv2.rectangle(mask, (x0, y0 + radius), (x1, y1 - radius), 255, -1)
    cv2.circle(mask, (x0 + radius, y0 + radius), radius, 255, -1)
    cv2.circle(mask, (x1 - radius, y0 + radius), radius, 255, -1)
    cv2.circle(mask, (x0 + radius, y1 - radius), radius, 255, -1)
    cv2.circle(mask, (x1 - radius, y1 - radius), radius, 255, -1)
    return mask


def _ellipse_region(h: int, w: int, hull: np.ndarray) -> np.ndarray:
    region_name = random.choice(_REGION_NAMES)
    mask = np.zeros((h, w), dtype=np.uint8)
    if region_name == "upper":
        cx = int(w * random.uniform(0.45, 0.55))
        cy = int(h * random.uniform(0.24, 0.33))
        ax = int(w * random.uniform(0.20, 0.27))
        ay = int(h * random.uniform(0.13, 0.18))
    elif region_name == "lower":
        cx = int(w * random.uniform(0.45, 0.55))
        cy = int(h * random.uniform(0.67, 0.75))
        ax = int(w * random.uniform(0.19, 0.26))
        ay = int(h * random.uniform(0.12, 0.17))
    elif region_name == "center":
        cx = int(w * random.uniform(0.46, 0.54))
        cy = int(h * random.uniform(0.46, 0.54))
        ax = int(w * random.uniform(0.16, 0.23))
        ay = int(h * random.uniform(0.18, 0.25))
    elif region_name == "left_cheek":
        cx = int(w * random.uniform(0.24, 0.33))
        cy = int(h * random.uniform(0.52, 0.63))
        ax = int(w * random.uniform(0.10, 0.15))
        ay = int(h * random.uniform(0.11, 0.17))
    else:
        cx = int(w * random.uniform(0.67, 0.76))
        cy = int(h * random.uniform(0.52, 0.63))
        ax = int(w * random.uniform(0.10, 0.15))
        ay = int(h * random.uniform(0.11, 0.17))
    cv2.ellipse(mask, (cx, cy), (max(2, ax), max(2, ay)), 0, 0, 360, 255, -1)
    region = cv2.bitwise_and(mask, hull)
    if int((region > 0).sum()) < 16:
        region = hull
    return region


def _box_or_polygon_region(h: int, w: int, hull: np.ndarray) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    cx = int(w * random.uniform(0.34, 0.66))
    cy = int(h * random.uniform(0.36, 0.64))
    bw = int(w * random.uniform(0.16, 0.30))
    bh = int(h * random.uniform(0.16, 0.30))
    x0 = max(0, cx - bw // 2)
    x1 = min(w - 1, cx + bw // 2)
    y0 = max(0, cy - bh // 2)
    y1 = min(h - 1, cy + bh // 2)
    if x1 <= x0:
        x1 = min(w - 1, x0 + 1)
    if y1 <= y0:
        y1 = min(h - 1, y0 + 1)
    if random.random() < 0.5:
        radius = int(min(x1 - x0, y1 - y0) * random.uniform(0.15, 0.4))
        mask = rounded_rect_mask(h, w, x0, y0, x1, y1, max(1, radius))
    else:
        n_vertices = random.randint(5, 8)
        pts = []
        for i in range(n_vertices):
            ang = 2.0 * math.pi * i / float(n_vertices) + random.uniform(-0.25, 0.25)
            rx = (x1 - x0) * 0.5 * random.uniform(0.75, 1.05)
            ry = (y1 - y0) * 0.5 * random.uniform(0.75, 1.05)
            px = int(np.clip(cx + math.cos(ang) * rx, 0, w - 1))
            py = int(np.clip(cy + math.sin(ang) * ry, 0, h - 1))
            pts.append([px, py])
        cv2.fillConvexPoly(mask, cv2.convexHull(np.array(pts, dtype=np.int32)), 255)
    region = cv2.bitwise_and(mask, hull)
    if int((region > 0).sum()) < 16:
        region = mask if int((mask > 0).sum()) >= 16 else hull
    return region


def sbi_raw_mask(rgb: np.ndarray, sbi_mode: str) -> np.ndarray:
    """Hard region mask. Modes: "none" (empty), "full_face" (hull), anything else = multi-region."""
    h, w = rgb.shape[:2]
    if sbi_mode == "none":
        return np.zeros((h, w), dtype=np.uint8)
    hull = face_hull_mask(h, w)
    if sbi_mode == "full_face":
        return hull
    choice_val = random.random()
    if choice_val < 0.4:
        region = cv2.bitwise_and(hull, skin_mask(rgb))
        if int((region > 0).sum()) < max(16, (h * w) // 800):
            region = hull
        return region
    if choice_val < 0.7:
        return _ellipse_region(h, w, hull)
    return _box_or_polygon_region(h, w, hull)


def smooth_sbi_mask(region: np.ndarray) -> np.ndarray:
    """Erode or dilate then Gaussian-blur the hard region into a float32 alpha in [0, 1]."""
    kernel = np.ones((3, 3), dtype=np.uint8)
    if random.random() < 0.5:
        eroded = cv2.erode(region, kernel, iterations=random.randint(1, 2))
        if int((eroded > 0).sum()) >= 8:
            region = eroded
    else:
        region = cv2.dilate(region, kernel, iterations=random.randint(1, 2))
    blur_size = random.choice([5, 7, 9])
    blur = cv2.GaussianBlur(region.astype(np.float32), (blur_size, blur_size), 0)
    return np.clip(blur / 255.0, 0.0, 1.0).astype(np.float32)


def micro_affine(rgb_f: np.ndarray) -> np.ndarray:
    h, w = rgb_f.shape[:2]
    angle = random.uniform(-2.5, 2.5)
    scale = random.uniform(0.975, 1.025)
    tx = random.uniform(-3.0, 3.0)
    ty = random.uniform(-3.0, 3.0)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    return cv2.warpAffine(rgb_f, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def lab_jitter(rgb_u8: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] += random.uniform(-8.0, 8.0)
    lab[:, :, 1] += random.uniform(-5.0, 5.0)
    lab[:, :, 2] += random.uniform(-5.0, 5.0)
    lab_u8 = np.clip(lab, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(lab_u8, cv2.COLOR_LAB2RGB)


def _perturbed_copies(base: np.ndarray, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    copy1 = brightness_contrast_float(base, random.uniform(-0.06, 0.06), random.uniform(-0.10, 0.10))
    copy2 = micro_affine(base)
    if random.random() < 0.7:
        down_size = random.choice([64, 80, 96, 112, 144])
        if down_size < h or down_size < w:
            small = cv2.resize(copy2, (min(down_size, w), min(down_size, h)), interpolation=cv2.INTER_AREA)
            copy2 = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    copy2 = lab_jitter(np.clip(copy2, 0, 255).astype(np.uint8)).astype(np.float32)
    copy2 = brightness_contrast_float(copy2, random.uniform(-0.06, 0.06), random.uniform(-0.10, 0.10))
    return copy1, copy2


def generate_sbi_pair(rgb: np.ndarray, sbi_mode: str = "multi_region", real_on_real: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return (blended uint8 RGB, uint8 mask in {0, 255}).

    ``real_on_real`` blends two identical copies (a control with no real artefact) and returns an
    all-zero mask. ``sbi_mode == "none"`` returns the input unchanged with an empty mask.
    """
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    h, w = rgb.shape[:2]
    if sbi_mode == "none":
        return rgb.copy(), np.zeros((h, w), dtype=np.uint8)
    region = sbi_raw_mask(rgb, sbi_mode)
    alpha = smooth_sbi_mask(region)
    base = rgb.astype(np.float32)
    if real_on_real:
        copy1, copy2 = base.copy(), base.copy()
    else:
        copy1, copy2 = _perturbed_copies(base, h, w)
    alpha3 = alpha[:, :, None]
    out_rgb = np.clip((1.0 - alpha3) * copy1 + alpha3 * copy2, 0.0, 255.0).astype(np.uint8)
    if real_on_real:
        return out_rgb, np.zeros((h, w), dtype=np.uint8)
    return out_rgb, (alpha > 0.15).astype(np.uint8) * 255
