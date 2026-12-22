"""ArcFace 5-point alignment, mask warping and mask reducers (ports of ``src_v3.extractor_v3``)."""

from __future__ import annotations

from typing import Protocol

import cv2
import numpy as np

from phdnet.registry import Registry

ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class MaskReducer(Protocol):
    """Turns a decoded mask video frame into a 2-D 0/255 uint8 mask."""

    name: str

    def reduce(self, mask_frame: np.ndarray) -> np.ndarray: ...


MASK_REDUCERS: Registry[MaskReducer] = Registry("mask reducer")


def binarize(gray: np.ndarray) -> np.ndarray:
    return (gray >= 128).astype(np.uint8) * 255


class GrayReducer:
    """BGR/BGRA -> grey, then threshold at 128 (``src_v3._binarize_mask``)."""

    name = "gray"

    def reduce(self, mask_frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(mask_frame)
        if arr.ndim == 3:
            if arr.shape[2] == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
            elif arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
            else:
                arr = arr[:, :, 0]
        elif arr.ndim != 2:
            raise ValueError(f"mask must be 2D or 3D, got shape {arr.shape}")
        return binarize(arr)


class MaxReducer:
    """Brightest channel, then threshold. Coloured masks (FFIW-10K draws magenta, grey ~118) survive."""

    name = "max"

    def reduce(self, mask_frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(mask_frame)
        if arr.ndim == 3:
            arr = arr.max(axis=2)
        return GrayReducer().reduce(arr)


MASK_REDUCERS.register("gray")(GrayReducer())
MASK_REDUCERS.register("max")(MaxReducer())


def estimate_align_affine(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    matrix = None
    try:
        matrix, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    except cv2.error:
        matrix = None
    if matrix is None:
        try:
            matrix, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC)
        except cv2.error:
            matrix = None
    if matrix is None:
        return None
    matrix = np.asarray(matrix, dtype=np.float64).reshape(2, 3)
    if not np.all(np.isfinite(matrix)):
        return None
    return matrix


def fallback_square_affine(src: np.ndarray, out_w: int, out_h: int, scale: float) -> np.ndarray:
    min_x = float(np.min(src[:, 0]))
    max_x = float(np.max(src[:, 0]))
    min_y = float(np.min(src[:, 1]))
    max_y = float(np.max(src[:, 1]))
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    side = max(span_x, span_y) * max(float(scale), 1e-3)
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0
    zoom = min(out_w, out_h) / side
    matrix = np.zeros((2, 3), dtype=np.float64)
    matrix[0, 0] = zoom
    matrix[1, 1] = zoom
    matrix[0, 2] = out_w / 2.0 - zoom * center_x
    matrix[1, 2] = out_h / 2.0 - zoom * center_y
    return matrix


def align_crop(
    img_bgr: np.ndarray,
    landmarks_5pt: np.ndarray,
    out_size: tuple[int, int] = (256, 256),
    scale: float = 1.3,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Warp ``img_bgr`` onto the ArcFace template; ``mask`` is a reduced 0/255 mask warped with it.

    Returns (aligned face, aligned mask or None, 2x3 affine matrix).
    """
    out_w = int(out_size[0])
    out_h = int(out_size[1])
    if out_w <= 0 or out_h <= 0:
        raise ValueError(f"out_size must be positive, got {out_size}")
    if float(scale) <= 0.0:
        raise ValueError(f"scale must be positive, got {scale}")
    src = np.asarray(landmarks_5pt, dtype=np.float64)
    if src.size != 10:
        raise ValueError(f"landmarks_5pt must hold 5 xy points, got shape {src.shape}")
    src = src.reshape(5, 2)
    dst = np.array(ARCFACE_DST_112, dtype=np.float64, copy=True).reshape(5, 2)
    dst[:, 0] = dst[:, 0] * (out_w / 112.0)
    dst[:, 1] = dst[:, 1] * (out_h / 112.0)
    margin_rate = float(scale) - 1.0
    x_margin = out_w * margin_rate / 2.0
    y_margin = out_h * margin_rate / 2.0
    dst[:, 0] = (dst[:, 0] + x_margin) * (out_w / (out_w + 2.0 * x_margin))
    dst[:, 1] = (dst[:, 1] + y_margin) * (out_h / (out_h + 2.0 * y_margin))
    matrix = estimate_align_affine(src, dst)
    if matrix is None:
        matrix = fallback_square_affine(src, out_w, out_h, float(scale))
    aligned_face = cv2.warpAffine(
        img_bgr, matrix, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    )
    aligned_mask = None
    if mask is not None:
        if mask.ndim != 2:
            raise ValueError(f"mask must be a reduced 2-D array, got shape {mask.shape}")
        aligned_mask = cv2.warpAffine(
            mask, matrix, (out_w, out_h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
    return aligned_face, aligned_mask, matrix
