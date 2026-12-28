"""Per-frame statistics of predicted masks, from which every pixel metric is computed later.

The definitions are those of ``compute_pixel_localization_metrics`` in the reference code, taken one frame at a
time. The frames of a batch are processed in a thread pool: NumPy and OpenCV release the GIL in the
heavy parts.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from phdnet.eval.predictions import PIXEL_BINS, PIXEL_THRESHOLDS, PixelStats

_MAX_PIXELS = int(np.iinfo(np.uint16).max)  # one histogram bin may hold every pixel of a frame
# More threads than this contend with OpenCV's own pool and get slower.
_WORKERS = max(1, min(4, os.cpu_count() or 1))
_BAND_KERNEL = np.ones((5, 5), dtype=np.uint8)
_REPORT_THRESHOLD = 0.5


def _float32_threshold(threshold: float) -> np.float32:
    """Smallest float32 >= threshold, so float32 comparisons decide exactly like float64 ones."""
    value = np.float32(threshold)
    if float(value) < threshold:
        value = np.nextafter(value, np.float32(np.inf))
    return value


def _ssim_window() -> np.ndarray:
    kernel = cv2.getGaussianKernel(11, 1.5)
    return np.outer(kernel, kernel)


_WINDOW = _ssim_window()
_THRESHOLDS = tuple(_float32_threshold(t) for t in PIXEL_THRESHOLDS)


def _filtered(image: np.ndarray) -> np.ndarray:
    return cv2.filter2D(image, cv2.CV_64F, _WINDOW, borderType=cv2.BORDER_REFLECT_101)


def compute_ssim(prob: np.ndarray, target: np.ndarray) -> float:
    """SSIM of two 2D float64 maps in [0, 1]; same value as ``compute_ssim_2d`` of the reference code.

    For an empty target every filtered term that involves it is exactly zero, so three of the five
    filter passes are skipped.
    """
    c1 = 0.01**2
    c2 = 0.03**2
    mu_a = _filtered(prob)
    mu_a_sq = mu_a * mu_a
    sigma_a_sq = _filtered(prob * prob) - mu_a_sq
    if target.any():
        mu_b = _filtered(target)
        mu_b_sq = mu_b * mu_b
        mu_ab = mu_a * mu_b
        sigma_b_sq = _filtered(target * target) - mu_b_sq
        sigma_ab = _filtered(prob * target) - mu_ab
    else:
        mu_b_sq = mu_ab = sigma_b_sq = sigma_ab = 0.0
    numerator = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    denominator = (mu_a_sq + mu_b_sq + c1) * (sigma_a_sq + sigma_b_sq + c2)
    value = float(np.mean(numerator / np.maximum(denominator, 1e-15)))
    return value if math.isfinite(value) else float("nan")


def _band(binary: np.ndarray) -> np.ndarray:
    return cv2.morphologyEx(binary.view(np.uint8), cv2.MORPH_GRADIENT, _BAND_KERNEL) > 0


def boundary_f1(predicted: np.ndarray, target: np.ndarray) -> float:
    """F1 between the 5x5 gradient bands of two bool maps; NaN when the target has no boundary."""
    if not target.any():
        return float("nan")
    band_target = _band(target)
    n_target = int(np.count_nonzero(band_target))
    if n_target == 0:
        return float("nan")
    band_predicted = _band(predicted)
    n_predicted = int(np.count_nonzero(band_predicted))
    overlap = int(np.count_nonzero(band_target & band_predicted))
    precision = (overlap / n_predicted) if n_predicted > 0 else 0.0
    recall = overlap / n_target
    return (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0


def _frame_stats(prob: np.ndarray, target: np.ndarray, out: PixelStats, row: int) -> None:
    """Fill row ``row`` of the preallocated statistics."""
    flat = prob.ravel()
    truth = target.ravel()
    for column, threshold in enumerate(_THRESHOLDS):
        above = flat >= threshold
        out.predicted_positive[row, column] = np.count_nonzero(above)
        out.true_positive[row, column] = np.count_nonzero(above & truth)

    # Multiplying a float32 in [0, 1] by 256 is exact; the last bin is closed.
    codes = np.minimum((flat * np.float32(PIXEL_BINS)).astype(np.int32), PIXEL_BINS - 1)
    codes += truth * np.int32(PIXEL_BINS)
    histogram = np.bincount(codes, minlength=2 * PIXEL_BINS)
    out.hist_negative[row] = histogram[:PIXEL_BINS]
    out.hist_positive[row] = histogram[PIXEL_BINS:]

    values = flat.astype(np.float64)
    top = max(1, int(math.ceil(0.05 * values.size)))
    out.n_positive[row] = np.count_nonzero(truth)
    out.prob_sum[row] = values.sum()
    out.prob_max[row] = values.max()
    out.prob_top5_mean[row] = np.partition(values, values.size - top)[-top:].mean()

    ssim = compute_ssim(values.reshape(prob.shape), target.astype(np.float64))
    out.dssim[row] = (1.0 - ssim) / 2.0
    out.boundary_f1[row] = boundary_f1(prob >= _float32_threshold(_REPORT_THRESHOLD), target)


def compute_pixel_stats(prob: np.ndarray, target: np.ndarray) -> PixelStats:
    """Statistics of a batch: ``prob`` float32 [B, H, W] in [0, 1], ``target`` bool [B, H, W]."""
    if prob.dtype != np.float32 or prob.ndim != 3:
        raise ValueError(f"prob must be float32 [B, H, W], got {prob.dtype} {prob.shape}")
    if target.dtype != np.bool_ or target.shape != prob.shape:
        raise ValueError(f"target must be bool of shape {prob.shape}, got {target.dtype} {target.shape}")
    batch, height, width = prob.shape
    pixels = height * width
    if not 0 < pixels <= _MAX_PIXELS:
        raise ValueError(f"a mask needs 1..{_MAX_PIXELS} pixels, got {height}x{width}")
    prob = np.ascontiguousarray(np.nan_to_num(prob, nan=0.0, posinf=1.0, neginf=0.0))
    if batch and (prob.min() < 0.0 or prob.max() > 1.0):
        raise ValueError("mask probabilities must lie in [0, 1]")
    target = np.ascontiguousarray(target)

    def counts() -> np.ndarray:
        return np.empty((batch, len(PIXEL_THRESHOLDS)), dtype=np.int32)

    out = PixelStats(
        n_pixels=np.full(batch, pixels, dtype=np.int32),
        n_positive=np.empty(batch, dtype=np.int32),
        true_positive=counts(),
        predicted_positive=counts(),
        boundary_f1=np.empty(batch),
        dssim=np.empty(batch),
        prob_sum=np.empty(batch),
        prob_max=np.empty(batch),
        prob_top5_mean=np.empty(batch),
        hist_positive=np.empty((batch, PIXEL_BINS), dtype=np.uint16),
        hist_negative=np.empty((batch, PIXEL_BINS), dtype=np.uint16),
    )
    if batch > 1:
        with ThreadPoolExecutor(max_workers=min(_WORKERS, batch)) as pool:
            list(pool.map(_frame_stats, prob, target, [out] * batch, range(batch)))
    elif batch:
        _frame_stats(prob[0], target[0], out, 0)
    return out
