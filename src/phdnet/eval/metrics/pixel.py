"""Localization metrics from per-frame mask statistics (groups and names of the reference code).

Tampered group: fake frames that have target pixels (a fake without an annotation has none).
Authentic group: every real frame. Image-level scores from the mask use all frames.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score

from phdnet.eval.metrics.common import NAN, undefined
from phdnet.eval.predictions import PIXEL_THRESHOLDS, PixelStats

_REPORT = PIXEL_THRESHOLDS.index(0.5)
TAMPERED_KEYS = (
    "dice_at_0.50", "iou_at_0.50", "miou_at_0.50", "pbca_at_0.50", "pa_at_0.50", "mpa_at_0.50",
    "boundary_f1_at_0.50", "pixel_auc", "best_f1", "best_f1_thresh", "dssim",
)
AUTHENTIC_KEYS = ("real_mask_mean_prob", "real_mask_fp_pixel_rate", "real_mask_max_prob_mean")
ALL_IMAGE_KEYS = ("image_auc_from_mask_mean", "image_auc_from_mask_top5pct", "image_f1_from_mask_mean")


def _ratio(numerator: np.ndarray, denominator: np.ndarray, empty: float) -> np.ndarray:
    """Element-wise ratio; ``empty`` where there is nothing to divide by (per-frame convention of the reference code)."""
    out = np.full(numerator.shape, empty, dtype=np.float64)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def _running_sum(values: np.ndarray) -> float:
    """Left-to-right sum, the order in which the reference accumulates over frames."""
    return float(np.cumsum(values, dtype=np.float64)[-1])


def histogram_auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """ROC AUC of binned scores (ties within a bin count one half); exact integer arithmetic."""
    pos = [int(v) for v in positive]
    neg = [int(v) for v in negative]
    total_pos, total_neg = sum(pos), sum(neg)
    if not total_pos or not total_neg:
        return NAN
    below = 0
    twice_wins = 0
    for p, n in zip(pos, neg):
        twice_wins += p * (2 * below + n)
        below += n
    return twice_wins / (2 * total_pos * total_neg)


def _tampered(stats: PixelStats) -> dict[str, Any]:
    result: dict[str, Any] = {"n_tampered": len(stats)}
    if len(stats) == 0:
        undefined(result, "no fake frames with target pixels", *TAMPERED_KEYS)
        return result
    pixels = stats.n_pixels.astype(np.int64)
    positive = stats.n_positive.astype(np.int64)
    tp_all = stats.true_positive.astype(np.int64)
    predicted = stats.predicted_positive.astype(np.int64)
    tp = tp_all[:, _REPORT]
    fp = predicted[:, _REPORT] - tp
    fn = positive - tp
    tn = pixels - tp - fp - fn
    iou = _ratio(tp, tp + fp + fn, 0.0)
    # Background IoU as the reference defines it: tn over everything that is not a true positive.
    background_iou = _ratio(tn, pixels - tp, 1.0)
    result["dice_at_0.50"] = float(np.mean(_ratio(2 * tp, 2 * tp + fp + fn, 0.0)))
    result["iou_at_0.50"] = float(np.mean(iou))
    result["miou_at_0.50"] = float(np.mean(0.5 * (iou + background_iou)))
    result["pbca_at_0.50"] = int((tp + tn).sum()) / int(pixels.sum())
    result["pa_at_0.50"] = float(np.mean((tp + tn) / pixels))
    result["mpa_at_0.50"] = float(np.mean(0.5 * (_ratio(tp, tp + fn, 0.0) + _ratio(tn, tn + fp, 1.0))))
    boundary = stats.boundary_f1[~np.isnan(stats.boundary_f1)]
    if boundary.size:
        result["boundary_f1_at_0.50"] = float(np.mean(boundary))
    else:
        undefined(result, "no target mask has a boundary", "boundary_f1_at_0.50")
    result["dssim"] = float(np.mean(stats.dssim))
    f1_means = []
    for column in range(len(PIXEL_THRESHOLDS)):
        true = tp_all[:, column]
        frame_f1 = _ratio(2 * true, predicted[:, column] + positive, 0.0)
        f1_means.append(_running_sum(frame_f1) / len(stats))
    best = int(np.argmax(f1_means))
    result["best_f1"] = float(f1_means[best])
    result["best_f1_thresh"] = float(PIXEL_THRESHOLDS[best])
    auc = histogram_auc(stats.hist_positive.sum(axis=0, dtype=np.int64), stats.hist_negative.sum(axis=0, dtype=np.int64))
    if np.isnan(auc):
        undefined(result, "every pixel belongs to one class", "pixel_auc")
    else:
        result["pixel_auc"] = auc
    return result


def _authentic(stats: PixelStats) -> dict[str, Any]:
    result: dict[str, Any] = {"n_authentic": len(stats)}
    if len(stats) == 0:
        undefined(result, "no real frames", *AUTHENTIC_KEYS)
        return result
    pixels = int(stats.n_pixels.sum(dtype=np.int64))
    result["real_mask_mean_prob"] = _running_sum(stats.prob_sum) / pixels
    result["real_mask_fp_pixel_rate"] = int(stats.predicted_positive[:, _REPORT].sum(dtype=np.int64)) / pixels
    result["real_mask_max_prob_mean"] = float(np.mean(stats.prob_max))
    return result


def _all_images(stats: PixelStats, fake: np.ndarray) -> dict[str, Any]:
    result: dict[str, Any] = {}
    if not (fake.any() and (~fake).any()):
        undefined(result, "needs both real and fake frames", *ALL_IMAGE_KEYS)
        return result
    labels = fake.astype(np.int64)
    mean_score = stats.prob_sum / stats.n_pixels
    result["image_auc_from_mask_mean"] = float(roc_auc_score(labels, mean_score))
    result["image_auc_from_mask_top5pct"] = float(roc_auc_score(labels, stats.prob_top5_mean))
    precision, recall, thresholds = precision_recall_curve(labels, mean_score)
    denominator = precision + recall
    f1 = np.zeros(precision.size)
    nonzero = denominator > 0
    f1[nonzero] = 2.0 * precision[nonzero] * recall[nonzero] / denominator[nonzero]
    result["image_f1_from_mask_mean"] = float(np.max(f1[: thresholds.size]))
    return result


def pixel_metrics(stats: PixelStats, label: np.ndarray) -> dict[str, Any]:
    fake = np.asarray(label) == 1
    if fake.shape != (len(stats),):
        raise ValueError(f"{fake.size} labels for {len(stats)} frames of pixel statistics")
    tampered = fake & (stats.n_positive > 0)
    return {
        "n_images": len(stats),
        "n_tampered": int(tampered.sum()),
        "n_authentic": int((~fake).sum()),
        "n_fake_without_target": int((fake & ~tampered).sum()),
        "threshold": 0.5,
        "tampered_only": _tampered(stats.select(tampered)),
        "authentic_only": _authentic(stats.select(~fake)),
        "all_images": _all_images(stats, fake),
    }
