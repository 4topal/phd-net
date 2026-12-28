"""Detection metrics of binary scores (definitions of phdnet.training.metrics)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from phdnet.eval.metrics.common import NAN, undefined

FPR_TARGETS = {"tpr_at_fpr_1e-1": 0.10, "tpr_at_fpr_5e-2": 0.05, "tpr_at_fpr_1e-2": 0.01, "tpr_at_fpr_1e-3": 0.001}
_ONE_CLASS = "needs both real and fake samples"
_LOG_CLIP = 1e-7
_CURVE_POINTS = 512


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Overflow-safe two-branch sigmoid; used wherever logits are rescaled by a temperature."""
    z = np.atleast_1d(np.asarray(z, dtype=np.float64))
    out = np.empty(z.shape, dtype=np.float64)
    positive = z >= 0.0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def _arrays(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.shape != s.shape:
        raise ValueError(f"{y.size} labels but {s.size} scores")
    if not np.isfinite(s).all() or not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0/1 and scores finite")
    return y, s


def _has_both(y: np.ndarray) -> bool:
    return bool((y == 0).any() and (y == 1).any())


def equal_error_rate(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """(EER, threshold) by linear interpolation of the ROC crossing; NaN for a single class."""
    y, s = _arrays(labels, scores)
    if not _has_both(y):
        return NAN, NAN
    fpr, tpr, thresholds = roc_curve(y, s, drop_intermediate=False)
    diff = fpr - (1.0 - tpr)
    # The curve ends at (1, 1), so the difference always reaches +1, and it starts at -1.
    i = int(np.nonzero(diff >= 0.0)[0][0])
    d1 = float(diff[i - 1])
    d2 = float(diff[i])
    t = 0.0 if d1 - d2 == 0.0 else d1 / (d1 - d2)
    eer = float(fpr[i - 1] + t * (fpr[i] - fpr[i - 1]))
    low, high = thresholds[i - 1], thresholds[i]
    if np.isfinite(low) and np.isfinite(high):
        threshold = float(low + t * (high - low))
    else:  # the first ROC point has an infinite threshold
        threshold = float(high if np.isfinite(high) else low)
    return eer, threshold


def _interpolate_tpr(fpr: np.ndarray, tpr: np.ndarray, target: float) -> float:
    if target <= fpr[0]:
        return float(tpr[0])
    if target >= fpr[-1]:
        return float(tpr[-1])
    i = int(np.searchsorted(fpr, target, side="left"))
    if fpr[i] == target:
        while i + 1 < fpr.size and fpr[i + 1] == target:
            i += 1
        return float(tpr[i])
    weight = (target - fpr[i - 1]) / (fpr[i] - fpr[i - 1])
    return float(tpr[i - 1] + weight * (tpr[i] - tpr[i - 1]))


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    y, s = _arrays(labels, scores)
    result: dict[str, Any] = {}
    if not _has_both(y):
        undefined(result, _ONE_CLASS, *FPR_TARGETS)
        return result
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    return {key: _interpolate_tpr(fpr, tpr, target) for key, target in FPR_TARGETS.items()}


def probability_errors(labels: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> dict[str, Any]:
    """Log loss, Brier score, ECE and MCE with equal-width bins on [0, 1]."""
    y_int, p = _arrays(labels, probs)
    result: dict[str, Any] = {}
    if y_int.size == 0:
        undefined(result, "no samples", "log_loss", "brier_score", "ece", "mce")
        return result
    y = y_int.astype(np.float64)
    p = np.clip(p, 0.0, 1.0)
    clipped = np.clip(p, _LOG_CLIP, 1.0 - _LOG_CLIP)
    index = np.clip(np.floor(p * n_bins).astype(np.int64), 0, n_bins - 1)
    counts = np.bincount(index, minlength=n_bins).astype(np.float64)
    filled = counts > 0
    accuracy = np.zeros(n_bins)
    confidence = np.zeros(n_bins)
    accuracy[filled] = np.bincount(index, weights=y, minlength=n_bins)[filled] / counts[filled]
    confidence[filled] = np.bincount(index, weights=p, minlength=n_bins)[filled] / counts[filled]
    gap = np.abs(accuracy - confidence)
    result["log_loss"] = float(-np.mean(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped)))
    result["brier_score"] = float(np.mean((p - y) ** 2))
    result["ece"] = float(np.sum(counts * gap) / float(y.size))
    result["mce"] = float(np.max(gap[filled]))
    return result


def threshold_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    y, p = _arrays(labels, probs)
    predicted = p >= float(threshold)
    tp = int(np.count_nonzero(predicted & (y == 1)))
    fp = int(np.count_nonzero(predicted & (y == 0)))
    tn = int(np.count_nonzero(~predicted & (y == 0)))
    fn = int(np.count_nonzero(~predicted & (y == 1)))
    result: dict[str, Any] = {"threshold": float(threshold), "tp": tp, "fp": fp, "tn": tn, "fn": fn}
    if y.size:
        result["acc"] = float((tp + tn) / y.size)
    else:
        undefined(result, "no samples", "acc")
    precision = recall = specificity = NAN
    if tp + fp:
        precision = result["precision"] = tp / (tp + fp)
    else:
        undefined(result, "nothing is predicted fake", "precision")
    if tp + fn:
        recall = result["recall"] = tp / (tp + fn)
        # tp == 0 gives F1 0 even when precision is undefined (2tp / (2tp + fp + fn)).
        result["f1"] = 2.0 * precision * recall / (precision + recall) if tp else 0.0
    else:
        undefined(result, "no fake samples", "recall", "f1")
    if tn + fp:
        specificity = result["specificity"] = tn / (tn + fp)
    else:
        undefined(result, "no real samples", "specificity")
    if (tp + fn) and (tn + fp):
        result["balanced_acc"] = 0.5 * (recall + specificity)
    else:
        undefined(result, _ONE_CLASS, "balanced_acc")
    denominator = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    if denominator > 0.0:
        result["mcc"] = (tp * tn - fp * fn) / denominator
    else:
        undefined(result, "a row or column of the confusion matrix is empty", "mcc")
    return result


def _subsample(values: np.ndarray) -> list[float]:
    values = np.asarray(values, dtype=np.float64).ravel()
    if values.size > _CURVE_POINTS:
        values = values[np.unique(np.round(np.linspace(0, values.size - 1, _CURVE_POINTS)).astype(np.int64))]
    # The first ROC threshold is infinite; JSON has no infinity.
    return [float(v) if math.isfinite(v) else NAN for v in values.astype(np.float32)]


def curves(labels: np.ndarray, probs: np.ndarray) -> dict[str, list[float]]:
    """ROC and precision-recall points, thinned to at most 512 each; empty for a single class."""
    y, p = _arrays(labels, probs)
    if not _has_both(y):
        return {k: [] for k in ("roc_fpr", "roc_tpr", "roc_thresholds", "pr_precision", "pr_recall")}
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    precision, recall, _ = precision_recall_curve(y, p)
    return {
        "roc_fpr": _subsample(fpr),
        "roc_tpr": _subsample(tpr),
        "roc_thresholds": _subsample(thresholds),
        "pr_precision": _subsample(precision),
        "pr_recall": _subsample(recall),
    }


def binary_metrics(
    labels: np.ndarray,
    probs: np.ndarray,
    *,
    logits: np.ndarray | None = None,
    val_threshold: float = 0.5,
    eer_threshold: float | None = None,
    temperature: float | None = None,
    with_curves: bool = False,
) -> dict[str, Any]:
    y, p = _arrays(labels, probs)
    n_fake = int(np.count_nonzero(y == 1))
    result: dict[str, Any] = {"n_samples": int(y.size), "n_real": int(y.size) - n_fake, "n_fake": n_fake}
    if y.size:
        result["real_ratio"] = result["n_real"] / int(y.size)
    else:
        undefined(result, "no samples", "real_ratio")
    if _has_both(y):
        result["auc"] = float(roc_auc_score(y, p))
        result["ap"] = float(average_precision_score(y, p))
        result["eer"], result["eer_threshold_internal"] = equal_error_rate(y, p)
    else:
        undefined(result, _ONE_CLASS, "auc", "ap", "eer", "eer_threshold_internal")
    result["tpr_at_fpr"] = tpr_at_fpr(y, p)
    calibration = probability_errors(y, p)
    if logits is not None and temperature is not None:
        if not temperature > 0.0:
            raise ValueError(f"temperature must be positive, got {temperature}")
        scaled = probability_errors(y, sigmoid(np.asarray(logits, dtype=np.float64).ravel() / temperature))
        for key in ("log_loss", "brier_score", "ece", "mce"):
            calibration[f"calibrated_{key}"] = scaled[key]
        calibration.get("reasons", {}).update({f"calibrated_{k}": v for k, v in scaled.get("reasons", {}).items()})
    result["calibration"] = calibration
    result["at_0.50"] = threshold_metrics(y, p, 0.5)
    result["at_val_thresh"] = threshold_metrics(y, p, val_threshold)
    if eer_threshold is not None:
        result["at_eer_thresh"] = threshold_metrics(y, p, eer_threshold)
    if with_curves:
        result["curves"] = curves(y, p)
    return result
