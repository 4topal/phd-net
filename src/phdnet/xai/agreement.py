"""Agreement between two maps in [0, 1], and between the CAM methods of one image."""

from __future__ import annotations

import itertools
from typing import Any, Literal

import cv2
import numpy as np
from scipy.stats import spearmanr

from phdnet.xai.cam import is_flat
from phdnet.xai.context import ANALYSES, SampleAnalysis, SampleContext
from phdnet.xai.values import Undefined

FLAT_MAP = "a map is constant, so it ranks no pixel"
METRICS = ("pearson", "spearman", "ssim", "top20_iou")


def _constant(a: np.ndarray, b: np.ndarray) -> bool:
    return float(a.std()) < 1e-12 or float(b.std()) < 1e-12


def pearson(a: np.ndarray, b: np.ndarray) -> float | Undefined:
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    if _constant(a, b):
        return Undefined("correlation of a constant input")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a: np.ndarray, b: np.ndarray) -> float | Undefined:
    a, b = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    if _constant(a, b):
        return Undefined("correlation of a constant input")
    return float(spearmanr(a, b).statistic)


def ssim(a: np.ndarray, b: np.ndarray) -> float | Undefined:
    """Mean SSIM with an 11x11 Gaussian window (sigma 1.5), as ``compute_ssim_2d`` of the reference code."""
    if is_flat(a) and is_flat(b):
        return Undefined("both maps are constant: their similarity says nothing")
    a = np.clip(np.asarray(a, dtype=np.float32), 0.0, 1.0).astype(np.float64)
    b = np.clip(np.asarray(b, dtype=np.float32), 0.0, 1.0).astype(np.float64)
    c1, c2 = 0.01**2, 0.03**2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel)

    def mean(x: np.ndarray) -> np.ndarray:
        return cv2.filter2D(x, cv2.CV_64F, window, borderType=cv2.BORDER_REFLECT_101)

    mu_a, mu_b = mean(a), mean(b)
    mu_a_sq, mu_b_sq, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    var_a, var_b, cov = mean(a * a) - mu_a_sq, mean(b * b) - mu_b_sq, mean(a * b) - mu_ab
    numerator = (2.0 * mu_ab + c1) * (2.0 * cov + c2)
    denominator = (mu_a_sq + mu_b_sq + c1) * (var_a + var_b + c2)
    return float(np.mean(numerator / np.maximum(denominator, 1e-15)))


def iou(a: np.ndarray, b: np.ndarray) -> float | Undefined:
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return Undefined("both binary maps are empty")
    return float(np.logical_and(a, b).sum()) / float(union)


def dice(a: np.ndarray, b: np.ndarray) -> float | Undefined:
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    total = float(a.sum() + b.sum())
    if total == 0:
        return Undefined("both binary maps are empty")
    return float(2.0 * np.logical_and(a, b).sum()) / total


def top_mask(values: np.ndarray, fraction: float = 0.2) -> np.ndarray:
    flat = np.asarray(values, dtype=np.float32).ravel()
    k = max(1, min(flat.size, int(round(fraction * flat.size))))
    mask = np.zeros(flat.size, dtype=bool)
    mask[np.argpartition(flat, -k)[-k:]] = True
    return mask.reshape(np.shape(values))


def top20_iou(a: np.ndarray, b: np.ndarray) -> float | Undefined:
    if is_flat(a) or is_flat(b):
        return Undefined(FLAT_MAP)
    return iou(top_mask(a), top_mask(b))


def pair_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float | Undefined]:
    return {"pearson": pearson(a, b), "spearman": spearman(a, b), "ssim": ssim(a, b), "top20_iou": top20_iou(a, b)}


@ANALYSES.register("method_agreement")
class MethodAgreement(SampleAnalysis):
    """Mean over all pairs of CAM methods; a mean is given only when every pair is defined."""

    kind: Literal["method_agreement"] = "method_agreement"

    def __call__(self, context: SampleContext) -> dict[str, Any]:
        cams = context.clean.cams
        pairs = {f"{a}_{b}": pair_metrics(cams[a], cams[b]) for a, b in itertools.combinations(context.cam_names, 2)}
        if not pairs:
            reason = Undefined("needs at least two CAM methods")
            return dict.fromkeys(METRICS, reason)
        out: dict[str, Any] = {}
        for name in METRICS:
            values = [pair[name] for pair in pairs.values()]
            missing = [v for v in values if isinstance(v, Undefined)]
            out[name] = Undefined(missing[0].reason) if missing else float(np.mean(values))
        out["pairs"] = pairs
        return out
