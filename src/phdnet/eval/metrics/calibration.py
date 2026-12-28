"""Decision thresholds and the temperature fitted on validation scores (definitions of the reference code)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import precision_recall_curve, roc_curve

from phdnet.eval.metrics.binary import equal_error_rate, sigmoid
from phdnet.eval.metrics.common import NAN

# Fitted thresholds are kept away from 0 and 1 so a saturated val set cannot produce a useless one.
THRESHOLD_RANGE = (0.05, 0.95)
TEMPERATURE_RANGE = (0.05, 10.0)
THRESHOLD_NAMES = ("youden", "eer", "f1_opt")


def fit_temperature(labels: np.ndarray, logits: np.ndarray) -> float:
    """Temperature minimising the log loss; NaN when it is not identifiable."""
    y = np.asarray(labels, dtype=np.float64).ravel()
    z = np.asarray(logits, dtype=np.float64).ravel()
    if y.size < 2 or np.unique(y).size < 2 or np.all(z == z[0]):
        return NAN

    def nll(temperature: float) -> float:
        probs = np.clip(sigmoid(z / max(float(temperature), 1e-12)), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs)))

    result = minimize_scalar(nll, bounds=TEMPERATURE_RANGE, method="bounded")
    if not result.success:
        raise RuntimeError(f"temperature fit did not converge: {result.message}")
    return float(np.clip(float(result.x), *TEMPERATURE_RANGE))


def fit_thresholds(labels: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Youden, EER and best-F1 thresholds; all NaN for a single class."""
    y = np.asarray(labels, dtype=np.int64).ravel()
    p = np.asarray(probs, dtype=np.float64).ravel()
    if y.size < 2 or np.unique(y).size < 2:
        return {name: NAN for name in THRESHOLD_NAMES}
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    finite = np.isfinite(thresholds)
    youden = float(thresholds[finite][int(np.argmax((tpr - fpr)[finite]))])
    precision, recall, pr_thresholds = precision_recall_curve(y, p)
    denominator = precision + recall
    f1 = np.zeros(precision.size)
    nonzero = denominator > 0
    f1[nonzero] = 2.0 * precision[nonzero] * recall[nonzero] / denominator[nonzero]
    f1_opt = float(pr_thresholds[int(np.argmax(f1[: pr_thresholds.size]))])
    found = {"youden": youden, "eer": equal_error_rate(y, p)[1], "f1_opt": f1_opt}
    return {name: float(np.clip(value, *THRESHOLD_RANGE)) for name, value in found.items()}
