"""High-frequency energy ratio of real versus fake frames."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from phdnet.eval.metrics.common import NAN, undefined


def cohens_d(first: np.ndarray, second: np.ndarray) -> float:
    """(mean(first) - mean(second)) / pooled standard deviation; NaN when that is undefined."""
    a = np.asarray(first, dtype=np.float64).ravel()
    b = np.asarray(second, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0 or a.size + b.size < 3:
        return NAN
    va = float(np.var(a, ddof=1)) if a.size > 1 else 0.0
    vb = float(np.var(b, ddof=1)) if b.size > 1 else 0.0
    pooled = math.sqrt(((a.size - 1.0) * va + (b.size - 1.0) * vb) / (a.size + b.size - 2.0))
    if pooled <= 0.0:
        return NAN
    return (float(np.mean(a)) - float(np.mean(b))) / pooled


def her_stats(her: np.ndarray, label: np.ndarray) -> dict[str, Any]:
    """``cohens_d`` is real minus fake, as in the reference code. Frames without a finite HER are left out."""
    values = np.asarray(her, dtype=np.float64).ravel()
    y = np.asarray(label, dtype=np.int64).ravel()
    if values.shape != y.shape:
        raise ValueError(f"{values.size} HER values for {y.size} labels")
    finite = np.isfinite(values)
    values, y = values[finite], y[finite]
    groups = {"real": values[y == 0], "fake": values[y == 1]}
    result: dict[str, Any] = {"num_real": int(groups["real"].size), "num_fake": int(groups["fake"].size)}
    for name, group in groups.items():
        if group.size:
            result[f"{name}_mean"] = float(group.mean())
            result[f"{name}_std"] = float(group.std())
        else:
            undefined(result, f"no {name} frames", f"{name}_mean", f"{name}_std")
    d = cohens_d(groups["real"], groups["fake"])
    if math.isnan(d):
        undefined(result, "needs both classes, three frames and a non-zero spread", "cohens_d")
    else:
        result["cohens_d"] = d
    return result
