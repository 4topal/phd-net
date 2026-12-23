"""Wilcoxon signed-rank test on a paired per-video error, so that the sign says which model is better.

The test assumes independent pairs. With ``clusters`` the pairs are the mean error differences of the clusters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wilcoxon

from phdnet.stats.delong import check_paired


@dataclass(frozen=True)
class WilcoxonResult:
    mean_error_a: float
    mean_error_b: float
    p_value: float
    n_nonzero: int  # pairs (videos, or clusters) whose errors differ


def squared_error(labels: np.ndarray, probs: np.ndarray) -> np.ndarray:
    return (np.asarray(probs, dtype=np.float64) - np.asarray(labels, dtype=np.float64)) ** 2


def wilcoxon_errors(
    labels: np.ndarray, probs_a: np.ndarray, probs_b: np.ndarray, *, clusters: np.ndarray | None = None
) -> WilcoxonResult:
    y, a, b = check_paired(labels, probs_a, probs_b)
    if not y.size:
        raise ValueError("no samples to compare")
    error_a, error_b = squared_error(y, a), squared_error(y, b)
    diff = error_a - error_b
    if clusters is not None:
        cluster = np.unique(np.asarray(clusters), return_inverse=True)[1].ravel()
        if cluster.size != diff.size:
            raise ValueError(f"{cluster.size} cluster labels for {diff.size} samples")
        diff = np.bincount(cluster, weights=diff) / np.bincount(cluster)
    nonzero = int(np.count_nonzero(diff))
    # scipy raises on all-zero differences; identical errors carry no evidence of a difference.
    p = float(wilcoxon(diff).pvalue) if nonzero else 1.0
    return WilcoxonResult(float(error_a.mean()), float(error_b.mean()), p, nonzero)
