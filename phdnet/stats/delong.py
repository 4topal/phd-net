"""DeLong's test for two correlated ROC AUCs on the same samples.

The test assumes independent samples. Frames of one video are not independent, so callers must pass
one score per video. Videos that share people are not independent either: ``clusters`` switches to the
clustered variance of Obuchowski (Biometrics 1997), which equals DeLong's when every cluster has one sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, rankdata

NAN = float("nan")


@dataclass(frozen=True)
class DelongResult:
    auc_a: float
    auc_b: float
    diff: float
    var_a: float
    var_b: float
    cov_ab: float
    z: float
    p_value: float
    reason: str | None = None


def check_paired(labels: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(labels, dtype=np.int64).ravel()
    a = np.asarray(scores_a, dtype=np.float64).ravel()
    b = np.asarray(scores_b, dtype=np.float64).ravel()
    if not y.size == a.size == b.size:
        raise ValueError(f"paired inputs differ in length: {y.size} labels, {a.size} and {b.size} scores")
    if not np.isin(y, (0, 1)).all() or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("labels must be 0/1 and scores finite")
    return y, a, b


def _components(scores: np.ndarray, positive: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """AUC and DeLong's structural components of the positives and the negatives (midranks)."""
    pos, neg = scores[positive], scores[~positive]
    m, n = pos.size, neg.size
    ranks = rankdata(np.concatenate([pos, neg]))
    v_pos = (ranks[:m] - rankdata(pos)) / n
    v_neg = 1.0 - (ranks[m:] - rankdata(neg)) / m
    auc = (float(ranks[:m].sum()) - m * (m + 1) / 2.0) / (m * n)
    return auc, v_pos, v_neg


def _clustered_covariance(
    pos: np.ndarray, neg: np.ndarray, aucs: np.ndarray, positive: np.ndarray, cluster: np.ndarray
) -> np.ndarray:
    """2x2 covariance of the two AUCs. ``pos``/``neg``: components [2, m] and [2, n]."""
    k = int(cluster.max()) + 1
    in_pos, in_neg = cluster[positive], cluster[~positive]

    def sums(values: np.ndarray, where: np.ndarray) -> np.ndarray:  # centred component sums [2, k]
        return np.stack([np.bincount(where, weights=v - auc, minlength=k) for v, auc in zip(values, aucs)])

    p, n = sums(pos, in_pos), sums(neg, in_neg)
    k_pos, k_neg = np.unique(in_pos).size, np.unique(in_neg).size
    m, count = in_pos.size, in_neg.size
    cross = p @ n.T / (m * count)
    return (
        k_pos / (k_pos - 1) * (p @ p.T) / m**2
        + k_neg / (k_neg - 1) * (n @ n.T) / count**2
        + k / (k - 1) * (cross + cross.T)
    )


def delong_test(
    labels: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray, *, clusters: np.ndarray | None = None
) -> DelongResult:
    y, a, b = check_paired(labels, scores_a, scores_b)
    cluster = None if clusters is None else np.unique(np.asarray(clusters), return_inverse=True)[1].ravel()
    if cluster is not None and cluster.size != y.size:
        raise ValueError(f"{cluster.size} cluster labels for {y.size} samples")
    positive = y == 1
    m, n = int(positive.sum()), int((~positive).sum())
    if m < 2 or n < 2:
        reason = "needs at least two real and two fake samples"
        return DelongResult(NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, reason)
    if cluster is not None and min(np.unique(cluster[positive]).size, np.unique(cluster[~positive]).size) < 2:
        reason = "needs real and fake samples in at least two clusters each"
        return DelongResult(NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, reason)
    auc_a, pos_a, neg_a = _components(a, positive)
    auc_b, pos_b, neg_b = _components(b, positive)
    if cluster is None or np.unique(cluster).size == y.size:
        cov = np.cov(np.stack([pos_a, pos_b])) / m + np.cov(np.stack([neg_a, neg_b])) / n
    else:
        cov = _clustered_covariance(
            np.stack([pos_a, pos_b]), np.stack([neg_a, neg_b]), np.array([auc_a, auc_b]), positive, cluster
        )
    var_a, var_b, cov_ab = float(cov[0, 0]), float(cov[1, 1]), float(cov[0, 1])
    diff = auc_a - auc_b
    variance = var_a + var_b - 2.0 * cov_ab
    reason = None
    if variance > 0.0:
        z = diff / math.sqrt(variance)
        p = float(2.0 * norm.sf(abs(z)))
    elif diff == 0.0:
        z, p = 0.0, 1.0
    else:  # e.g. a perfect model against a constant one: there is no variance to scale the difference by
        z, p, reason = NAN, NAN, "the variance of the AUC difference is zero"
    return DelongResult(auc_a, auc_b, diff, var_a, var_b, cov_ab, z, p, reason)
