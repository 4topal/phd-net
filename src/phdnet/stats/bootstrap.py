"""Paired percentile bootstrap of the AUC difference, resampling whole clusters.

A resample is a vector of integer weights (how often each cluster was drawn), so the AUCs of all
replicates are computed at once from one sort per model. If every cluster holds one class only
(videos, or single samples) the draw is stratified by class, which with singleton clusters is the
scheme of ``phdnet.training.metrics.paired_bootstrap_ci`` including its random stream. Clusters that mix
classes (source identities) are drawn from all clusters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from phdnet.stats.delong import NAN, check_paired

_CHUNK = 256  # replicates per block; bounds memory for large benchmarks


@dataclass(frozen=True)
class BootstrapResult:
    auc_a: float
    auc_b: float
    diff: float
    diff_low: float
    diff_high: float
    p_value: float
    n_boot_valid: int
    n_clusters: int
    stratified: bool
    reason: str | None = None


def weighted_auc(labels: np.ndarray, scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AUC (ties count half) for every row of ``weights`` [B, N]; NaN where a class has no weight."""
    order = np.argsort(scores, kind="stable")
    ordered = scores[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])  # first position of each tie group
    positive = labels[order].astype(np.float64)
    out = np.empty(len(weights), dtype=np.float64)
    for first in range(0, len(weights), _CHUNK):
        w = weights[first : first + _CHUNK][:, order].astype(np.float64)
        pos = np.add.reduceat(w * positive, starts, axis=1)
        neg = np.add.reduceat(w * (1.0 - positive), starts, axis=1)
        below = np.cumsum(neg, axis=1) - neg
        numerator = (pos * (below + 0.5 * neg)).sum(axis=1)
        denominator = pos.sum(axis=1) * neg.sum(axis=1)
        out[first : first + _CHUNK] = np.divide(
            numerator, denominator, out=np.full(len(w), NAN), where=denominator > 0
        )
    return out


def cluster_index(clusters: np.ndarray) -> np.ndarray:
    """Cluster ids 0..K-1 numbered by first appearance."""
    _, first, inverse = np.unique(np.asarray(clusters), return_index=True, return_inverse=True)
    rank = np.empty(first.size, dtype=np.int64)
    rank[np.argsort(first)] = np.arange(first.size)
    return rank[inverse.ravel()]


def draw_weights(labels: np.ndarray, cluster: np.ndarray, n_boot: int, seed: int) -> tuple[np.ndarray, bool]:
    """(sample weights [n_boot, N], whether the draw was stratified by class)."""
    k = int(cluster.max()) + 1
    fakes = np.bincount(cluster, weights=labels, minlength=k)
    sizes = np.bincount(cluster, minlength=k)
    pure = bool(np.all((fakes == 0) | (fakes == sizes)))
    strata = [np.flatnonzero(fakes > 0), np.flatnonzero(fakes == 0)] if pure else [np.arange(k)]
    strata = [s for s in strata if s.size]
    rng = np.random.default_rng(seed)
    counts = np.empty((n_boot, k), dtype=np.int64)
    for r in range(n_boot):
        drawn = np.concatenate([s[rng.integers(0, s.size, s.size)] for s in strata])
        counts[r] = np.bincount(drawn, minlength=k)
    return counts[:, cluster], pure


def paired_bootstrap(
    labels: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    *,
    clusters: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 42,
) -> BootstrapResult:
    """95% interval of AUC(a) - AUC(b). ``clusters=None``: every sample is its own cluster."""
    y, a, b = check_paired(labels, scores_a, scores_b)
    cluster = np.arange(y.size) if clusters is None else cluster_index(clusters)
    if cluster.size != y.size:
        raise ValueError(f"{cluster.size} cluster labels for {y.size} samples")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    n_clusters = int(cluster.max()) + 1 if y.size else 0
    if not ((y == 0).any() and (y == 1).any()):
        reason = "needs both real and fake samples"
        return BootstrapResult(NAN, NAN, NAN, NAN, NAN, NAN, 0, n_clusters, False, reason)
    ones = np.ones((1, y.size))
    auc_a, auc_b = float(weighted_auc(y, a, ones)[0]), float(weighted_auc(y, b, ones)[0])
    weights, stratified = draw_weights(y, cluster, n_boot, seed)
    diffs = weighted_auc(y, a, weights) - weighted_auc(y, b, weights)
    diffs = diffs[np.isfinite(diffs)]
    if not diffs.size:
        reason = "no resample contains both classes"
        return BootstrapResult(auc_a, auc_b, auc_a - auc_b, NAN, NAN, NAN, 0, n_clusters, stratified, reason)
    low, high = np.percentile(diffs, (2.5, 97.5))
    # The observed sample counts as one more draw: a finite bootstrap cannot support p = 0.
    tail = min(int(np.count_nonzero(diffs <= 0.0)), int(np.count_nonzero(diffs >= 0.0)))
    p = min(1.0, 2.0 * (tail + 1) / (diffs.size + 1))
    return BootstrapResult(
        auc_a, auc_b, auc_a - auc_b, float(low), float(high), p, int(diffs.size), n_clusters, stratified
    )
