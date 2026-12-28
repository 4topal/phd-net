"""Geometry of the contrastive embedding (definitions of the reference ``compute_embedding_geometry``)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from phdnet.eval.metrics.common import NAN, undefined

_COSINE_KEYS = ("real_real_cos_mean", "real_real_cos_std", "fake_fake_cos_mean", "real_fake_cos_mean", "cosine_separation_gap")
_BINARY_KEYS = ("silhouette_binary", "davies_bouldin_binary", "calinski_harabasz_binary")
_MULTI_KEYS = ("silhouette_multiclass", "davies_bouldin_multiclass")


def _pair_cosine_moments(x: np.ndarray) -> tuple[float, float]:
    """Mean and std of the cosine over all distinct pairs of unit rows, without the n x n matrix."""
    n = x.shape[0]
    if n < 2:
        return NAN, NAN
    total = np.sum(x, axis=0)
    gram = x.T @ x if x.shape[1] <= n else x @ x.T
    first = (float(np.dot(total, total)) - float(n)) / (n * (n - 1.0))
    second = (float(np.sum(gram * gram)) - float(n)) / (n * (n - 1.0))
    return float(first), float(math.sqrt(max(second - first * first, 0.0)))


def _stratified_sample(key: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Sorted indices of ``size`` rows, each stratum in proportion (largest remainder)."""
    rng = np.random.default_rng(seed)
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    quota = counts.astype(np.float64) * (size / float(counts.sum()))
    targets = np.floor(quota).astype(np.int64)
    remaining = size - int(targets.sum())
    if remaining > 0:
        targets[np.argsort(-(quota - targets), kind="stable")[:remaining]] += 1
    order = np.argsort(inverse, kind="stable")
    starts = np.cumsum(counts) - counts
    picked = []
    for start, count, want in zip(starts, counts, targets):
        if want > 0:
            segment = order[start : start + count]
            picked.append(segment[rng.choice(segment.size, size=min(int(want), segment.size), replace=False)])
    return np.sort(np.concatenate(picked))


def embedding_geometry(
    embedding: np.ndarray,
    label: np.ndarray,
    manipulation: np.ndarray,
    max_samples: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    x = np.asarray(embedding, dtype=np.float64)
    y = np.asarray(label, dtype=np.int64).ravel()
    man = np.asarray(manipulation).ravel()
    if x.ndim != 2 or x.shape[0] != y.size or man.size != y.size:
        raise ValueError(f"embedding {x.shape} does not match {y.size} labels / {man.size} manipulations")
    finite = np.all(np.isfinite(x), axis=1)
    x, y, man = x[finite], y[finite], man[finite]
    result: dict[str, Any] = {"n_samples": int(x.shape[0])}
    unit = x / np.maximum(np.linalg.norm(x, axis=1), 1e-12)[:, None]
    if x.shape[0] > max_samples > 0:
        codes = np.unique(man, return_inverse=True)[1].ravel()
        keep = _stratified_sample(y * (int(codes.max()) + 1) + codes, max_samples, seed)
        unit, y, man = unit[keep], y[keep], man[keep]
    real, fake = unit[y == 0], unit[y == 1]
    result.update(n_used=int(unit.shape[0]), n_real=int(real.shape[0]), n_fake=int(fake.shape[0]))

    result["real_real_cos_mean"], result["real_real_cos_std"] = _pair_cosine_moments(real)
    result["fake_fake_cos_mean"] = _pair_cosine_moments(fake)[0]
    if real.shape[0] and fake.shape[0]:
        result["real_fake_cos_mean"] = float(
            np.dot(np.sum(real, axis=0), np.sum(fake, axis=0)) / (real.shape[0] * fake.shape[0])
        )
    else:
        result["real_fake_cos_mean"] = NAN
    result["cosine_separation_gap"] = (
        0.5 * (result["real_real_cos_mean"] + result["fake_fake_cos_mean"]) - result["real_fake_cos_mean"]
    )
    missing = [key for key in _COSINE_KEYS if math.isnan(result[key])]
    if missing:
        undefined(result, "too few real or fake embeddings", *missing)

    classes = np.unique(y).size
    if classes >= 2 and unit.shape[0] > classes:
        result["silhouette_binary"] = float(silhouette_score(unit, y, metric="cosine"))
        result["davies_bouldin_binary"] = float(davies_bouldin_score(unit, y))
        result["calinski_harabasz_binary"] = float(calinski_harabasz_score(unit, y))
    else:
        undefined(result, "needs two classes and more samples than classes", *_BINARY_KEYS)

    groups = np.unique(man).size
    result["n_manipulation_classes"] = int(groups)
    if groups >= 2 and unit.shape[0] > groups:
        result["silhouette_multiclass"] = float(silhouette_score(unit, man, metric="cosine"))
        result["davies_bouldin_multiclass"] = float(davies_bouldin_score(unit, man))
    else:
        undefined(result, "needs two manipulations and more samples than manipulations", *_MULTI_KEYS)
    return result
