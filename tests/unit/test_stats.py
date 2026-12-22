from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy.stats import norm, t as student_t
from sklearn.metrics import roc_auc_score

from phdnet.stats.bootstrap import cluster_index, paired_bootstrap, weighted_auc
from phdnet.stats.clusters import CLUSTERS
from phdnet.stats.delong import delong_test
from phdnet.stats.multiple import holm
from phdnet.stats.seeds import SeedsError, aggregate_seeds, main as seeds_main, summarize
from phdnet.stats.wilcoxon import wilcoxon_errors


def _two_models(n: int = 60, seed: int = 0, ties: bool = True):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 2
    a = y * 1.2 + rng.normal(0, 1, n)
    b = y * 0.4 + rng.normal(0, 1, n)
    return (y, np.round(a, 1), np.round(b, 1)) if ties else (y, a, b)


def test_delong_against_pairwise_definition():
    y, a, b = _two_models()
    result = delong_test(y, a, b)
    kernels = [(s[y == 1][:, None] > s[y == 0][None, :]) + 0.5 * (s[y == 1][:, None] == s[y == 0][None, :])
               for s in (a, b)]
    v10 = np.stack([k.mean(axis=1) for k in kernels])
    v01 = np.stack([k.mean(axis=0) for k in kernels])
    cov = np.cov(v10) / v10.shape[1] + np.cov(v01) / v01.shape[1]
    z = (kernels[0].mean() - kernels[1].mean()) / math.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    assert result.auc_a == pytest.approx(roc_auc_score(y, a), abs=1e-12)
    assert result.z == pytest.approx(z, abs=1e-10)
    assert result.p_value == pytest.approx(2 * norm.sf(abs(z)), abs=1e-10)


def test_delong_agrees_with_a_permutation_test():
    y, a, b = _two_models(n=120, seed=3, ties=False)
    rng = np.random.default_rng(1)
    observed = roc_auc_score(y, a) - roc_auc_score(y, b)
    null = []
    for _ in range(1500):
        swap = rng.random(y.size) < 0.5  # under H0 the two scores of a sample are exchangeable
        null.append(roc_auc_score(y, np.where(swap, b, a)) - roc_auc_score(y, np.where(swap, a, b)))
    permutation_p = np.mean(np.abs(null) >= abs(observed))
    assert delong_test(y, a, b).p_value == pytest.approx(permutation_p, abs=0.02)


def test_identical_and_degenerate_scores():
    y, a, _ = _two_models()
    same = delong_test(y, a, a.copy())
    assert (same.diff, same.z, same.p_value) == (0.0, 0.0, 1.0)
    boot = paired_bootstrap(y, a, a.copy(), n_boot=200)
    assert (boot.diff, boot.diff_low, boot.diff_high, boot.p_value) == (0.0, 0.0, 0.0, 1.0)
    assert wilcoxon_errors(y, a * 0 + 0.3, a * 0 + 0.3).p_value == 1.0
    perfect = delong_test(y, y.astype(float), np.zeros(y.size))
    assert math.isnan(perfect.p_value) and "variance" in perfect.reason
    one_class = delong_test(np.ones(5), np.arange(5.0), np.arange(5.0))
    assert math.isnan(one_class.p_value) and one_class.reason
    assert math.isnan(paired_bootstrap(np.ones(5), np.arange(5.0), np.arange(5.0)).diff)


def test_weighted_auc_equals_repeating_the_samples():
    y, a, _ = _two_models(n=30)
    weights = np.random.default_rng(2).integers(0, 4, (20, y.size))
    expected = [roc_auc_score(np.repeat(y, w), np.repeat(a, w)) for w in weights]
    np.testing.assert_allclose(weighted_auc(y, a, weights), expected, atol=1e-12)


def test_cluster_index_keeps_first_appearance_order():
    np.testing.assert_array_equal(cluster_index(np.array(["b", "a", "b", "c"])), [0, 1, 0, 2])


def test_cluster_bootstrap_is_wider_with_correlated_clusters():
    rng = np.random.default_rng(0)
    clusters = np.repeat(np.arange(30), 8)
    y = np.tile(np.arange(8) % 2, 30)
    sign = 2 * y - 1
    # How well model a separates depends on the identity; model b is the same everywhere.
    a = sign * rng.normal(0.5, 1.5, 30)[clusters] + rng.normal(0, 0.5, y.size)
    b = sign * 0.5 + rng.normal(0, 0.5, y.size)
    naive = paired_bootstrap(y, a, b, n_boot=800)
    clustered = paired_bootstrap(y, a, b, clusters=clusters, n_boot=800)
    assert naive.stratified and not clustered.stratified and clustered.n_clusters == 30
    assert clustered.diff == naive.diff
    assert clustered.diff_high - clustered.diff_low > 1.5 * (naive.diff_high - naive.diff_low)


def test_wilcoxon_reports_the_direction():
    y = np.arange(40) % 2
    good = np.where(y == 1, 0.9, 0.1) + np.linspace(-0.05, 0.05, 40)
    result = wilcoxon_errors(y, good, np.full(40, 0.5))
    assert result.mean_error_a < result.mean_error_b and result.p_value < 1e-6


def test_holm_worked_example():
    # sorted 0.005, 0.01, 0.03, 0.04 times 4, 3, 2, 1 -> 0.02, 0.03, 0.06, max(0.06, 0.04)
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    adjusted = holm([0.6, float("nan"), 0.7])
    np.testing.assert_allclose(adjusted[[0, 2]], [1.0, 1.0])
    assert math.isnan(adjusted[1])


def test_ffpp_identity_clusters():
    ids = np.array(["000", "000_003", "003_000", "003", "010_005", "005", "007"])
    labels = CLUSTERS.get("ffpp_identity")(np.full(7, "ffpp"), ids, ids)
    assert labels.tolist() == ["000"] * 4 + ["005", "005", "007"]
    with pytest.raises(ValueError, match="FF\\+\\+ video ids"):
        CLUSTERS.get("ffpp_identity")(np.array(["celebdf"]), np.array(["id0_0001"]), np.array(["k"]))


def test_summarize_one_two_five_seeds():
    one = summarize([0.9])
    assert one["n"] == 1 and one["mean"] == 0.9 and math.isnan(one["ci95_low"]) and one["reason"]
    two = summarize([0.90, 0.94])
    half = student_t.ppf(0.975, 1) * np.std([0.90, 0.94], ddof=1) / math.sqrt(2)
    assert two["ci95_high"] == pytest.approx(0.92 + half)
    five = summarize([1.0, 2.0, 3.0, 4.0, 5.0])
    assert (five["n"], five["mean"]) == (5, 3.0)
    assert five["sd"] == pytest.approx(math.sqrt(2.5))
    assert five["ci95_high"] - five["mean"] == pytest.approx(2.7764451 * math.sqrt(0.5), rel=1e-6)
    partial = summarize([0.5, None, 0.7])
    assert (partial["n"], partial["n_seeds"]) == (2, 3)


def _metrics_file(folder, auc, sha, dice=None):
    folder.mkdir(parents=True)
    data = {
        "benchmark": "ffpp_c23", "checkpoint_sha256": sha, "frames_sha256": "f", "perturbation": {"kind": "none"},
        "calibration": {"status": "calibrated", "frame": {"temperature": 2.0}},
        "video": {"mean": {"auc": auc, "curves": {"roc_fpr": [0.0]}}},
        "frame": {"calibration": {"ece": 0.1}},
        "pixel": {"tampered_only": {"dice_at_0.50": dice}},
    }
    (folder / "metrics.json").write_text(json.dumps(data), encoding="utf-8")


def test_seeds_reads_nested_and_dotted_keys(tmp_path):
    for i, auc in enumerate((0.90, 0.92)):
        _metrics_file(tmp_path / f"seed{i}", auc, f"sha{i}", dice=None)
    runs = [tmp_path / "seed0", tmp_path / "seed1"]
    metrics = aggregate_seeds(runs)["benchmarks"]["ffpp_c23"]
    assert metrics["video.mean.auc"]["mean"] == pytest.approx(0.91)
    assert metrics["frame.calibration.ece"]["n"] == 2
    assert metrics["pixel.tampered_only.dice_at_0.50"]["n"] == 0
    assert not any(k.startswith("calibration.") or "curves" in k for k in metrics)
    assert seeds_main(["--runs", *map(str, runs), "--out", str(tmp_path / "out")]) == 0
    text = (tmp_path / "out" / "seeds.md").read_text(encoding="utf-8")
    assert "| ffpp_c23 | video.mean.auc | 2 | 0.9100 |" in text
    assert "| ffpp_c23 | pixel.tampered_only.dice_at_0.50 | 0 | – |" in text
    with pytest.raises(SeedsError, match="no metric file has"):
        aggregate_seeds(runs, ["video.mean.typo"])
    with pytest.raises(SeedsError, match="same checkpoint"):
        aggregate_seeds([runs[0], runs[0]])


def test_clustered_delong_equals_delong_for_single_sample_clusters_and_repeated_data():
    rng = np.random.default_rng(3)
    y = np.repeat([0, 1], 25)
    a, b = y + rng.normal(0, 1, 50), y + rng.normal(0, 1.2, 50)
    plain = delong_test(y, a, b)
    assert delong_test(y, a, b, clusters=np.arange(50)) == plain
    # The same videos five times carry no new information: the clustered test must not gain certainty.
    repeated = [np.repeat(v, 5) for v in (y, a, b, np.arange(50))]
    clustered = delong_test(*repeated[:3], clusters=repeated[3])
    for field in ("auc_a", "auc_b", "var_a", "var_b", "cov_ab", "z", "p_value"):
        assert getattr(clustered, field) == pytest.approx(getattr(plain, field), rel=1e-9), field
    assert delong_test(*repeated[:3]).p_value < plain.p_value
    assert "clusters" in delong_test(y, a, b, clusters=y).reason


def test_clustered_wilcoxon_tests_the_cluster_means():
    y = np.array([1, 0, 1, 0, 1, 0])
    a, b = np.array([0.9, 0.2, 0.8, 0.1, 0.7, 0.4]), np.full(6, 0.5)
    result = wilcoxon_errors(y, a, b, clusters=np.array(["p", "p", "q", "q", "r", "r"]))
    assert result.n_nonzero == 3 and result.p_value == pytest.approx(0.25)  # exact test, three pairs, one sign
    assert result.mean_error_a == wilcoxon_errors(y, a, b).mean_error_a


def test_bootstrap_p_value_is_never_zero():
    y = np.repeat([0, 1], 40)
    result = paired_bootstrap(y, y + 0.0, 1.0 - y, n_boot=99)
    assert result.p_value == pytest.approx(2 / 100)
