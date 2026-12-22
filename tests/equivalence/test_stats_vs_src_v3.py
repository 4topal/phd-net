"""phdnet.stats against delong_roc_test and paired_bootstrap_ci of src_v3/metrics_v3.

Intentional differences:
* if the variance of the AUC difference is zero but the AUCs differ, DeLong reports NaN with a reason
  (src_v3: z = 0, p = 1);
* the AUCs of the bootstrap replicates are computed from resampling weights instead of one sklearn call
  per replicate (same random stream and replicates; equal to rounding error).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from phdnet.stats.bootstrap import paired_bootstrap
from phdnet.stats.delong import delong_test


@pytest.fixture
def v3(reference):
    return reference("metrics_v3")


def _scores(seed: int, n: int, ties: bool, fake_share: float):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fake_share).astype(np.int64)
    a = 1.0 / (1.0 + np.exp(-(rng.normal(0, 1.2, n) + 2.0 * y - 1.0)))
    b = 1.0 / (1.0 + np.exp(-(rng.normal(0, 1.5, n) + 1.5 * y - 0.7)))
    return (y, np.round(a, 1), np.round(b, 1)) if ties else (y, a, b)


CASES = [(0, 80, False, 0.5), (1, 300, True, 0.7), (2, 57, False, 0.2), (3, 280, True, 0.5)]


@pytest.mark.parametrize("case", CASES)
def test_delong(v3, case):
    y, a, b = _scores(*case)
    ours, theirs = delong_test(y, a, b), v3.delong_roc_test(y, a, b)
    for mine, key in (("auc_a", "auc_a"), ("auc_b", "auc_b"), ("diff", "auc_diff"), ("var_a", "var_a"),
                      ("var_b", "var_b"), ("cov_ab", "cov_ab"), ("z", "z_stat"), ("p_value", "p_value")):
        assert getattr(ours, mine) == pytest.approx(theirs[key], rel=1e-12, abs=1e-15), mine


def test_delong_zero_variance_is_an_intentional_difference(v3):
    y = np.arange(20) % 2
    ours, theirs = delong_test(y, y.astype(float), np.zeros(20)), v3.delong_roc_test(y, y.astype(float), np.zeros(20))
    assert theirs["p_value"] == 1.0 and math.isnan(ours.p_value)


@pytest.mark.parametrize("case", CASES)
def test_paired_bootstrap(v3, case):
    y, a, b = _scores(*case)
    ours = paired_bootstrap(y, a, b, n_boot=400, seed=42)
    theirs = v3.paired_bootstrap_ci(y, a, b, n_boot=400, seed=42)
    assert ours.auc_a == pytest.approx(theirs["observed"], abs=1e-12)
    assert ours.auc_b == pytest.approx(theirs["observed_b"], abs=1e-12)
    assert ours.diff_low == pytest.approx(theirs["diff_ci95_low"], abs=1e-12)
    assert ours.diff_high == pytest.approx(theirs["diff_ci95_high"], abs=1e-12)
    # Replicates that differ by exactly zero in one implementation may be 1e-16 in the other.
    assert ours.p_value == pytest.approx(theirs["p_value"], abs=0.02)
