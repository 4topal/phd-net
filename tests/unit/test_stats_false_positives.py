"""How often the tests call two equally good models different when their samples are not independent."""

from __future__ import annotations

import numpy as np

from phdnet.eval.metrics.video import aggregate_videos
from phdnet.stats.bootstrap import paired_bootstrap
from phdnet.stats.delong import delong_test
from phdnet.stats.wilcoxon import wilcoxon_errors

TRIALS, VIDEOS, FRAMES = 200, 60, 16


def test_frame_level_delong_rejects_far_too_often():
    rng = np.random.default_rng(2024)
    video = np.repeat(np.arange(VIDEOS), FRAMES)
    label = np.repeat(np.arange(VIDEOS) % 2, FRAMES)
    frame_index = np.tile(np.arange(FRAMES), VIDEOS)
    rejected = {"frame": 0, "video": 0}
    for _ in range(TRIALS):
        shared = rng.normal(0, 1, VIDEOS)[video]  # the video is easy or hard for both models
        # Same distribution for both models, so the null hypothesis holds.
        a, b = (label + shared + rng.normal(0, 0.8, VIDEOS)[video] + rng.normal(0, 0.3, video.size) for _ in range(2))
        rejected["frame"] += delong_test(label, a, b).p_value < 0.05
        va, vb = (aggregate_videos(video, label, s, s, frame_index, "mean") for s in (a, b))
        rejected["video"] += delong_test(va.label, va.prob, vb.prob).p_value < 0.05
    rates = {k: v / TRIALS for k, v in rejected.items()}
    print(f"false positive rates at alpha=0.05: {rates}")
    assert rates["video"] <= 0.10
    assert rates["frame"] >= 0.40


def test_shared_identities_need_clusters_in_all_three_tests():
    """FF++ test layout: 70 identity pairs, each with 2 real and 8 fake videos."""
    rng = np.random.default_rng(7)
    cluster = np.repeat(np.arange(70), 10)
    label = np.tile([0, 0, 1, 1, 1, 1, 1, 1, 1, 1], 70)
    names = [f"{test} {unit}" for test in ("delong", "bootstrap", "wilcoxon") for unit in ("video", "cluster")]
    rejected = dict.fromkeys(names, 0)
    for _ in range(TRIALS):
        # Each model finds some identities harder than others, in both classes, but is equally good overall.
        a, b = (
            1 / (1 + np.exp(-(2 * label - 1) * (1 + rng.normal(0, 1, 70)[cluster]) - rng.normal(0, 1, label.size)))
            for _ in range(2)
        )
        for unit, clusters in (("video", None), ("cluster", cluster)):
            rejected[f"delong {unit}"] += delong_test(label, a, b, clusters=clusters).p_value < 0.05
            rejected[f"wilcoxon {unit}"] += wilcoxon_errors(label, a, b, clusters=clusters).p_value < 0.05
            rejected[f"bootstrap {unit}"] += paired_bootstrap(label, a, b, clusters=clusters, n_boot=300).p_value < 0.05
    rates = {k: v / TRIALS for k, v in rejected.items()}
    print(f"false positive rates at alpha=0.05: {rates}")
    for test in ("delong", "bootstrap", "wilcoxon"):
        assert rates[f"{test} cluster"] <= 0.11, test
        assert rates[f"{test} video"] >= 0.20, test
