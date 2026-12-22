"""Why DeLong runs on videos: two equally good models, frames correlated within their video."""

from __future__ import annotations

import numpy as np

from phdnet.eval.metrics.video import aggregate_videos
from phdnet.stats.delong import delong_test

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
