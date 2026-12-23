"""Frame scores -> one score per video. New aggregators are registered, not branched on."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from phdnet.registry import Registry

# (values, group index per value, number of groups) -> one value per group; every group is non-empty.
Aggregator = Callable[[np.ndarray, np.ndarray, int], np.ndarray]
VIDEO_AGGREGATORS: Registry[Aggregator] = Registry("video aggregator")


@VIDEO_AGGREGATORS.register("mean")
def group_mean(values: np.ndarray, inverse: np.ndarray, n_groups: int) -> np.ndarray:
    return np.bincount(inverse, weights=values, minlength=n_groups) / np.bincount(inverse, minlength=n_groups)


def _sorted_groups(values: np.ndarray, inverse: np.ndarray, n_groups: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Values sorted within their group, plus each group's size and first position."""
    order = np.lexsort((values, inverse))
    counts = np.bincount(inverse, minlength=n_groups)
    return values[order], counts, np.cumsum(counts) - counts


@VIDEO_AGGREGATORS.register("median")
def group_median(values: np.ndarray, inverse: np.ndarray, n_groups: int) -> np.ndarray:
    ordered, counts, starts = _sorted_groups(values, inverse, n_groups)
    upper = ordered[starts + counts // 2]
    lower = ordered[starts + (counts - 1) // 2]
    return np.where(counts % 2 == 1, upper, 0.5 * (lower + upper))


@VIDEO_AGGREGATORS.register("max")
def group_max(values: np.ndarray, inverse: np.ndarray, n_groups: int) -> np.ndarray:
    ordered, counts, starts = _sorted_groups(values, inverse, n_groups)
    return ordered[starts + counts - 1]


@dataclass(frozen=True)
class VideoScores:
    video_key: np.ndarray  # sorted
    label: np.ndarray  # 1 if any frame of the video is fake
    prob: np.ndarray
    logit: np.ndarray
    n_frames: np.ndarray


def aggregate_videos(
    video_key: np.ndarray,
    label: np.ndarray,
    prob: np.ndarray,
    logit: np.ndarray,
    frame_index: np.ndarray,
    aggregator: str,
    multi_face_max: bool = False,
) -> VideoScores:
    """With ``multi_face_max`` the faces of one frame are first reduced to their maximum."""
    reduce = VIDEO_AGGREGATORS.get(aggregator)
    y = np.asarray(label, dtype=np.float64)
    p = np.asarray(prob, dtype=np.float64)
    z = np.asarray(logit, dtype=np.float64)
    keys, video = np.unique(np.asarray(video_key), return_inverse=True)
    video = video.ravel()
    if keys.size == 0:
        empty = np.empty(0)
        return VideoScores(keys, empty.astype(np.int64), empty, empty, empty.astype(np.int64))
    if multi_face_max:
        pairs, pair = np.unique(np.stack([video, np.asarray(frame_index, dtype=np.int64)], axis=1), axis=0, return_inverse=True)
        pair = pair.ravel()
        y, p, z = (group_max(values, pair, len(pairs)) for values in (y, p, z))
        video = pairs[:, 0]
    n = int(keys.size)
    return VideoScores(
        video_key=keys,
        label=(group_max(y, video, n) > 0.0).astype(np.int64),
        prob=reduce(p, video, n),
        logit=reduce(z, video, n),
        n_frames=np.bincount(video, minlength=n),
    )
