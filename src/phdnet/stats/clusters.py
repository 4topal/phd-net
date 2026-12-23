"""Units of independent observations for the video-level tests. New units are registered, not branched on."""

from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

from phdnet.registry import Registry

# (dataset, video_id, video_key), one entry per video -> cluster label per video
ClusterRule = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
CLUSTERS: Registry[ClusterRule] = Registry("cluster unit")

# "000" (a real, or a source) or "000_003" (target_source of a fake)
_FFPP_ID = re.compile(r"^(\d{3})(?:_(\d{3}))?$")


@CLUSTERS.register("video")
def by_video(dataset: np.ndarray, video_id: np.ndarray, video_key: np.ndarray) -> np.ndarray:
    return np.asarray(video_key)


@CLUSTERS.register("ffpp_identity")
def by_ffpp_identity(dataset: np.ndarray, video_id: np.ndarray, video_key: np.ndarray) -> np.ndarray:
    """Connected components of the source ids: all videos showing the same people fall together."""
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    sources = []
    for name, video in zip(np.asarray(dataset).tolist(), np.asarray(video_id).tolist()):
        match = _FFPP_ID.match(video)
        if match is None:
            raise ValueError(f"ffpp_identity needs FF++ video ids like '000' or '000_003', got {name}/{video!r}")
        first, second = match.group(1), match.group(2) or match.group(1)
        a, b = find(first), find(second)
        parent[max(a, b)] = min(a, b)
        sources.append(first)
    return np.array([find(s) for s in sources], dtype=str)
