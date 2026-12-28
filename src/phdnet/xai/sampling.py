"""Seeded choice of frames, identical to ``_load_real_samples`` of the reference for the same seed."""

from __future__ import annotations

import random
from collections.abc import Sequence

from phdnet.data.schema import FrameRecord

GROUPS = ("real", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")


def group_of(record: FrameRecord) -> str:
    return "real" if record.label == 0 else record.manipulation


def select_frames(
    records: Sequence[FrameRecord], groups: Sequence[str], per_group: int, seed: int
) -> list[tuple[str, FrameRecord]]:
    """``per_group`` videos of each group and one random frame per video."""
    by_group: dict[str, dict[str, list[FrameRecord]]] = {}
    for record in records:
        by_group.setdefault(group_of(record), {}).setdefault(record.video_id, []).append(record)
    rng = random.Random(seed)  # one stream for all groups: the group order is part of the selection
    chosen = []
    for group in groups:
        videos = by_group.get(group, {})
        if len(videos) < per_group:
            raise ValueError(f"group {group!r} has {len(videos)} videos, {per_group} requested")
        video_ids = sorted(videos)
        rng.shuffle(video_ids)
        for video_id in video_ids[:per_group]:
            frames = sorted(videos[video_id], key=lambda r: r.frame_index)
            chosen.append((group, rng.choice(frames)))
    return chosen
