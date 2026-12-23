"""Frame sampling and reading (same fallbacks as ``src_v3.extractor_v3``)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


class FrameSource(Protocol):
    """The part of ``cv2.VideoCapture`` used here."""

    def grab(self) -> bool: ...

    def retrieve(self) -> tuple[bool, np.ndarray | None]: ...

    def read(self) -> tuple[bool, np.ndarray | None]: ...


def uniform_frame_indices(total_frames: int, num_frames: int) -> list[int]:
    """``num_frames`` evenly spread indices over ``total_frames`` (all frames when fewer)."""
    total_frames = int(total_frames)
    num_frames = int(num_frames)
    if total_frames <= 0 or num_frames <= 0:
        return []
    if total_frames <= num_frames:
        return list(range(total_frames))
    spaced = np.round(np.linspace(0, total_frames - 1, num_frames)).astype(np.int64)
    return [int(index) for index in np.unique(spaced)]


def read_frames_at(cap: FrameSource, frame_indices: Iterable[int]) -> dict[int, np.ndarray]:
    """Sequentially grab up to the largest index and keep the requested frames."""
    frames: dict[int, np.ndarray] = {}
    targets = sorted({int(index) for index in frame_indices})
    if not targets:
        return frames
    pointer = -1
    for target in targets:
        if target < pointer:
            continue
        while pointer < target:
            if not cap.grab():
                return frames
            pointer += 1
        grabbed, frame = cap.retrieve()
        if grabbed and frame is not None and frame.size > 0:
            frames[target] = frame
    return frames


def read_first_frames(cap: FrameSource, max_frames: int) -> dict[int, np.ndarray]:
    frames: dict[int, np.ndarray] = {}
    index = 0
    while index < max_frames:
        grabbed, frame = cap.read()
        if not grabbed:
            break
        if frame is not None and frame.size > 0:
            frames[index] = frame
        index += 1
    return frames


@dataclass(frozen=True)
class SampledFrames:
    """Frames of one video; ``readable`` is False when the file could not be opened at all."""

    frames: dict[int, np.ndarray]
    readable: bool


def sample_video(video_path: Path, num_frames: int) -> SampledFrames:
    """Uniformly sampled frames; falls back to the first ``num_frames`` when seeking yields none."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return SampledFrames({}, readable=False)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: dict[int, np.ndarray] = {}
    if total_frames > 0:
        frames = read_frames_at(cap, uniform_frame_indices(total_frames, num_frames))
    cap.release()
    if not frames:
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            frames = read_first_frames(cap, num_frames)
        cap.release()
    return SampledFrames(frames, readable=True)


def read_mask_frames(mask_video_path: Path, frame_indices: Iterable[int]) -> dict[int, np.ndarray] | None:
    """Mask frames at ``frame_indices``; None when the mask video cannot be opened."""
    targets = sorted({int(index) for index in frame_indices})
    cap = cv2.VideoCapture(str(mask_video_path))
    if not cap.isOpened():
        return None
    frames: dict[int, np.ndarray] = {}
    mask_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if mask_total > 0:
        frames = read_frames_at(cap, targets)
    if not frames:
        cap.release()
        cap = cv2.VideoCapture(str(mask_video_path))
        if cap.isOpened():
            frames = read_first_frames(cap, targets[-1] + 1)
    cap.release()
    return frames
