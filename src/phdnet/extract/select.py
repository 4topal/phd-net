"""Face selection per frame (ports of ``select_*`` in ``src_v3.extractor_v3``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple, Protocol

import numpy as np

from phdnet.extract.config import ExtractConfig
from phdnet.extract.detect import FaceDetection
from phdnet.registry import Registry


class SelectedFace(NamedTuple):
    detection: FaceDetection
    mask_overlap: float | None  # only set by the mask-guided selector


class FaceSelector(Protocol):
    """``select`` returns the faces to crop. An empty list means no usable detection.
    None means the frame is dropped by the selector's own rule (see ``MaskOverlapSelector``).
    ``mask`` is a reduced 0/255 mask; selectors with ``requires_mask`` must get one."""

    name: str
    requires_mask: bool

    def select(self, detections: Sequence[FaceDetection], mask: np.ndarray | None) -> list[SelectedFace] | None: ...


SELECTORS: Registry[type] = Registry("face selector")


@SELECTORS.register("largest")
class LargestSelector:
    """Largest box area; score breaks ties; the first one wins a remaining tie."""

    name = "largest"
    requires_mask = False

    @classmethod
    def from_config(cls, config: ExtractConfig) -> LargestSelector:
        return cls()

    def select(self, detections: Sequence[FaceDetection], mask: np.ndarray | None) -> list[SelectedFace] | None:
        if not detections:
            return []
        best = max(detections, key=lambda face: (float(face[0][2]) * float(face[0][3]), float(face[1])))
        return [SelectedFace(best, None)]


@SELECTORS.register("all")
class AllSelector:
    """Up to ``max_faces`` faces, highest score first (stable for equal scores)."""

    name = "all"
    requires_mask = False

    def __init__(self, max_faces: int = 8) -> None:
        self.max_faces = int(max_faces)

    @classmethod
    def from_config(cls, config: ExtractConfig) -> AllSelector:
        return cls(config.max_faces)

    def select(self, detections: Sequence[FaceDetection], mask: np.ndarray | None) -> list[SelectedFace] | None:
        if not detections:
            return []
        ranked = sorted(detections, key=lambda face: float(face[1]), reverse=True)
        return [SelectedFace(face, None) for face in ranked[: max(1, self.max_faces)]]


def mask_overlap(binary_mask: np.ndarray, bbox: Sequence[float]) -> float:
    """Fraction of the detection box (x, y, w, h) covered by the manipulation mask."""
    h, w = binary_mask.shape[:2]
    x0 = int(max(0, np.floor(float(bbox[0]))))
    y0 = int(max(0, np.floor(float(bbox[1]))))
    x1 = int(min(w, np.ceil(float(bbox[0]) + float(bbox[2]))))
    y1 = int(min(h, np.ceil(float(bbox[1]) + float(bbox[3]))))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float((binary_mask[y0:y1, x0:x1] > 0).mean())


@SELECTORS.register("mask_overlap")
class MaskOverlapSelector:
    """The detection (with landmarks) the manipulation mask covers most; the first wins ties.
    Returns None when no detection reaches ``min_overlap``: the manipulated face was not found."""

    name = "mask_overlap"
    requires_mask = True

    def __init__(self, min_overlap: float = 0.05) -> None:
        self.min_overlap = float(min_overlap)

    @classmethod
    def from_config(cls, config: ExtractConfig) -> MaskOverlapSelector:
        return cls(config.min_mask_overlap)

    def select(self, detections: Sequence[FaceDetection], mask: np.ndarray | None) -> list[SelectedFace] | None:
        if mask is None:
            raise ValueError("mask_overlap selector needs a mask")
        candidates = [face for face in detections if face[2] is not None]
        if not candidates:
            return None
        best: FaceDetection | None = None
        best_overlap = 0.0
        for face in candidates:
            overlap = mask_overlap(mask, face[0])
            if overlap > best_overlap:
                best, best_overlap = face, overlap
        if best is None or best_overlap < self.min_overlap:
            return None
        return [SelectedFace(best, best_overlap)]
