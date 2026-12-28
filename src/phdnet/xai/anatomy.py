"""Fixed anatomical regions of the 5-point aligned 224 px face, and the evidence inside each."""

from __future__ import annotations

from typing import Any, Literal

import cv2
import numpy as np

from phdnet.xai.cam import SIZE
from phdnet.xai.context import ANALYSES, NO_FREQUENCY, NO_MASK_HEAD, NO_PHASE, SampleAnalysis, SampleContext
from phdnet.xai.values import Undefined

# (top, bottom, left, right) as fractions of the image; CANONICAL_FACE_REGIONS_224 of the reference code.
FACE_REGIONS = {
    "eyes": (0.40, 0.54, 0.28, 0.72),
    "nose": (0.52, 0.69, 0.42, 0.58),
    "mouth": (0.68, 0.83, 0.34, 0.66),
    "forehead": (0.18, 0.40, 0.28, 0.72),
    "cheeks_jaw": (0.44, 0.87, 0.16, 0.84),
    "central_face": (0.36, 0.84, 0.28, 0.72),
}
BACKGROUND = "background_border"  # everything outside central_face


def region_mask(name: str, shape: tuple[int, int] = (SIZE, SIZE)) -> np.ndarray:
    if name == BACKGROUND:
        return ~region_mask("central_face", shape)
    top, bottom, left, right = FACE_REGIONS[name]
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    mask[int(round(top * height)) : int(round(bottom * height)), int(round(left * width)) : int(round(right * width))] = True
    return mask


def energy_share(cam: np.ndarray, mask: np.ndarray) -> float | Undefined:
    total = float(cam.sum())
    if total <= 1e-12:
        return Undefined("CAM is empty")
    return float(cam[mask].sum()) / total


def _chroma_channel(phase_map: np.ndarray | None, parts_phase: str | None) -> np.ndarray | Undefined:
    if parts_phase is None or phase_map is None:
        return Undefined(NO_PHASE)
    if phase_map.shape[0] != 3:
        return Undefined(f"the {parts_phase} phase map has no chromatic channel")
    channel = phase_map[2].astype(np.float32)
    if channel.shape != (SIZE, SIZE):
        channel = cv2.resize(channel, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    return channel


@ANALYSES.register("anatomy")
class AnatomicalEvidence(SampleAnalysis):
    """Regions overlap and differ in size, so shares do not add up to one across all of them
    (central_face and background_border do)."""

    kind: Literal["anatomy"] = "anatomy"

    def __call__(self, context: SampleContext) -> dict[str, Any]:
        clean, cam, parts = context.clean, context.cam, context.predictor.parts
        channel = _chroma_channel(clean.phase_map, parts.phase)
        regions: dict[str, Any] = {}
        for name in (*FACE_REGIONS, BACKGROUND):
            mask = region_mask(name)
            regions[name] = {
                "area_frac": float(mask.mean()),
                "cam_energy_share": energy_share(cam, mask),
                "mean_cam": float(np.mean(cam[mask])),
                "qpc_ch2_dispersion": channel if isinstance(channel, Undefined) else float(np.std(channel[mask])),
                "mean_mask_prob": Undefined(NO_MASK_HEAD) if clean.mask_prob is None else float(np.mean(clean.mask_prob[mask])),
            }
        total = float(cam.sum())
        dominant: str | Undefined = Undefined("CAM is empty")
        if total > 1e-12:
            dominant = max(regions, key=lambda name: regions[name]["cam_energy_share"])
        return {
            "prob_fake": clean.prob,
            "her_global": Undefined(NO_FREQUENCY) if clean.her is None else clean.her,
            "cam_total_energy": total,
            "dominant_region": dominant,
            "regions": regions,
        }
