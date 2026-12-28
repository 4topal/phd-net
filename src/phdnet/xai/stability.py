"""Does the CAM stay put when the image is mildly degraded?

The degraded image is an 8-bit image, the same as in the robustness evaluation.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
from pydantic import Field, field_validator

from phdnet.eval.perturb import Perturbation, parse_perturbation
from phdnet.xai.agreement import pair_metrics
from phdnet.xai.alignment import border_fraction
from phdnet.xai.cam import explain
from phdnet.xai.context import ANALYSES, SampleAnalysis, SampleContext
from phdnet.xai.values import Undefined

# Level 3 noise, level 2 blur and level 3 JPEG of the reference PERTURBATION_PARAMS (counted from 0).
DEFAULT_PERTURBATIONS = {
    "GNC": {"kind": "gaussian_noise", "variance": 0.01, "seed_tag": "GNC3"},
    "GB": {"kind": "gaussian_blur", "kernel": 13},
    "JPEG": {"kind": "jpeg", "quality": 35},
}


def to_uint8_image(rgb: torch.Tensor) -> np.ndarray:
    """[1, 3, H, W] tensor that holds uint8 / 255 back to the HxWx3 image."""
    return np.ascontiguousarray((rgb[0].cpu().numpy() * 255.0).round().astype(np.uint8).transpose(1, 2, 0))


def perturb_tensor(rgb: torch.Tensor, perturbation: Perturbation) -> torch.Tensor:
    out = perturbation(to_uint8_image(rgb)).astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(out.transpose(2, 0, 1)))[None].to(rgb.device)


def _difference(a: float | Undefined, b: float | Undefined) -> float | Undefined:
    for value in (a, b):
        if isinstance(value, Undefined):
            return value
    return a - b


@ANALYSES.register("stability")
class PerturbationStability(SampleAnalysis):
    kind: Literal["stability"] = "stability"
    perturbations: dict[str, dict[str, Any]] = Field(default_factory=lambda: dict(DEFAULT_PERTURBATIONS), min_length=1)

    @field_validator("perturbations")
    @classmethod
    def _parsable(cls, value):
        for spec in value.values():
            parse_perturbation(spec)
        return value

    def __call__(self, context: SampleContext) -> dict[str, Any]:
        clean, cam = context.clean, context.cam
        out: dict[str, Any] = {"clean_prob": clean.prob}
        for name, spec in self.perturbations.items():
            image = perturb_tensor(context.rgb, parse_perturbation(spec))
            phase_map = context.predictor.phase_map(image)
            result = explain(context.predictor, image, (context.primary_cam,), phase_map=phase_map)
            other = result.cams[context.primary_cam]
            metrics = pair_metrics(cam, other)
            out[name] = {
                "ecs_ssim": metrics["ssim"],
                "ecs_pearson": metrics["pearson"],
                "ecs_top20_iou": metrics["top20_iou"],
                "border_shift": _difference(border_fraction(other), border_fraction(cam)),
                "prob_shift": result.prob - clean.prob,
                "prob": result.prob,
            }
        return out
