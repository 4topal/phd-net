"""What an analysis gets to see: the model wrapper, one sample and its shared forward results."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn as nn

from phdnet.config import ConfigError, StrictModel, validate_config
from phdnet.models.config import ModelConfig
from phdnet.registry import Registry
from phdnet.xai.cam import CleanForward, explain

NO_PHASE = "model has no phase input"
NO_FREQUENCY = "model has no frequency branch"
NO_MASK_HEAD = "model has no localisation head"
NO_FUSION = "model has no spatial-frequency fusion"


@dataclass(frozen=True)
class ModelParts:
    """Which parts the model has, so that a missing one is reported and never filled with zeros."""

    phase: str | None = None
    frequency: str | None = None
    fusion: bool = False
    mask_head: bool = False

    @classmethod
    def from_config(cls, config: ModelConfig) -> ModelParts:
        return cls(
            phase=config.phase,
            frequency=None if config.frequency is None else config.frequency.kind,
            fusion=config.fusion is not None,
            mask_head=config.localization is not None,
        )


class Predictor:
    def __init__(self, model: nn.Module, parts: ModelParts, device: str | torch.device = "cpu", batch_size: int = 16) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.parts = parts
        self.batch_size = batch_size

    def replace_model(self, model: nn.Module) -> Predictor:
        return Predictor(model, self.parts, self.device, self.batch_size)

    def phase_map(self, rgb: torch.Tensor) -> torch.Tensor | None:
        """The quaternion phase map is the slowest step, so callers compute it once per image."""
        if self.parts.phase is None:
            return None
        with torch.no_grad():
            return self.model.preprocessor.qpc(rgb.to(self.device))

    def probabilities(self, images: torch.Tensor, **inputs: torch.Tensor) -> np.ndarray:
        """P(fake) of [N, 3, H, W] images as float64 [N]; ``inputs`` are per-image model inputs."""
        out = []
        with torch.no_grad():
            for start in range(0, len(images), self.batch_size):
                stop = start + self.batch_size
                extra = {name: value[start:stop] for name, value in inputs.items() if value is not None}
                logits = self.model(images[start:stop].to(self.device), compute_mask=False, **extra).logits
                out.append(torch.sigmoid(logits.reshape(len(logits), -1).mean(dim=1).float()).cpu())
        return torch.cat(out).numpy().astype(np.float64)


@dataclass(frozen=True)
class SampleInfo:
    index: int
    group: str
    label: int
    video_id: str
    frame_index: int
    face_file: str


class SampleContext:
    """One image; the clean forward and the CAMs are computed once, when first asked for."""

    def __init__(
        self,
        predictor: Predictor,
        rgb: torch.Tensor,
        gt_mask: np.ndarray,
        info: SampleInfo,
        cams: Sequence[str],
        primary_cam: str,
    ) -> None:
        if rgb.ndim != 4 or rgb.shape[0] != 1 or rgb.shape[1] != 3:
            raise ValueError(f"rgb must be [1, 3, H, W], got {tuple(rgb.shape)}")
        self.predictor = predictor
        self.rgb = rgb.to(predictor.device)
        self.gt_mask = np.asarray(gt_mask, dtype=np.float32)
        self.info = info
        self.cam_names = tuple(cams)
        self.primary_cam = primary_cam

    @cached_property
    def phase_map(self) -> torch.Tensor | None:
        return self.predictor.phase_map(self.rgb)

    @cached_property
    def clean(self) -> CleanForward:
        return explain(self.predictor, self.rgb, self.cam_names, phase_map=self.phase_map, details=True)

    @property
    def cam(self) -> np.ndarray:
        return self.clean.cams[self.primary_cam]


class Analysis(StrictModel):
    """One analysis and its parameters; subclasses register in ``ANALYSES`` and have a ``kind`` field."""

    def unavailable(self, parts: ModelParts) -> str | None:
        """Why this analysis says nothing about such a model, or None."""
        return None


class SampleAnalysis(Analysis):
    def __call__(self, context: SampleContext) -> dict[str, Any]:
        raise NotImplementedError


class ModelAnalysis(Analysis):
    """Says something about the model itself; may look at the whole selection."""

    output_file: ClassVar[str | None] = None  # written on its own, besides xai.json

    def run(self, predictor: Predictor, contexts: Sequence[SampleContext]) -> dict[str, Any]:
        raise NotImplementedError


ANALYSES: Registry[type[Analysis]] = Registry("analysis")


def parse_analysis(data: dict[str, Any]) -> Analysis:
    if "kind" not in data:
        raise ConfigError(f"analysis needs a 'kind'; available: {', '.join(ANALYSES.names())}")
    if data["kind"] not in ANALYSES:
        raise ConfigError(f"unknown analysis {data['kind']!r}; available: {', '.join(ANALYSES.names())}")
    return validate_config(ANALYSES.get(data["kind"]), data)
