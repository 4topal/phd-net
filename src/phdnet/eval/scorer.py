"""A scorer turns a batch of face crops into scores. It knows nothing about datasets, metrics or files.

Everything dataset- or protocol-specific is a parameter of the predict step (:mod:`phdnet.eval.predict`).
New detectors are added by registering a :class:`ScorerConfig` subclass in ``SCORERS``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import torch
import torch.nn as nn

from phdnet.config import ConfigError, StrictModel, validate_config
from phdnet.data.image_io import read_rgb, resize_rgb
from phdnet.models.checkpoint import load_checkpoint
from phdnet.paths import ProjectPaths
from phdnet.registry import Registry

Precision = Literal["fp32", "bf16"]


@dataclass(frozen=True)
class ScoreBatch:
    """Host arrays for one batch; a field is None when the scorer has no such output."""

    logit: np.ndarray  # [B] float32
    mask_prob: np.ndarray | None = None  # [B, H, W] float32 in [0, 1]
    embedding: np.ndarray | None = None  # [B, D] float32
    her: np.ndarray | None = None  # [B] float32


class Scorer(Protocol):
    def score(self, rgb: torch.Tensor, with_mask: bool) -> ScoreBatch:
        """``rgb`` is [B, 3, H, W] float32 in [0, 1]."""
        ...


def sigmoid_float32(logits: np.ndarray) -> np.ndarray:
    """Sigmoid in float32 numpy with the clipping of the reference evaluation, so masks match it bit for bit."""
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -60.0, 60.0)))).astype(np.float32)


def _check_batch(rgb: torch.Tensor) -> None:
    if rgb.ndim != 4 or rgb.shape[1] != 3 or rgb.dtype != torch.float32:
        raise ValueError(f"rgb must be float32 [B, 3, H, W], got {rgb.dtype} {tuple(rgb.shape)}")


def _face_tensor(image: str | Path | np.ndarray, input_size: int) -> torch.Tensor:
    """One face crop, preprocessed exactly like a FrameDataset sample: [1, 3, S, S] in [0, 1]."""
    if isinstance(image, np.ndarray):
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"image array must be uint8 HxWx3 RGB, got {image.dtype} {image.shape}")
        rgb = image
    else:
        rgb = read_rgb(image)
        if rgb is None:
            raise FileNotFoundError(f"unreadable image: {str(image)!r}")
    chw = resize_rgb(rgb, input_size).astype(np.float32).transpose(2, 0, 1) / 255.0
    return torch.from_numpy(np.ascontiguousarray(chw))[None]


def resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ConfigError(f"device {name!r} requested but CUDA is not available (set device=cpu)")
    return device


class ModelScorer:
    def __init__(self, model: nn.Module, device: str | torch.device, precision: Precision = "fp32", input_size: int = 224) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.precision: Precision = precision
        self.input_size = input_size

    @classmethod
    def from_checkpoint(
        cls, path: str | Path, device: str | torch.device = "cpu", precision: Precision = "fp32", input_size: int = 224
    ) -> ModelScorer:
        return cls(load_checkpoint(path).model, device, precision, input_size)

    @property
    def model_config(self) -> dict[str, Any]:
        return self.model.config.model_dump(mode="json")

    def score(self, rgb: torch.Tensor, with_mask: bool) -> ScoreBatch:
        _check_batch(rgb)
        with torch.inference_mode():
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16"):
                output = self.model(rgb.to(self.device, non_blocking=True), compute_mask=with_mask)
        batch = rgb.shape[0]
        mask_prob = None
        if with_mask and output.mask_logits is not None:
            mask_prob = sigmoid_float32(_host(output.mask_logits[:, 0]))
        return ScoreBatch(
            logit=_host(output.logits).reshape(batch),
            mask_prob=mask_prob,
            embedding=None if output.embedding is None else _host(output.embedding),
            her=None if output.her_global is None else _host(output.her_global).reshape(batch),
        )

    def score_image(self, image: str | Path | np.ndarray, with_mask: bool = True) -> ScoreBatch:
        """Score one face crop (path or uint8 RGB array); the result has a batch of one."""
        return self.score(_face_tensor(image, self.input_size), with_mask)


def _host(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().float().cpu().numpy()


class ConstantMaskScorer:
    """Blind_Center_Mask baseline: the same mask for every image, and an uninformative logit of 0."""

    def __init__(self, mask: np.ndarray, input_size: int = 224) -> None:
        mask = np.asarray(mask, dtype=np.float32)
        if mask.ndim != 2 or not np.isfinite(mask).all() or mask.min() < 0.0 or mask.max() > 1.0:
            raise ValueError(f"the constant mask must be a 2D map in [0, 1], got shape {mask.shape}")
        self.mask = mask
        self.input_size = input_size

    def score(self, rgb: torch.Tensor, with_mask: bool) -> ScoreBatch:
        _check_batch(rgb)
        batch = rgb.shape[0]
        if with_mask and tuple(rgb.shape[-2:]) != self.mask.shape:
            raise ValueError(f"constant mask is {self.mask.shape}, images are {tuple(rgb.shape[-2:])}")
        return ScoreBatch(
            logit=np.zeros(batch, dtype=np.float32),
            mask_prob=np.repeat(self.mask[None], batch, axis=0) if with_mask else None,
        )

    def score_image(self, image: str | Path | np.ndarray, with_mask: bool = True) -> ScoreBatch:
        return self.score(_face_tensor(image, self.input_size), with_mask)


def resolve_path(value: str, paths: ProjectPaths) -> Path:
    """Relative paths in eval configs are relative to the project root, not to the working directory."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else paths.project / path


class ScorerConfig(StrictModel):
    """Config of one scorer kind."""

    def files(self, paths: ProjectPaths) -> dict[str, Path]:
        """Files that determine the scores; their hashes decide whether old predictions can be reused."""
        raise NotImplementedError

    def build(self, device: torch.device, paths: ProjectPaths, input_size: int) -> Scorer:
        raise NotImplementedError


SCORERS: Registry[type[ScorerConfig]] = Registry("scorer kind")


@SCORERS.register("checkpoint")
class CheckpointScorerConfig(ScorerConfig):
    kind: Literal["checkpoint"] = "checkpoint"
    checkpoint: str
    precision: Precision = "fp32"

    def files(self, paths: ProjectPaths) -> dict[str, Path]:
        return {"checkpoint": resolve_path(self.checkpoint, paths)}

    def build(self, device: torch.device, paths: ProjectPaths, input_size: int) -> Scorer:
        return ModelScorer.from_checkpoint(resolve_path(self.checkpoint, paths), device, self.precision, input_size)


@SCORERS.register("constant_mask")
class ConstantMaskScorerConfig(ScorerConfig):
    kind: Literal["constant_mask"] = "constant_mask"
    mask: str  # .npy written by `phdnet blind-mask`

    def files(self, paths: ProjectPaths) -> dict[str, Path]:
        return {"mask": resolve_path(self.mask, paths)}

    def build(self, device: torch.device, paths: ProjectPaths, input_size: int) -> Scorer:
        return ConstantMaskScorer(np.load(resolve_path(self.mask, paths), allow_pickle=False), input_size)


def parse_scorer(data: dict[str, Any]) -> ScorerConfig:
    if "kind" not in data:
        raise ConfigError(f"scorer needs a 'kind'; available: {', '.join(SCORERS.names())}")
    return validate_config(SCORERS.get(data["kind"]), data)
