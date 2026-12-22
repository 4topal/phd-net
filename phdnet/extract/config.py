"""Extraction settings (``configs/extract/*.yaml``)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from phdnet.config.schema import StrictModel


class ExtractConfig(StrictModel):
    detector: str = "retinaface"
    score_threshold: float = Field(0.5, gt=0.0, le=1.0)
    # retinaface_pytorch is the only backend the real data was extracted with; there is no fallback chain
    retinaface_backend: Literal["retinaface_pytorch"] = "retinaface_pytorch"
    frames_per_video: int = Field(32, gt=0)
    img_size: int = Field(256, gt=0)
    crop_scale: float = Field(1.3, gt=0.0)
    max_faces: int = Field(8, gt=0)
    overwrite: bool = False
    compressions: tuple[str, ...] = ("c23", "c40")
    faceshifter_root: Path | None = None
    # Celeb-DF: extract although listed test videos are missing (the result is not the official test set)
    allow_missing_videos: bool = False
    # dataset name -> selector / mask reducer name; replaces the builder default for that dataset
    selectors: dict[str, str] = Field(default_factory=dict)
    mask_reducers: dict[str, str] = Field(default_factory=dict)
    min_mask_overlap: float = Field(0.05, ge=0.0, le=1.0)
