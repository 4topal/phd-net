"""The prediction file: the one contract between scoring (GPU) and everything computed afterwards.

One folder per dataset and perturbation: ``predictions.npz`` (one row per frame, in dataset order)
and ``predictions.meta.json``. Mask predictions are kept as per-frame statistics, not as images: the
masks of DFD c23 alone would take 44 GB in memory. The statistics allow every pixel metric to be
recomputed for any group of frames without the GPU.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

FORMAT_VERSION = 1
ARRAYS_FILE = "predictions.npz"
META_FILE = "predictions.meta.json"

# Pixel statistics are taken at these thresholds; 0.5 is the reporting threshold.
PIXEL_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
# Bins of the per-frame histograms of mask probability on [0, 1] (last bin closed), for pixel AUC.
PIXEL_BINS = 256


class PredictionError(ValueError):
    """A prediction file violates the contract."""


@dataclass(frozen=True)
class PixelStats:
    """Per-frame statistics of the predicted mask against the target mask; first axis = frame.

    Boundary F1 is NaN where the target has no boundary. ``dssim`` is (1 - SSIM) / 2.
    """

    n_pixels: np.ndarray  # [N] int32
    n_positive: np.ndarray  # [N] int32, target pixels
    true_positive: np.ndarray  # [N, len(PIXEL_THRESHOLDS)] int32
    predicted_positive: np.ndarray  # [N, len(PIXEL_THRESHOLDS)] int32
    boundary_f1: np.ndarray  # [N] float64, at threshold 0.5
    dssim: np.ndarray  # [N] float64
    prob_sum: np.ndarray  # [N] float64
    prob_max: np.ndarray  # [N] float64
    prob_top5_mean: np.ndarray  # [N] float64, mean of the highest 5% of pixels
    hist_positive: np.ndarray  # [N, PIXEL_BINS] uint16, probabilities on target pixels
    hist_negative: np.ndarray  # [N, PIXEL_BINS] uint16, probabilities elsewhere

    def __len__(self) -> int:
        return int(self.n_pixels.shape[0])

    def select(self, index: np.ndarray) -> PixelStats:
        return PixelStats(**{f.name: getattr(self, f.name)[index] for f in fields(self)})

    @staticmethod
    def concatenate(parts: list[PixelStats]) -> PixelStats:
        return PixelStats(**{f.name: np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(PixelStats)})


_FRAME_FIELDS = (
    "logit", "label", "video_key", "dataset", "manipulation", "compression", "video_id",
    "frame_index", "face_idx", "face_file", "real_group", "category", "has_mask",
)


@dataclass(frozen=True)
class Predictions:
    """Scores of one dataset. Text fields use '' where the record has no value.

    ``meta`` keys the CPU steps rely on: ``catalog``, ``perturbation``, ``checkpoint`` (``sha256``; None
    for a scorer without a model) and ``config`` with ``scorer``, ``catalog_entry``, ``filters``,
    ``max_frames`` and ``real_on_real``.
    """

    logit: np.ndarray  # [N] float32
    label: np.ndarray  # [N] int64, 0 real, 1 fake
    video_key: np.ndarray  # FrameRecord.video_key: one video per (dataset, manipulation, compression, id)
    dataset: np.ndarray
    manipulation: np.ndarray
    compression: np.ndarray
    video_id: np.ndarray
    frame_index: np.ndarray  # [N] int64
    face_idx: np.ndarray  # [N] int64
    face_file: np.ndarray  # "<root>:<relative path>"
    real_group: np.ndarray  # reals a fake is compared with (DF40), else ''
    category: np.ndarray  # DF40 category, else ''
    has_mask: np.ndarray  # [N] bool, the target mask is annotated
    her: np.ndarray | None = None  # [N] float32
    embedding: np.ndarray | None = None  # [M, D] float32, contrastive embedding of the frames below
    embedding_index: np.ndarray | None = None  # [M] int64, rows of this file
    pixel: PixelStats | None = None  # aligned with the frames
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = len(self)
        for name in _FRAME_FIELDS:
            if getattr(self, name).shape != (n,):
                raise PredictionError(f"{name} has shape {getattr(self, name).shape}, expected ({n},)")
        if not np.isfinite(self.logit).all():
            raise PredictionError(f"{int((~np.isfinite(self.logit)).sum())} of {n} logits are not finite")
        if not np.isin(self.label, (0, 1)).all():
            raise PredictionError("labels must be 0 or 1")
        if self.her is not None and self.her.shape != (n,):
            raise PredictionError(f"her has shape {self.her.shape}, expected ({n},)")
        if (self.embedding is None) != (self.embedding_index is None):
            raise PredictionError("embedding and embedding_index must be given together")
        if self.embedding is not None and self.embedding.shape[0] != self.embedding_index.shape[0]:
            raise PredictionError("embedding and embedding_index differ in length")
        if self.pixel is not None and len(self.pixel) != n:
            raise PredictionError(f"pixel statistics for {len(self.pixel)} frames, expected {n}")

    def __len__(self) -> int:
        return int(self.logit.shape[0])

    @property
    def prob(self) -> np.ndarray:
        """Fake probability, float64."""
        return 1.0 / (1.0 + np.exp(-np.clip(self.logit.astype(np.float64), -60.0, 60.0)))


def save_predictions(predictions: Predictions, folder: str | Path) -> Path:
    """Write both files (meta last, so a folder without it is an unfinished run)."""
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    (out / META_FILE).unlink(missing_ok=True)
    arrays: dict[str, np.ndarray] = {name: getattr(predictions, name) for name in _FRAME_FIELDS}
    for name in ("her", "embedding", "embedding_index"):
        if getattr(predictions, name) is not None:
            arrays[name] = getattr(predictions, name)
    if predictions.pixel is not None:
        arrays.update({f"pixel_{f.name}": getattr(predictions.pixel, f.name) for f in fields(PixelStats)})
    tmp = out / (ARRAYS_FILE + ".tmp")
    with open(tmp, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(tmp, out / ARRAYS_FILE)
    meta = {**predictions.meta, "format_version": FORMAT_VERSION, "num_frames": len(predictions)}
    (out / META_FILE).write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_predictions(folder: str | Path) -> Predictions:
    src = Path(folder)
    if not (src / META_FILE).is_file():
        raise FileNotFoundError(f"no finished predictions in {src} ({META_FILE} is missing)")
    meta = json.loads((src / META_FILE).read_text(encoding="utf-8"))
    if meta.get("format_version") != FORMAT_VERSION:
        raise PredictionError(f"{src}: format version {meta.get('format_version')!r}, expected {FORMAT_VERSION}")
    with np.load(src / ARRAYS_FILE, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    if len(arrays["logit"]) != meta["num_frames"]:
        raise PredictionError(f"{src}: {len(arrays['logit'])} rows but the meta file says {meta['num_frames']}")
    pixel = {name.removeprefix("pixel_"): arrays.pop(name) for name in list(arrays) if name.startswith("pixel_")}
    return Predictions(**arrays, pixel=PixelStats(**pixel) if pixel else None, meta=meta)
