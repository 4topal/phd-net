"""Frame dataset over :class:`FrameRecord` with training-equivalent train/eval semantics.

Intentional difference from ``phdnet.training.dataset.UnifiedForensicsDatasetV3``: the unused ``transform_fn`` hook
is gone (it was ``None`` at every call site). Random draws use the global ``random`` module in the
same order as the reference code, so seeding it reproduces the training samples.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from phdnet.config import StrictModel
from phdnet.data.augment import apply_synchronized_augmentations
from phdnet.data.image_io import load_binary_mask, read_rgb, resize_rgb
from phdnet.data.sbi import generate_sbi_pair
from phdnet.data.schema import FrameRecord
from phdnet.paths import ProjectPaths

CLEAN_MASKED_MANIPULATIONS = ("Deepfakes", "Face2Face", "FaceSwap", "DeepFakeDetection")


class DatasetConfig(StrictModel):
    target_size: int = 224
    mode: Literal["train", "eval"] = "eval"
    sbi_mode: Literal["multi_region", "full_face", "none"] = "multi_region"
    sbi_prob: float = 0.35
    jpeg_sim_prob: float = 0.45
    include_nt_mask: bool = False
    invert_mask_polarity: bool = False
    masked_manipulations: tuple[str, ...] = CLEAN_MASKED_MANIPULATIONS
    # A record that names a mask file which cannot be read is a data error. The reference silently
    # trained/evaluated such samples without a mask; set False only to reproduce that.
    strict_masks: bool = True


class _Sample:
    """Mutable intermediate state of one sample before augmentation."""

    __slots__ = ("rgb", "mask", "label", "manipulation", "is_sbi", "has_mask")

    def __init__(self, rgb: np.ndarray, mask: np.ndarray, record: FrameRecord) -> None:
        self.rgb = rgb
        self.mask = mask
        self.label = record.label
        self.manipulation = record.manipulation
        self.is_sbi = bool(record.extra.get("is_sbi", False))
        self.has_mask = False


class FrameDataset(Dataset):
    """Indices ``[0, n)`` are plain samples; ``[n, 2n)`` are forced-SBI slots of real record ``i - n``."""

    def __init__(self, records: Sequence[FrameRecord], paths: ProjectPaths, config: DatasetConfig) -> None:
        self.records = list(records)
        self.paths = paths
        self.config = config

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_index(self, index: int) -> tuple[int, bool]:
        index = int(index)
        n_items = len(self.records)
        if index < n_items:
            return index, False
        if index - n_items >= n_items:
            raise IndexError(f"index {index} out of range for {n_items} records")
        return index - n_items, True

    def _load_mask(self, record: FrameRecord, size: int) -> np.ndarray | None:
        invert = bool(self.config.invert_mask_polarity or record.invert_mask_polarity)
        mask_file = record.mask_file(self.paths)
        loaded = load_binary_mask(mask_file, invert, size)
        if loaded is None and mask_file is not None and self.config.strict_masks:
            raise FileNotFoundError(f"unreadable mask {str(mask_file)!r} for {record.face_path} (strict_masks=True)")
        return loaded

    def _empty_mask(self) -> np.ndarray:
        size = self.config.target_size
        return np.zeros((size, size), dtype=np.uint8)

    def _prepare_eval(self, sample: _Sample, record: FrameRecord) -> None:
        loaded = self._load_mask(record, self.config.target_size)
        if loaded is not None:
            sample.mask, sample.has_mask = loaded, True

    def _prepare_train_real(self, sample: _Sample, force_sbi: bool) -> None:
        cfg = self.config
        do_sbi = False
        if cfg.sbi_mode != "none":
            if force_sbi:
                do_sbi = True
            elif cfg.sbi_prob > 0.0 and random.random() < cfg.sbi_prob:
                do_sbi = True
        elif force_sbi:
            raise ValueError("SBI slot requested while sbi_mode='none'")
        if do_sbi:
            sample.rgb, sample.mask = generate_sbi_pair(sample.rgb, cfg.sbi_mode, real_on_real=False)
            sample.label, sample.is_sbi, sample.manipulation = 1, True, "SBI"
        sample.has_mask = True

    def _prepare_train_fake(self, sample: _Sample, record: FrameRecord) -> None:
        cfg = self.config
        allowed = record.manipulation in cfg.masked_manipulations or (cfg.include_nt_mask and record.manipulation == "NeuralTextures")
        if not allowed:
            return
        loaded = self._load_mask(record, cfg.target_size)
        if loaded is not None:
            sample.mask, sample.has_mask = loaded, True

    def _prepare(self, sample: _Sample, record: FrameRecord, force_sbi: bool) -> None:
        if self.config.mode == "eval":
            self._prepare_eval(sample, record)
        elif record.label == 0:
            self._prepare_train_real(sample, force_sbi)
        else:
            self._prepare_train_fake(sample, record)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record_index, force_sbi = self._resolve_index(index)
        record = self.records[record_index]
        if force_sbi and record.label != 0:
            raise ValueError(f"SBI slot points to a non-real item: {record.face_path}")
        face_file = record.face_file(self.paths)
        rgb = read_rgb(face_file)
        if rgb is None:
            raise FileNotFoundError(f"unreadable frame: {str(face_file)!r}")
        sample = _Sample(resize_rgb(rgb, self.config.target_size), self._empty_mask(), record)
        self._prepare(sample, record, force_sbi)
        if self.config.mode == "train":
            sample.rgb, sample.mask = apply_synchronized_augmentations(sample.rgb, sample.mask, self.config.jpeg_sim_prob)
        return self._to_output(sample, record, str(face_file))

    @staticmethod
    def _to_output(sample: _Sample, record: FrameRecord, rgb_path: str) -> dict[str, Any]:
        rgb = sample.rgb
        if rgb.ndim == 2:
            rgb = np.stack([rgb, rgb, rgb], axis=-1)
        rgb_tensor = torch.from_numpy(np.ascontiguousarray(rgb.astype(np.float32).transpose(2, 0, 1) / 255.0))
        mask_bin = (sample.mask >= 128).astype(np.float32)
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask_bin[None, :, :]))
        return {
            "rgb": rgb_tensor,
            "label": int(sample.label),
            "mask": mask_tensor,
            "has_mask": bool(sample.has_mask),
            "is_sbi": bool(sample.is_sbi),
            "video_id": record.video_id,
            "frame_index": record.frame_index,
            "face_idx": record.face_idx,
            "manipulation": str(sample.manipulation),
            "compression": record.compression,
            "dataset": record.dataset,
            "rgb_path": rgb_path,
            "video_key": record.video_key,
        }


class RealOnRealDataset(FrameDataset):
    """Control set: real frames blended with identical copies of themselves (no real artefact).

    Keeps only real records; every sample is labelled real, manipulation "real_on_real", with an
    all-zero mask that counts as annotated (``has_mask=True``).
    """

    def __init__(self, records: Sequence[FrameRecord], paths: ProjectPaths, config: DatasetConfig) -> None:
        super().__init__([r for r in records if r.label == 0], paths, config.model_copy(update={"sbi_prob": 0.0, "include_nt_mask": False, "invert_mask_polarity": False}))

    def _prepare(self, sample: _Sample, record: FrameRecord, force_sbi: bool) -> None:
        mode = self.config.sbi_mode if self.config.sbi_mode != "none" else "multi_region"
        sample.rgb, _ = generate_sbi_pair(sample.rgb, mode, real_on_real=True)
        sample.label, sample.manipulation, sample.is_sbi, sample.has_mask = 0, "real_on_real", False, True
        sample.mask = self._empty_mask()
