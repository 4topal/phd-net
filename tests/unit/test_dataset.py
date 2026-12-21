from __future__ import annotations

import random
from dataclasses import replace

import cv2
import numpy as np
import pytest
import torch

from phdnet.data.dataset import CLEAN_MASKED_MANIPULATIONS, DatasetConfig, FrameDataset, RealOnRealDataset
from phdnet.data.schema import FrameRecord
from phdnet.paths import ProjectPaths


@pytest.fixture
def paths(tmp_path):
    return replace(ProjectPaths.from_env(), processed=tmp_path)


def _rec(tmp_path, name, label, manipulation, mask=False, invert=False, size=96):
    rng = np.random.RandomState(abs(hash(name)) % 1000)
    cv2.imwrite(str(tmp_path / f"{name}.png"), rng.randint(0, 255, (size, size, 3), dtype=np.uint8))
    mask_kwargs = {}
    if mask:
        m = np.zeros((size, size), dtype=np.uint8)
        m[: size // 2] = 255
        if invert:
            m = 255 - m
        cv2.imwrite(str(tmp_path / f"{name}_m.png"), m)
        mask_kwargs = {"mask_root": "processed", "mask_path": f"{name}_m.png"}
    return FrameRecord(
        dataset="ffpp", label=label, manipulation=manipulation, compression="c23", video_id=name,
        frame_index=3, face_idx=1, face_root="processed", face_path=f"{name}.png",
        invert_mask_polarity=invert, **mask_kwargs,
    )


@pytest.fixture
def records(tmp_path):
    return [
        _rec(tmp_path, "real0", 0, "real"),
        _rec(tmp_path, "df0", 1, "Deepfakes", mask=True),
        _rec(tmp_path, "nt0", 1, "NeuralTextures", mask=True),
        _rec(tmp_path, "inv0", 1, "Face2Face", mask=True, invert=True),
    ]


def test_config_defaults_and_strict():
    cfg = DatasetConfig()
    assert cfg.target_size == 224 and cfg.masked_manipulations == CLEAN_MASKED_MANIPULATIONS
    with pytest.raises(Exception):
        DatasetConfig(bogus=1)


def test_eval_output_contract(records, paths):
    ds = FrameDataset(records, paths, DatasetConfig(target_size=64))
    sample = ds[1]
    assert sample["rgb"].shape == (3, 64, 64) and sample["rgb"].dtype == torch.float32
    assert 0.0 <= float(sample["rgb"].min()) and float(sample["rgb"].max()) <= 1.0
    assert sample["mask"].shape == (1, 64, 64) and set(sample["mask"].unique().tolist()) <= {0.0, 1.0}
    assert sample["has_mask"] is True and sample["label"] == 1 and sample["is_sbi"] is False
    assert sample["frame_index"] == 3 and sample["face_idx"] == 1
    assert sample["video_key"] == "ffpp/Deepfakes/c23/df0"
    assert set(sample) == {"rgb", "label", "mask", "has_mask", "is_sbi", "video_id", "frame_index", "face_idx", "manipulation", "compression", "dataset", "rgb_path", "video_key"}
    real = ds[0]
    assert real["has_mask"] is False and float(real["mask"].sum()) == 0.0


def test_eval_invert_polarity_per_record(records, paths):
    ds = FrameDataset(records, paths, DatasetConfig(target_size=96))
    assert float(ds[3]["mask"][0, :48].sum()) > 0 and float(ds[3]["mask"][0, 48:].sum()) == 0
    plain = FrameDataset(records[:2], paths, DatasetConfig(target_size=96))[1]["mask"]
    inverted_ok = ds[3]["mask"]  # stored inverted, flag flips it back to top-half positive
    assert torch.equal(plain, inverted_ok)


def test_train_mask_policy(records, paths):
    random.seed(0)
    ds = FrameDataset(records, paths, DatasetConfig(target_size=64, mode="train", sbi_prob=0.0))
    assert ds[1]["has_mask"] is True  # Deepfakes clean-masked
    assert ds[2]["has_mask"] is False  # NT excluded by default
    ds_nt = FrameDataset(records, paths, DatasetConfig(target_size=64, mode="train", sbi_prob=0.0, include_nt_mask=True))
    assert ds_nt[2]["has_mask"] is True
    real = ds[0]
    assert real["has_mask"] is True and float(real["mask"].sum()) == 0.0 and real["label"] == 0


def test_forced_sbi_slot(records, paths):
    random.seed(0)
    ds = FrameDataset(records, paths, DatasetConfig(target_size=64, mode="train"))
    sample = ds[0 + len(records)]
    assert sample["is_sbi"] is True and sample["label"] == 1 and sample["manipulation"] == "SBI" and sample["has_mask"] is True


def test_sbi_slot_errors(records, paths):
    n = len(records)
    ds = FrameDataset(records, paths, DatasetConfig(target_size=64, mode="train"))
    with pytest.raises(ValueError, match="non-real"):
        ds[1 + n]
    with pytest.raises(IndexError):
        ds[2 * n]
    none_ds = FrameDataset(records, paths, DatasetConfig(target_size=64, mode="train", sbi_mode="none"))
    with pytest.raises(ValueError, match="sbi_mode='none'"):
        none_ds[n]


def test_missing_frame_raises(records, paths, tmp_path):
    (tmp_path / "real0.png").unlink()
    with pytest.raises(FileNotFoundError):
        FrameDataset(records, paths, DatasetConfig(target_size=64))[0]


def test_real_on_real_keeps_only_reals(records, paths):
    random.seed(0)
    ds = RealOnRealDataset(records, paths, DatasetConfig(target_size=64, mode="eval", sbi_prob=0.9))
    assert len(ds) == 1
    sample = ds[0]
    assert sample["manipulation"] == "real_on_real" and sample["label"] == 0
    assert sample["has_mask"] is True and float(sample["mask"].sum()) == 0.0 and sample["is_sbi"] is False


def test_strict_masks_and_sbi_mode_literal(tmp_path):
    import cv2
    import numpy as np
    import pytest
    from pydantic import ValidationError

    from phdnet.data.dataset import DatasetConfig, FrameDataset
    from phdnet.data.schema import FrameRecord
    from phdnet.paths import ProjectPaths

    paths = ProjectPaths(**{name: tmp_path for name in ProjectPaths.__dataclass_fields__})
    cv2.imwrite(str(tmp_path / "f.png"), np.full((32, 32, 3), 128, np.uint8))
    rec = FrameRecord(dataset="d", label=1, manipulation="Deepfakes", compression="c23", video_id="v",
                      frame_index=0, face_idx=0, face_root="processed", face_path="f.png",
                      mask_root="processed", mask_path="missing.png")
    with pytest.raises(FileNotFoundError, match="strict_masks"):
        FrameDataset([rec], paths, DatasetConfig(target_size=32))[0]
    out = FrameDataset([rec], paths, DatasetConfig(target_size=32, strict_masks=False))[0]
    assert out["has_mask"] is False
    with pytest.raises(ValidationError):
        DatasetConfig(sbi_mode="multiregion")
