"""phdnet.data (dataset, SBI, augmentation, sampler) vs src_v3.dataset_v3 on real processed data.

Each case seeds the global RNGs, draws from the legacy class, reseeds identically and draws from
the new class; every shared output key must be identical (tensors via torch.equal).
Intentional differences: ``video_key`` exists only in the new output; ``rgb_path`` is compared
after os.path.normpath (the new path is rebuilt from root + relative POSIX path).
"""

from __future__ import annotations

import os
import random
from collections import defaultdict

import numpy as np
import pytest
import torch

from phdnet.data.dataset import DatasetConfig, FrameDataset, RealOnRealDataset
from phdnet.data.sampler import BalancedBatchSampler
from phdnet.data.schema import record_from_legacy_item
from phdnet.paths import ProjectPaths
from tests.legacy_io import warm_processed

pytestmark = pytest.mark.equivalence

PER_GROUP = 4
SEEDS = (0, 7)


@pytest.fixture(scope="module")
def paths():
    p = ProjectPaths.from_env()
    if not (p.processed / "ffpp").exists() and not any(p.processed.glob("manifest_ffpp_v3*.json")):
        pytest.skip(f"processed data not found under {p.processed}")
    return p


@pytest.fixture(scope="module")
def legacy():
    return pytest.importorskip("src_v3.dataset_v3")


@pytest.fixture(scope="module")
def ffpp_train(legacy, paths):
    warm_processed(legacy, paths.processed, "ffpp")
    items, _ = legacy.load_ffpp_v3_items("train", ["c23"])
    if not items:
        pytest.skip("FF++ c23 train items unavailable")
    return items


@pytest.fixture(scope="module")
def ffpp_test(legacy, paths):
    warm_processed(legacy, paths.processed, "ffpp")
    items, _ = legacy.load_ffpp_v3_items("test", ["c23"])
    if not items:
        pytest.skip("FF++ c23 test items unavailable")
    return items


def _subset(items, per_group=PER_GROUP):
    groups = defaultdict(list)
    for item in items:
        key = (item["label"], item["manipulation"])
        if len(groups[key]) < per_group:
            groups[key].append(item)
    return [item for key in sorted(groups) for item in groups[key]]


def _records(items, paths, split):
    return [record_from_legacy_item(item, paths, split=split) for item in items]


def _assert_same(old, new):
    for key in old:
        if key == "rgb_path":
            assert os.path.normpath(old[key]) == os.path.normpath(new[key])
        elif isinstance(old[key], torch.Tensor):
            assert old[key].dtype == new[key].dtype and torch.equal(old[key], new[key]), key
        else:
            assert old[key] == new[key] and type(old[key]) is type(new[key]), key
    assert set(new) - set(old) == {"video_key"}


def _seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _compare_all(old_ds, new_ds, indices, seeds=SEEDS):
    for idx in indices:
        for s in seeds:
            _seed(s)
            old = old_ds[idx]
            _seed(s)
            new = new_ds[idx]
            _assert_same(old, new)


CASES = {
    "eval_default": dict(is_train=False, sbi_mode="none", sbi_prob=0.0, include_nt_mask=True),
    "eval_multi": dict(is_train=False, sbi_mode="multi_region", sbi_prob=0.35),
    "train_sbi0": dict(is_train=True, sbi_prob=0.0, jpeg_sim_prob=0.45),
    "train_sbi_half": dict(is_train=True, sbi_prob=0.5, jpeg_sim_prob=0.45),
    "train_nt_mask": dict(is_train=True, sbi_prob=0.35, include_nt_mask=True, jpeg_sim_prob=0.0),
    "train_jpeg1": dict(is_train=True, sbi_prob=0.35, jpeg_sim_prob=1.0),
    "train_full_face": dict(is_train=True, sbi_mode="full_face", sbi_prob=0.5),
    "train_sbi_none": dict(is_train=True, sbi_mode="none", sbi_prob=0.35),
    "train_invert": dict(is_train=True, sbi_prob=0.2, invert_mask_polarity=True),
}


def _build(legacy, items, paths, kwargs, split):
    old = legacy.UnifiedForensicsDatasetV3(items=items, target_size=224, transform_fn=None, **kwargs)
    new_kwargs = dict(kwargs)
    new_kwargs["mode"] = "train" if new_kwargs.pop("is_train", False) else "eval"
    new = FrameDataset(_records(items, paths, split), paths, DatasetConfig(**new_kwargs))
    return old, new


@pytest.mark.parametrize("case", sorted(CASES))
def test_dataset_cases(case, legacy, ffpp_train, ffpp_test, paths):
    split, source = ("train", ffpp_train) if CASES[case].get("is_train") else ("test", ffpp_test)
    items = _subset(source)
    old, new = _build(legacy, items, paths, CASES[case], split)
    assert len(old) == len(new) == len(items)
    _compare_all(old, new, range(len(items)))


def test_forced_sbi_slots(legacy, ffpp_train, paths):
    items = _subset(ffpp_train)
    for kwargs in (CASES["train_sbi0"], CASES["train_full_face"]):
        old, new = _build(legacy, items, paths, kwargs, "train")
        reals = [i for i, item in enumerate(items) if item["label"] == 0]
        assert reals
        _compare_all(old, new, [i + len(items) for i in reals])


def test_forced_sbi_errors_match(legacy, ffpp_train, paths):
    items = _subset(ffpp_train)
    fake = next(i for i, item in enumerate(items) if item["label"] == 1)
    real = next(i for i, item in enumerate(items) if item["label"] == 0)
    old, new = _build(legacy, items, paths, CASES["train_sbi0"], "train")
    for ds in (old, new):
        with pytest.raises(ValueError, match="non-real"):
            ds[fake + len(items)]
        with pytest.raises(IndexError):
            ds[2 * len(items)]
    old, new = _build(legacy, items, paths, CASES["train_sbi_none"], "train")
    for ds in (old, new):
        with pytest.raises(ValueError, match="sbi_mode='none'"):
            ds[real + len(items)]


def test_masked_fakes_present(legacy, ffpp_train, ffpp_test, paths):
    """Guard against vacuous passes: the subsets must contain masked fakes and NT."""
    for items in (ffpp_train, ffpp_test):
        sub = _subset(items)
        assert any(i["manipulation"] == "NeuralTextures" for i in sub)
        assert any(i["manipulation"] == "Deepfakes" and i.get("mask_path") for i in sub)


@pytest.mark.parametrize("sbi_prob", [0.35, 1.0])
def test_consecutive_sequence_no_reseed(legacy, ffpp_train, paths, sbi_prob):
    step = max(1, len(ffpp_train) // 50)
    items = ffpp_train[::step][:50]
    kwargs = dict(is_train=True, sbi_prob=sbi_prob, jpeg_sim_prob=0.45, include_nt_mask=True)
    old, new = _build(legacy, items, paths, kwargs, "train")
    n = len(items)
    indices = [(i * 7) % n + (n if (i % 5 == 0 and items[(i * 7) % n]["label"] == 0) else 0) for i in range(50)]
    _seed(11)
    old_out = [old[i] for i in indices]
    _seed(11)
    new_out = [new[i] for i in indices]
    for a, b in zip(old_out, new_out):
        _assert_same(a, b)


def test_real_on_real(legacy, ffpp_test, ffpp_train, paths):
    for source, split, is_train in ((ffpp_test, "test", False), (ffpp_train, "train", True)):
        items = _subset(source)
        old = legacy.RealOnRealControlDatasetV3(items, target_size=224, is_train=is_train, sbi_mode="multi_region", jpeg_sim_prob=0.45)
        new = RealOnRealDataset(_records(items, paths, split), paths, DatasetConfig(mode="train" if is_train else "eval", sbi_mode="multi_region", jpeg_sim_prob=0.45))
        assert len(old) == len(new) > 0
        _compare_all(old, new, range(len(old)))
    old = legacy.RealOnRealControlDatasetV3(items, target_size=224, is_train=False, sbi_mode="none")
    new = RealOnRealDataset(_records(items, paths, "test"), paths, DatasetConfig(mode="eval", sbi_mode="none"))
    _compare_all(old, new, range(len(old)))


@pytest.mark.parametrize("seed", [42, 123])
@pytest.mark.parametrize("sbi_mode", ["multi_region", "none"])
def test_sampler_matches(legacy, ffpp_train, paths, seed, sbi_mode):
    records = _records(ffpp_train, paths, "train")
    old = legacy.BalancedBatchSamplerV3(ffpp_train, batch_size=64, sbi_mode=sbi_mode, seed=seed)
    new = BalancedBatchSampler(records, batch_size=64, sbi_mode=sbi_mode, seed=seed)
    assert len(old) == len(new) > 0
    old_it, new_it = iter(old), iter(new)
    for _ in range(200):
        a, b = next(old_it, None), next(new_it, None)
        assert a == b and a is not None
        assert old.last_composition == new.last_composition


def _load(legacy, name):
    warm_processed(legacy, ProjectPaths.from_env().processed, "ffiw10k" if "ffiw" in name[0] else "dfd")
    items, _ = getattr(legacy, name[0])(*name[1])
    if not items:
        pytest.skip(f"{name[0]} returned no items")
    return items


@pytest.mark.parametrize("loader", [("load_dfd_v3_items", (["c23"],)), ("load_ffiw10k_items", ())])
def test_other_datasets_eval(loader, legacy, paths):
    items = _subset(_load(legacy, loader), per_group=6)
    kwargs = dict(is_train=False, sbi_mode="none", sbi_prob=0.0, include_nt_mask=True)
    old, new = _build(legacy, items, paths, kwargs, "test")
    assert any(i.get("mask_path") for i in items), "expected masked items"
    _compare_all(old, new, range(len(items)), seeds=(0,))


def test_ffiw_multi_face_items(legacy, paths):
    items = _load(legacy, ("load_ffiw10k_items", ()))
    multi = [i for i in items if int(i.get("face_idx", 0)) > 0][:6]
    if not multi:
        pytest.skip("no multi-face FFIW items")
    old, new = _build(legacy, multi, paths, dict(is_train=False, sbi_mode="none", sbi_prob=0.0), "test")
    _compare_all(old, new, range(len(multi)), seeds=(0,))
    assert new[0]["face_idx"] > 0
