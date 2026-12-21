from __future__ import annotations

import pytest

from phdnet.data.sampler import BalancedBatchSampler
from phdnet.data.schema import FrameRecord


def _rec(i, label, manipulation, dataset="ffpp"):
    return FrameRecord(dataset=dataset, label=label, manipulation=manipulation, compression="c23", video_id=f"v{i}",
                       frame_index=i, face_idx=0, face_root="processed", face_path=f"{i}.png")


def _records(n_real=200, fakes=("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"), n_fake=50):
    recs = [_rec(i, 0, "real") for i in range(n_real)]
    for m, name in enumerate(fakes):
        recs += [_rec(1000 * (m + 1) + i, 1, name) for i in range(n_fake)]
    return recs


def test_composition_batch_64():
    sampler = BalancedBatchSampler(_records(), batch_size=64, sbi_mode="multi_region", seed=1)
    batches = list(sampler)
    assert len(batches) == len(sampler) == 200 // 32
    assert sampler.last_composition == {"real": 32, "sbi": 12, "fake": 20}
    n = len(sampler.records)
    for batch in batches:
        assert len(batch) == 64
        assert sum(i >= n for i in batch) == 12
        assert all(sampler.records[i % n].label == 0 for i in batch if i >= n)


def test_sbi_none_has_no_slots():
    sampler = BalancedBatchSampler(_records(), batch_size=64, sbi_mode="none", seed=1)
    batch = next(iter(sampler))
    assert sampler.last_composition == {"real": 32, "sbi": 0, "fake": 32}
    assert all(i < len(sampler.records) for i in batch)


def test_no_fakes_fills_with_sbi():
    sampler = BalancedBatchSampler(_records(fakes=()), batch_size=16, sbi_mode="multi_region", seed=1)
    next(iter(sampler))
    assert sampler.last_composition == {"real": 8, "sbi": 8, "fake": 0}


def test_no_fakes_sbi_none_yields_nothing():
    sampler = BalancedBatchSampler(_records(fakes=()), batch_size=16, sbi_mode="none", seed=1)
    assert list(sampler) == []


def test_deterministic_and_seed_sensitive():
    a = list(BalancedBatchSampler(_records(), 16, seed=3))
    b = list(BalancedBatchSampler(_records(), 16, seed=3))
    c = list(BalancedBatchSampler(_records(), 16, seed=4))
    assert a == b and a != c


def test_len_edge_cases_and_validation():
    assert len(BalancedBatchSampler([], 16)) == 0
    assert len(BalancedBatchSampler(_records(n_real=3), 16)) == 1
    with pytest.raises(ValueError):
        BalancedBatchSampler(_records(), batch_size=15)


def test_sbi_records_are_excluded_from_pools():
    recs = _records(n_real=20)
    recs.append(FrameRecord(**{**recs[0].__dict__, "extra": {"is_sbi": True}}))
    sampler = BalancedBatchSampler(recs, 8)
    assert len(sampler.real_pool) == 20
