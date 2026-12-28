from __future__ import annotations

import json

import pytest

from phdnet.data.splits import FfppSplits, SplitError, compute_split_hash, is_valid_split_cache
from tests.data_fixtures import TEST_IDS, TRAIN_IDS, VAL_IDS, make_paths, split_cache, write_official_split, write_split_cache


@pytest.fixture
def splits():
    return FfppSplits.from_cache_dict(split_cache())


def test_cache_validation():
    assert is_valid_split_cache(split_cache())
    bad = split_cache()
    bad["val"]["base_ids"] = bad["val"]["base_ids"][:-1]
    assert not is_valid_split_cache(bad)
    overlap = split_cache()
    overlap["val"]["base_ids"][0] = "000"
    assert not is_valid_split_cache(overlap)
    wrong_tag = split_cache()
    wrong_tag["source"] = "other"
    assert not is_valid_split_cache(wrong_tag)
    with pytest.raises(SplitError):
        FfppSplits.from_cache_dict(bad)


def test_base_ids_and_pairs(splits):
    assert splits.split_of("000") == "train"
    assert splits.split_of(VAL_IDS[0]) == "val"
    assert splits.split_of(TEST_IDS[-1]) == "test"
    assert splits.split_of(f"{TRAIN_IDS[0]}_{TRAIN_IDS[5]}") == "train"
    assert splits.split_of(f"{VAL_IDS[0]}_{VAL_IDS[1]}") == "val"
    # a pair whose parts live in two splits belongs to neither
    assert splits.split_of(f"{TRAIN_IDS[0]}_{TEST_IDS[0]}") is None
    assert splits.split_of("abc") is None
    assert splits.split_of("000_001_002") is None


def test_id_variants_basename_and_stem(splits):
    assert splits.split_of("videos/000.mp4") == "train"
    assert splits.split_of("a\\b\\860_861.mp4") == "test"
    assert splits.split_of("") is None


def test_from_paths_reads_valid_cache_without_writing(tmp_path):
    paths = make_paths(tmp_path)
    cache = write_split_cache(paths)
    before = cache.read_bytes()
    splits = FfppSplits.from_paths(paths)
    assert splits.origin == str(cache)
    assert splits.split_of("861") == "test"
    assert cache.read_bytes() == before


def _deepfakebench_json(missing=("005", "006")):
    def node(ids):
        return {"c23": [i for i in ids if i not in missing]}

    return {"FaceForensics++": {"FF-real": {"train": node(TRAIN_IDS), "val": node(VAL_IDS), "test": node(TEST_IDS)}}}


def test_from_paths_falls_back_to_json_and_never_writes_cache(tmp_path):
    paths = make_paths(tmp_path)
    json_path = paths.deepfakebench_jsons / "FaceForensics++.json"
    json_path.parent.mkdir(parents=True)
    json_path.write_text(json.dumps(_deepfakebench_json()), encoding="utf-8")
    splits = FfppSplits.from_paths(paths)
    # ids absent from every list are put in train, as in the reference code
    assert splits.split_of("005") == "train" and splits.split_of("006") == "train"
    assert len(splits.base_ids("train")) == 720
    expected = compute_split_hash({s: set(splits.base_ids(s)) for s in ("train", "val", "test")})
    assert splits.split_hash == expected
    assert not (paths.outputs / "splits" / "ffpp_official_splits.json").exists()
    assert not (paths.outputs).exists()


def test_invalid_cache_is_ignored(tmp_path):
    paths = make_paths(tmp_path)
    cache = write_split_cache(paths)
    cache.write_text("{not json", encoding="utf-8")
    json_path = paths.deepfakebench_jsons / "FaceForensics++.json"
    json_path.parent.mkdir(parents=True)
    json_path.write_text(json.dumps(_deepfakebench_json(())), encoding="utf-8")
    assert FfppSplits.from_paths(paths).origin == str(json_path)
    assert cache.read_text(encoding="utf-8") == "{not json"


def test_no_split_definition(tmp_path):
    with pytest.raises(FileNotFoundError):
        FfppSplits.from_paths(make_paths(tmp_path))


def test_json_with_wrong_sizes_raises(tmp_path):
    paths = make_paths(tmp_path)
    data = _deepfakebench_json(())
    data["FaceForensics++"]["FF-real"]["val"]["c23"] = VAL_IDS[:-1]
    json_path = paths.deepfakebench_jsons / "FaceForensics++.json"
    json_path.parent.mkdir(parents=True)
    json_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SplitError):
        FfppSplits.from_paths(paths)


def test_from_paths_reads_the_official_files(tmp_path):
    paths = make_paths(tmp_path)
    split_hash = write_official_split(paths)
    splits = FfppSplits.from_paths(paths)
    assert splits.split_hash == split_hash and splits.origin == str(paths.ffpp / "splits")
    assert splits.base_ids("test") == frozenset(TEST_IDS)
    assert not paths.outputs.exists()


def test_official_files_come_after_the_cache_and_the_json(tmp_path):
    paths = make_paths(tmp_path)
    write_official_split(paths)
    json_path = paths.deepfakebench_jsons / "FaceForensics++.json"
    json_path.parent.mkdir(parents=True)
    json_path.write_text(json.dumps(_deepfakebench_json(())), encoding="utf-8")
    assert FfppSplits.from_paths(paths).origin == str(json_path)
    cache = write_split_cache(paths)
    assert FfppSplits.from_paths(paths).origin == str(cache)


@pytest.mark.parametrize("content", ["{}", "[]", "[[\"000\", \"001\", \"002\"]]", "not json"])
def test_broken_official_files_raise(tmp_path, content):
    paths = make_paths(tmp_path)
    write_official_split(paths)
    (paths.ffpp / "splits" / "val.json").write_text(content, encoding="utf-8")
    with pytest.raises(SplitError):
        FfppSplits.from_paths(paths)
