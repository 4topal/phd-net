"""The catalog must select exactly the records src_v3's loaders return, in the same order.

For every catalog entry the expected list is built from the loader call evaluate_v3 / train_v3
makes (``_load_benchmark_dataset``, ``calibrate_on_ffpp_val``, train_v3 ``load_ffpp_v3_items``),
converted with ``record_from_legacy_item``. Needs the real data and ``data/manifests_v2``
(``phdnet build-manifest --all``); skipped otherwise. Run with ``-s`` to see the record counts.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from phdnet.data.catalog import Catalog
from phdnet.data.sources.df40 import find_json_files
from phdnet.data.schema import record_from_legacy_item
from phdnet.data.splits import FfppSplits
from phdnet.paths import ProjectPaths
from tests.legacy_io import threaded_walk, warm_listings, warm_processed

pytestmark = pytest.mark.slow

CATALOG_YAML = Path(__file__).resolve().parents[2] / "configs" / "data" / "catalog.yaml"
V3_SETS = ("faceshifter", "dfd", "dfd_maskguided", "ffiw10k", "celebdf")


@pytest.fixture(scope="module")
def paths() -> ProjectPaths:
    p = ProjectPaths.from_env()
    if not p.manifests.is_dir() or not any(p.manifests.glob("*.json")):
        pytest.skip(f"no manifest v2 files under {p.manifests}; run `phdnet build-manifest --all`")
    if not (p.processed / "manifest_ffpp_v3.json").is_file():
        pytest.skip(f"processed data absent: {p.processed / 'manifest_ffpp_v3.json'}")
    return p


@pytest.fixture(scope="module")
def ds():
    import importlib

    return importlib.import_module("src_v3.dataset_v3")


@pytest.fixture(scope="module")
def cfg():
    import importlib

    return importlib.import_module("src_v3.config_v3")


@pytest.fixture(scope="module")
def catalog(paths) -> Catalog:
    return Catalog.from_yaml(CATALOG_YAML, paths)


_RAW_SPLITS: dict[str, dict[str, str | None]] = {}


def _raw_split(paths: ProjectPaths, item: dict) -> str | None:
    """Split written by the extractor in the v3 manifest, by the item's face file."""
    sub = item["dataset"]
    if sub not in _RAW_SPLITS:
        candidates = [paths.processed / sub / f"manifest_{sub}_v3.json", paths.processed / f"manifest_{sub}_v3.json"]
        manifest = next(c for c in candidates if c.is_file())
        entries = json.loads(manifest.read_text(encoding="utf-8"))["entries"]
        _RAW_SPLITS[sub] = {str(paths.processed / sub / "faces" / e["frame_path"]): e.get("split") for e in entries}
    return _RAW_SPLITS[sub][item["rgb_path"]]


def _expected_records(paths: ProjectPaths, items: list[dict], ffpp_split: str | None) -> list:
    out = []
    for item in items:
        if item["dataset"] == "ffpp":
            split = ffpp_split
        elif item["dataset"] in V3_SETS:
            split = _raw_split(paths, item)
        else:
            split = "test"  # dfdc, dfdcp, wilddeepfake, df40, dolos: the converters read only the test split
        out.append(record_from_legacy_item(item, paths, split=split))
    return out


def _assert_same(actual: list, expected: list, label: str) -> None:
    assert len(actual) == len(expected), f"{label}: {len(actual)} records, src_v3 has {len(expected)}"
    for index, (a, e) in enumerate(zip(actual, expected)):
        if a != e:
            raise AssertionError(f"{label}: first difference at index {index}\n  catalog: {a}\n  src_v3 : {e}")


def _items(result) -> list[dict]:
    items, meta = result
    assert meta.get("status") == "ok", meta
    return items


def _call_table(ds, cfg, paths):
    """catalog entry -> (src_v3 loader call, split of the FF++ records)."""
    four = list(cfg.FFPP_MANIPULATIONS)
    P = paths.processed
    return {
        "ffpp_c23": (lambda: ds.load_ffpp_v3_items("test", ["c23"], four, [], P), "test"),
        "ffpp_c40": (lambda: ds.load_ffpp_v3_items("test", ["c40"], four, [], P), "test"),
        "ffpp_c23_train": (lambda: ds.load_ffpp_v3_items(split="train", compressions=["c23"], manipulations=four, exclude_manipulations=None, processed_root=str(P)), "train"),
        "ffpp_c23_val": (lambda: ds.load_ffpp_v3_items("val", ["c23"], four, [], P), "val"),
        "ffpp_c40_val": (lambda: ds.load_ffpp_v3_items("val", ["c40"], four, [], P), "val"),
        "faceshifter_c23": (lambda: ds.load_faceshifter_v3_items(["c23"], P), "test"),
        "faceshifter_c40": (lambda: ds.load_faceshifter_v3_items(["c40"], P), "test"),
        "dfd_c23": (lambda: ds.load_dfd_v3_items(["c23"], P, mask_guided=False), None),
        "dfd_c40": (lambda: ds.load_dfd_v3_items(["c40"], P, mask_guided=False), None),
        "dfd_maskguided_c23": (lambda: ds.load_dfd_v3_items(["c23"], P, mask_guided=True), None),
        "dfd_maskguided_c40": (lambda: ds.load_dfd_v3_items(["c40"], P, mask_guided=True), None),
        "ffiw10k": (lambda: ds.load_ffiw10k_items(P), None),
        "dfdc": (lambda: ds.load_dfdc_items(paths.dfdc, "test"), None),
        "dfdcp": (lambda: ds.load_dfdcp_items(paths.dfdc, "test"), None),
        "wilddeepfake": (lambda: ds.load_wilddeepfake_items(paths.wilddeepfake, 16), None),
        "df40": (lambda: ds.load_df40_items(paths.df40, ["FS", "FR", "EFS", "FE"], None), None),
        "dolos": (lambda: ds.load_dolos_items(paths.dolos, ["lama", "ldm", "pluralistic", "repaint-p2-9k"]), None),
        "celebdf_v2": (lambda: ds.load_celebdf_v3_items(P, paths.celebdf), None),
        # evaluate_v3._build_real_on_real_dataset
        "real_on_real": (lambda: ds.load_ffpp_v3_items("test", ["c23"], four, [], P), "test"),
    }


_PROCESSED = {"faceshifter": ("ffpp", "faceshifter"), "real_on_real": ("ffpp",), "dfd_maskguided": ("dfd", "dfd_maskguided")}


def _legacy_items(name: str, ds, cfg, paths, catalog) -> tuple[list[dict], str | None]:
    """Items of the src_v3 loader call for a catalog entry, with threaded folder listings."""
    base = name.removesuffix("_train").removesuffix("_val").removesuffix("_c23").removesuffix("_c40").removesuffix("_v2")
    sets = _PROCESSED.get(base, (base,) if base in ("ffpp", *V3_SETS) else ())
    warm_processed(ds, paths.processed, *sets)
    if base in ("dfdc", "dfdcp"):
        warm_listings(ds, {str(r.face_file(paths).parent) for r in catalog.records(name)})
    call, ffpp_split = _call_table(ds, cfg, paths)[name]
    with threaded_walk():
        return _items(call()), ffpp_split


def test_every_catalog_entry_has_a_src_v3_call(ds, cfg, paths, catalog):
    assert sorted(_call_table(ds, cfg, paths)) == sorted(catalog.names())


ENTRIES = [
    "ffpp_c23", "ffpp_c40", "ffpp_c23_train", "ffpp_c23_val", "ffpp_c40_val", "faceshifter_c23", "faceshifter_c40",
    "dfd_c23", "dfd_c40", "dfd_maskguided_c23", "dfd_maskguided_c40", "ffiw10k", "dfdc", "dfdcp", "wilddeepfake",
    "df40", "dolos", "celebdf_v2", "real_on_real",
]


@pytest.mark.parametrize("name", ENTRIES)
def test_catalog_entry_equals_src_v3(name, ds, cfg, paths, catalog, monkeypatch):
    if name == "celebdf_v2" and not (paths.manifests / "celebdf.json").is_file():
        pytest.skip("celebdf manifest (extractor output for Celeb-DF) does not exist yet")
    if name == "df40":
        # src_v3 walks all ~45k DF40 image folders to find the one dataset_json folder (~20 min on the
        # container's Windows mount). Only that search is replaced; the item loading stays src_v3's.
        monkeypatch.setattr(ds, "_df40_json_files", find_json_files)
    items, ffpp_split = _legacy_items(name, ds, cfg, paths, catalog)
    expected = _expected_records(paths, items, ffpp_split)
    actual = catalog.records(name)
    print(f"\n[{name}] catalog={len(actual)} src_v3={len(expected)} real={sum(r.label == 0 for r in actual)} fake={sum(r.label == 1 for r in actual)}")
    if name == "df40":
        # Intentional difference: src_v3 does not read .gif and so misses 247 MidJourney fakes.
        gifs = [r for r in actual if r.face_path.lower().endswith(".gif")]
        assert len(gifs) == 247 and {(r.manipulation, r.label) for r in gifs} == {("MidJourney", 1)}
        actual = [r for r in actual if not r.face_path.lower().endswith(".gif")]
        # Intentional difference: src_v3 lists 9 zero-byte images and then fails to read them.
        empty = {r.face_path for r in expected if r.face_file(paths).stat().st_size == 0}
        assert len(empty) == 9 and not empty & {r.face_path for r in actual}
        expected = [r for r in expected if r.face_path not in empty]
    if name == "dolos":
        # Known src_v3 bug: it looks for the masks in folders that do not exist and finds none.
        assert not any(r.has_mask for r in expected)
        assert all(r.has_mask and Path(r.mask_path).name == Path(r.face_path).name
                   and Path(r.mask_path).parts[:3] == Path(r.face_path).parts[:3] for r in actual if r.label == 1)
        actual = [replace(r, mask_root=None, mask_path=None) for r in actual]
    _assert_same(actual, expected, name)


def test_train_exclude_override_equals_src_v3(ds, cfg, paths, catalog):
    warm_processed(ds, paths.processed, "ffpp")
    four = list(cfg.FFPP_MANIPULATIONS)
    for excluded in (["NeuralTextures"], ["NeuralTextures", "FaceSwap"]):
        items = _items(ds.load_ffpp_v3_items(split="train", compressions=["c23"], manipulations=four, exclude_manipulations=excluded, processed_root=str(paths.processed)))
        expected = _expected_records(paths, items, "train")
        actual = catalog.records("ffpp_c23_train", exclude_manipulations=excluded)
        print(f"\n[ffpp_c23_train -{'/'.join(excluded)}] catalog={len(actual)} src_v3={len(expected)}")
        _assert_same(actual, expected, f"ffpp_c23_train exclude {excluded}")
        assert not {r.manipulation for r in actual} & set(excluded)


def test_ffpp_splits_equal_src_v3_for_every_manifest_video(ds, cfg, paths):
    splits_dict = cfg.load_official_ffpp_splits()  # the cache exists and is valid: nothing is written
    splits = FfppSplits.from_paths(paths)
    assert splits.split_hash == splits_dict["split_hash"]
    for name in ("train", "val", "test"):
        assert sorted(splits.base_ids(name)) == splits_dict[name]["base_ids"]
    video_ids = set()
    for sub in ("ffpp", "faceshifter"):
        manifest = paths.processed / f"manifest_{sub}_v3.json"
        if manifest.is_file():
            video_ids |= {e["video_id"] for e in json.loads(manifest.read_text(encoding="utf-8"))["entries"]}
    assert len(video_ids) > 1000

    import os

    for vid in sorted(video_ids):
        base = os.path.basename(vid.replace("\\", "/"))
        candidates = [vid, base, os.path.splitext(base)[0]]
        expected = None
        for split in ("train", "val", "test"):  # what _filter_ffpp_official(split) would keep
            if any(c and ds._call_is_in_official(c, split, splits_dict) for c in candidates):
                expected = split
                break
        assert splits.split_of(vid) == expected, vid
        assert expected == cfg.get_split_for_video(splits_dict, vid), vid
