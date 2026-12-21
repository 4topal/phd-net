from __future__ import annotations

import textwrap

import pytest

from phdnet.data.catalog import Catalog, CatalogError, dedupe_records, filter_records, PartFilters
from phdnet.data.schema import FrameRecord, write_manifest
from phdnet.config.schema import ConfigError
from tests.data_fixtures import make_paths


def rec(label, manipulation, compression="c23", split=None, path=None, video="v", dataset="ffpp", root="processed"):
    return FrameRecord(
        dataset=dataset, label=label, manipulation=manipulation, compression=compression, video_id=video, frame_index=0,
        face_idx=0, face_root=root, face_path=path or f"{dataset}/faces/{manipulation}/{compression}/{video}.png", split=split,
    )


MIXED = [
    rec(0, "youtube", "c23", "train", video="a"),
    rec(0, "youtube", "C40", "test", video="b"),
    rec(1, "Deepfakes", "c23", "train", video="c"),
    rec(1, "NeuralTextures", "c23", "test", video="d"),
    rec(1, "deepfakes", "c40", "test", video="e"),
    rec(1, "DeepFakeDetection", "c23", "test", video="f"),
]


def ids(records):
    return [r.video_id for r in records]


def test_filters_replicate_filter_items_common():
    f = lambda **kw: ids(filter_records(MIXED, PartFilters(**kw)))
    assert f() == list("abcdef")
    assert f(split="test") == list("bdef")
    assert f(split="train", labels=[1]) == ["c"]
    assert f(compressions=["C23"]) == list("acdf")          # case-insensitive compression
    assert f(compressions=["c40"]) == list("be")
    # `manipulations` restricts fakes only, case-insensitively; reals always pass it
    assert f(manipulations=["deepfakes"]) == ["a", "b", "c", "e"]
    assert f(manipulations=["Deepfakes", "NeuralTextures"]) == list("abcde")
    # `exclude_manipulations` applies to every record
    assert f(exclude_manipulations=["NEURALTEXTURES"]) == list("abcef")
    assert f(exclude_manipulations=["youtube"]) == list("cdef")
    assert f(manipulations=["Deepfakes"], exclude_manipulations=["deepfakes"]) == ["a", "b"]
    assert f(exclude_manipulations=[]) == list("abcdef")
    assert f(manipulations=[]) == ["a", "b"]


def test_dedupe_keeps_first_of_file_label_manipulation():
    a = rec(0, "real", path="x.png")
    b = rec(0, "real", path="x.png", video="other")
    c = rec(1, "fake", path="x.png")
    d = rec(0, "real", path="x.png", root="datasets")
    assert dedupe_records([a, b, c, d]) == [a, c, d]


@pytest.fixture
def env(tmp_path):
    paths = make_paths(tmp_path)
    write_manifest(paths.manifests / "main.json", MIXED, {"converter": "t"})
    extra = [rec(1, "FaceShifter", "c23", "test", video="g", dataset="fs"), rec(0, "youtube", "c23", "train", video="a")]
    write_manifest(paths.manifests / "extra.json", extra, {"converter": "t"})
    yaml_path = tmp_path / "catalog.yaml"
    yaml_path.write_text(textwrap.dedent("""
        entries:
          test_c23:
            parts:
              - manifest: main
                split: test
                compressions: [c23]
          fakes_ordered:
            dedupe: true
            description: reals of main then extra; the repeated real is dropped
            parts:
              - manifest: main
                labels: [0]
              - manifest: extra
          train_nt:
            parts:
              - manifest: main
                split: train
                manipulations: [Deepfakes, NeuralTextures]
          empty:
            parts:
              - manifest: main
                split: val
          unbuilt:
            parts:
              - manifest: nothing
    """), encoding="utf-8")
    return Catalog.from_yaml(yaml_path, paths), paths


def test_entries_order_and_names(env):
    catalog, _ = env
    assert catalog.names() == ["test_c23", "fakes_ordered", "train_nt", "empty", "unbuilt"]
    assert ids(catalog.records("test_c23")) == ["d", "f"]
    assert ids(catalog.records("fakes_ordered")) == ["a", "b", "g"]  # a (extra) deduped; order main then extra


def test_overrides_replace_filters_in_every_part(env):
    catalog, _ = env
    assert ids(catalog.records("train_nt")) == ["a", "c"]
    assert ids(catalog.records("train_nt", exclude_manipulations=["Deepfakes"])) == ["a"]
    assert ids(catalog.records("test_c23", split="train")) == ["a", "c"]
    assert ids(catalog.records("fakes_ordered", labels=[1])) == ["c", "d", "e", "f", "g"]
    with pytest.raises(CatalogError, match="unknown filter"):
        catalog.records("test_c23", splits="test")
    with pytest.raises(ConfigError):
        catalog.records("test_c23", labels=["x"])


def test_errors_are_loud(env):
    catalog, _ = env
    with pytest.raises(CatalogError, match="unknown catalog entry 'nope'"):
        catalog.records("nope")
    with pytest.raises(CatalogError, match="selected no records"):
        catalog.records("empty")
    with pytest.raises(CatalogError, match="not built"):
        catalog.records("unbuilt")


def test_manifest_is_read_once_per_catalog(env, monkeypatch):
    catalog, paths = env
    catalog.records("test_c23")
    (paths.manifests / "main.json").unlink()
    assert ids(catalog.records("test_c23")) == ["d", "f"]  # served from the cache


def test_yaml_rejects_unknown_keys(tmp_path):
    paths = make_paths(tmp_path)
    bad = tmp_path / "bad.yaml"
    bad.write_text("entries:\n  x:\n    parts:\n      - manifest: m\n        splitt: test\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="splitt"):
        Catalog.from_yaml(bad, paths)


def test_shipped_catalog_is_valid_and_complete():
    from pathlib import Path

    catalog = Catalog.from_yaml(Path(__file__).resolve().parents[2] / "configs" / "data" / "catalog.yaml", make_paths(Path("/nonexistent")))
    assert set(catalog.names()) == {
        "ffpp_c23", "ffpp_c40", "ffpp_c23_train", "ffpp_c23_val", "ffpp_c40_val", "faceshifter_c23", "faceshifter_c40",
        "dfd_c23", "dfd_c40", "dfd_maskguided_c23", "dfd_maskguided_c40", "ffiw10k", "dfdc", "dfdcp", "wilddeepfake",
        "df40", "dolos", "celebdf_v2", "real_on_real",
    }
    assert [p.manifest for p in catalog.entry("wilddeepfake").parts] == ["wilddeepfake_16f"]
    assert catalog.entry("faceshifter_c23").dedupe is True
