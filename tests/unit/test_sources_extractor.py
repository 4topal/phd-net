from __future__ import annotations

import json

import pytest

from phdnet.data.schema import read_manifest
from phdnet.data.sources import SOURCES
from phdnet.data.sources.base import SourceError
from phdnet.data.sources.build import build_manifests, make_converter, parse_overrides
from phdnet.config.schema import ConfigError
from phdnet.utils.hashing import sha256_file
from tests.data_fixtures import TEST_IDS, TRAIN_IDS, VAL_IDS, entry, make_paths, touch, write_extractor_manifest, write_split_cache


def _ffpp_entries():
    return [
        entry("unsplit/c23/youtube/000/frame_00000_face00.png", 0, "youtube", "000"),
        entry("unsplit/c23/youtube/000/frame_00001_face00.png", 0, "youtube", "000", frame_index=1),
        entry(f"unsplit/c23/Deepfakes/{TRAIN_IDS[1]}_{TRAIN_IDS[2]}/frame_00000_face00.png", 1, "Deepfakes", f"{TRAIN_IDS[1]}_{TRAIN_IDS[2]}",
              mask_path=f"unsplit/c23/Deepfakes/{TRAIN_IDS[1]}_{TRAIN_IDS[2]}/frame_00000_face00.png"),
        entry(f"unsplit/c40/Face2Face/{VAL_IDS[0]}_{VAL_IDS[1]}/frame_00003_face00.png", 1, "Face2Face", f"{VAL_IDS[0]}_{VAL_IDS[1]}", compression="c40", frame_index=3),
        entry(f"unsplit/c23/youtube/{TEST_IDS[0]}/frame_00000_face00.png", 0, "youtube", TEST_IDS[0]),
        entry(f"unsplit/c23/Deepfakes/{TRAIN_IDS[0]}_{TEST_IDS[0]}/frame_00000_face00.png", 1, "Deepfakes", f"{TRAIN_IDS[0]}_{TEST_IDS[0]}"),
    ]


@pytest.fixture
def paths(tmp_path):
    return make_paths(tmp_path)


def test_all_sources_registered():
    assert set(SOURCES.names()) == {
        "celebdf", "df40", "dfd", "dfd_maskguided", "dfdc", "dfdcp", "dolos", "faceshifter", "ffiw10k", "ffpp", "wilddeepfake",
    }


def test_ffpp_records_and_header(paths):
    write_split_cache(paths)
    manifest = write_extractor_manifest(paths, "ffpp", _ffpp_entries())
    records, header = SOURCES.get("ffpp")().convert(paths)
    assert [r.video_id for r in records] == ["000", "000", f"{TRAIN_IDS[1]}_{TRAIN_IDS[2]}", f"{VAL_IDS[0]}_{VAL_IDS[1]}", TEST_IDS[0], f"{TRAIN_IDS[0]}_{TEST_IDS[0]}"]
    assert [r.split for r in records] == ["train", "train", "train", "val", "test", None]  # last pair crosses splits
    first = records[0]
    assert (first.dataset, first.label, first.manipulation, first.compression) == ("ffpp", 0, "youtube", "c23")
    assert (first.face_root, first.face_path) == ("processed", "ffpp/faces/unsplit/c23/youtube/000/frame_00000_face00.png")
    assert first.mask_path is None and first.mask_root is None
    masked = records[2]
    assert (masked.mask_root, masked.mask_path) == ("processed", f"ffpp/masks/unsplit/c23/Deepfakes/{TRAIN_IDS[1]}_{TRAIN_IDS[2]}/frame_00000_face00.png")
    assert records[3].frame_index == 3 and records[3].compression == "c40"
    assert header["converter"] == "ffpp" and header["manifest_name"] == "ffpp"
    assert header["num_records"] == 6 and header["num_real"] == 3 and header["num_fake"] == 3
    assert header["split_hash"] == "0" * 64
    assert header["records_per_split"] == {"train": 3, "val": 1, "test": 1, "none": 1}
    shas = {(item["root"], item["path"]): item["sha256"] for item in header["inputs"]}
    assert shas[("processed", "manifest_ffpp_v3.json")] == sha256_file(manifest)
    assert ("outputs", "splits/ffpp_official_splits.json") in shas
    assert header["params"] == {"check_files": True}


def test_order_is_deterministic(paths):
    write_split_cache(paths)
    write_extractor_manifest(paths, "ffpp", _ffpp_entries())
    one, _ = SOURCES.get("ffpp")().convert(paths)
    two, _ = SOURCES.get("ffpp")().convert(paths)
    assert one == two


def test_missing_face_file_is_an_error(paths):
    write_split_cache(paths)
    entries = _ffpp_entries()
    write_extractor_manifest(paths, "ffpp", entries)
    (paths.processed / "ffpp" / "faces" / entries[1]["frame_path"]).unlink()
    (paths.processed / "ffpp" / "faces" / entries[4]["frame_path"]).unlink()
    with pytest.raises(SourceError, match=r"2 referenced ffpp face file\(s\) do not exist; first: .*frame_00001_face00.png"):
        SOURCES.get("ffpp")().convert(paths)


def test_missing_mask_file_is_an_error(paths):
    write_split_cache(paths)
    entries = _ffpp_entries()
    write_extractor_manifest(paths, "ffpp", entries)
    (paths.processed / "ffpp" / "masks" / entries[2]["mask_path"]).unlink()
    with pytest.raises(SourceError, match=r"1 referenced ffpp mask file\(s\)"):
        SOURCES.get("ffpp")().convert(paths)


def test_check_files_false_skips_the_check(paths):
    write_split_cache(paths)
    write_extractor_manifest(paths, "ffpp", _ffpp_entries(), create_files=False)
    records, header = make_converter("ffpp", {"check_files": False}).convert(paths)
    assert len(records) == 6 and header["params"]["check_files"] is False


@pytest.mark.parametrize("missing", ["frame_path", "label", "manipulation", "video_id", "frame_index"])
def test_entry_without_required_key_is_an_error(paths, missing):
    write_split_cache(paths)
    entries = _ffpp_entries()
    del entries[0][missing]
    write_extractor_manifest(paths, "ffpp", entries, create_files=False)
    with pytest.raises(SourceError, match=missing):
        make_converter("ffpp", {"check_files": False}).convert(paths)


def test_bad_label_and_escaping_path(paths):
    write_split_cache(paths)
    entries = _ffpp_entries()
    entries[0]["label"] = 2
    write_extractor_manifest(paths, "ffpp", entries, create_files=False)
    with pytest.raises(SourceError, match="label"):
        make_converter("ffpp", {"check_files": False}).convert(paths)
    entries[0]["label"] = 0
    entries[0]["frame_path"] = "../../etc/passwd"
    write_extractor_manifest(paths, "ffpp", entries, create_files=False)
    with pytest.raises(SourceError, match="escapes"):
        make_converter("ffpp", {"check_files": False}).convert(paths)


def test_missing_or_malformed_manifest(paths):
    with pytest.raises(SourceError, match="not found"):
        SOURCES.get("dfd")().convert(paths)
    target = paths.processed / "manifest_dfd_v3.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"items": []}), encoding="utf-8")
    with pytest.raises(SourceError, match="entries"):
        SOURCES.get("dfd")().convert(paths)


def test_dfd_copies_manifest_split_and_subdir_manifest_wins(paths):
    entries = [
        entry("c23/actors/01__a/frame_00000_face00.png", 0, "actors", "01__a", split="test", dataset="dfd"),
        entry("c23/DeepFakeDetection/01_02__a__B/frame_00000_face00.png", 1, "DeepFakeDetection", "01_02__a__B", split="test", dataset="dfd"),
    ]
    write_extractor_manifest(paths, "dfd", entries)
    records, _ = SOURCES.get("dfd")().convert(paths)
    assert [r.split for r in records] == ["test", "test"]
    assert [r.dataset for r in records] == ["dfd", "dfd"]


def test_dfd_maskguided_keeps_its_dataset_name_and_masks(paths):
    e = entry("c23/DeepFakeDetection/v/frame_00000_face00.png", 1, "DeepFakeDetection", "v", split="test", dataset="dfd_maskguided",
              mask_path="c23/DeepFakeDetection/v/frame_00000_face00.png")
    write_extractor_manifest(paths, "dfd_maskguided", [e])
    (record,), header = SOURCES.get("dfd_maskguided")().convert(paths)
    assert record.dataset == "dfd_maskguided"
    assert record.face_path == "dfd_maskguided/faces/c23/DeepFakeDetection/v/frame_00000_face00.png"
    assert record.mask_path == "dfd_maskguided/masks/c23/DeepFakeDetection/v/frame_00000_face00.png"
    assert header["converter"] == "dfd_maskguided"


def test_ffiw10k_defaults_compression_and_counts_it(paths):
    entries = [
        entry("val/source/val_0/frame_00044_face00.png", 0, "source", "val_0", compression=None, frame_index=44, split="val", dataset="ffiw10k"),
        entry("val/target/val_1/frame_00000_face00.png", 1, "target", "val_1", compression=None, split="val", dataset="ffiw10k"),
    ]
    write_extractor_manifest(paths, "ffiw10k", entries)
    records, header = SOURCES.get("ffiw10k")().convert(paths)
    assert [r.compression for r in records] == ["raw", "raw"]
    assert header["defaulted_compression"] == 2
    assert [r.split for r in records] == ["val", "val"]


def test_faceshifter_official_ids_drop_outside_fakes_but_keep_reals(paths):
    entries = [
        entry("c23/860_861/f.png", 1, "FaceShifter", "860_861", split="test", dataset="faceshifter"),
        entry("c23/862_863/f.png", 1, "FaceShifter", "862_863", split="test", dataset="faceshifter"),
        entry("c23/860/f.png", 0, "youtube", "860", split="test", dataset="faceshifter"),
    ]
    write_extractor_manifest(paths, "faceshifter", entries, official_test_ids=["860_861.mp4"])
    records, header = SOURCES.get("faceshifter")().convert(paths)
    assert [r.video_id for r in records] == ["860_861", "860"]
    assert header["official_140_count"] == 1 and header["dropped_outside_official"] == 1


def test_faceshifter_without_official_list_keeps_everything(paths):
    write_extractor_manifest(paths, "faceshifter", [entry("c23/860_861/f.png", 1, "FaceShifter", "860_861", split="test", dataset="faceshifter")])
    records, header = SOURCES.get("faceshifter")().convert(paths)
    assert len(records) == 1 and header["official_140_count"] == 0


def test_celebdf_official_list_filters_and_defaults(paths):
    entries = [
        entry("Celeb-real/id0_0000/f.png", 0, "celebdf_real", "id0_0000", compression=None, split="test", dataset="celebdf"),
        entry("Celeb-synthesis/id0_id1_0001/f.png", 1, "celebdf_fake", "id0_id1_0001", compression=None, split="test", dataset="celebdf"),
        entry("Celeb-synthesis/id2_id3_0002/f.png", 1, "celebdf_fake", "id2_id3_0002", compression=None, split="test", dataset="celebdf"),
    ]
    write_extractor_manifest(paths, "celebdf", entries, official_518_test_list=["Celeb-real/id0_0000.mp4", "Celeb-synthesis/id0_id1_0001.mp4"])
    records, header = SOURCES.get("celebdf")().convert(paths)
    assert [r.video_id for r in records] == ["id0_0000", "id0_id1_0001"]
    assert {r.compression for r in records} == {"raw"}
    assert header["official_518_verified"] is True and header["official_518_count"] == 2


def test_celebdf_without_official_list(paths):
    write_extractor_manifest(paths, "celebdf", [entry("Celeb-real/a/f.png", 0, "celebdf_real", "a", compression=None, dataset="celebdf")])
    records, header = SOURCES.get("celebdf")().convert(paths)
    assert len(records) == 1 and header["official_518_verified"] is False


def test_unavailable_reason(paths):
    assert "not found" in SOURCES.get("dfd").unavailable_reason(paths)
    write_extractor_manifest(paths, "dfd", [entry("c23/a/f.png", 0, "actors", "a", dataset="dfd")])
    assert SOURCES.get("dfd").unavailable_reason(paths) is None


def test_parse_overrides_and_params():
    assert parse_overrides(["wilddeepfake.frames_per_sequence=16", "df40.categories=[FS, FR]"]) == {
        "wilddeepfake": {"frames_per_sequence": 16}, "df40": {"categories": ["FS", "FR"]},
    }
    with pytest.raises(SourceError):
        parse_overrides(["nosuch.x=1"])
    with pytest.raises(SourceError):
        parse_overrides(["wilddeepfake=1"])
    with pytest.raises(ConfigError):
        make_converter("wilddeepfake", {"bogus": 1})


def test_build_manifests_writes_v2_files_and_skips_when_asked(paths):
    write_split_cache(paths)
    write_extractor_manifest(paths, "ffpp", _ffpp_entries())
    results = build_manifests(["ffpp", "dfd"], paths, skip_unavailable=True)
    assert [r.skipped_reason is None for r in results] == [True, False]
    assert results[0].manifest == paths.manifests / "ffpp.json" and results[0].num_records == 6
    records, header = read_manifest(results[0].manifest)
    assert len(records) == 6 and header["source"]["converter"] == "ffpp"
    with pytest.raises(SourceError, match="dfd"):
        build_manifests(["dfd"], paths)


def test_build_names_wilddeepfake_by_frame_count(paths):
    for sub in ("real_test/a", "fake_test/b"):
        touch(paths.wilddeepfake / sub / "1.png")
    (result,) = build_manifests(["wilddeepfake"], paths, {"wilddeepfake": {"frames_per_sequence": 8}})
    assert result.manifest.name == "wilddeepfake_8f.json"
