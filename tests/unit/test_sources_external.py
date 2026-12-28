from __future__ import annotations

import json

import numpy as np
import pytest

from phdnet.data.sources import SOURCES
from phdnet.data.sources.base import SourceError
from phdnet.data.sources.build import make_converter
from tests.data_fixtures import make_paths, touch


@pytest.fixture
def paths(tmp_path):
    return make_paths(tmp_path)


# --- DFDC / DFDC-P -----------------------------------------------------------------------------


def _dfdc_tree(paths, n_frames=3, missing=()):
    """DFDC.json with 1 real and 2 fake test videos, plus a train video that must be ignored."""
    def video(name, label):
        frames = [f"DFDC\\{name}\\{i:03d}.png" for i in range(n_frames)]
        for i, rel in enumerate(frames):
            if (name, i) not in missing:
                touch(paths.dfdc / rel.replace("\\", "/"))
        return {"label": label, "frames": frames}

    data = {"DFDC": {
        "DFDC_Real": {"test": {"r1": video("r1", 0)}, "train": {"rt": {"label": 0, "frames": ["x.png"]}}},
        "DFDC_Fake": {"test": {"f1": video("f1", 1), "f2": video("f2", 1)}, "train": {}},
    }}
    (paths.dfdc).mkdir(parents=True, exist_ok=True)
    (paths.dfdc / "DFDC.json").write_text(json.dumps(data), encoding="utf-8")


def test_dfdc_records(paths):
    _dfdc_tree(paths)
    records, header = make_converter("dfdc", {"expected_videos": 3}).convert(paths)
    assert [r.video_id for r in records] == ["DFDC_Real/r1"] * 3 + ["DFDC_Fake/f1"] * 3 + ["DFDC_Fake/f2"] * 3
    first = records[0]
    assert (first.dataset, first.label, first.manipulation, first.compression, first.split) == ("dfdc", 0, "real", "raw", "test")
    assert (first.face_root, first.face_path) == ("dfdc", "DFDC/r1/000.png")
    assert records[3].manipulation == "DFDC_Fake" and records[3].label == 1
    assert [r.frame_index for r in records[:3]] == [0, 1, 2]
    assert header["num_videos"] == 3 and header["videos_per_class"] == {"DFDC_Real": 1, "DFDC_Fake": 2}
    assert header["missing_frames"] == 0
    assert (header["inputs"][0]["root"], header["inputs"][0]["path"]) == ("dfdc", "DFDC.json")
    assert len(header["inputs"][0]["sha256"]) == 64


def test_dfdc_missing_frames_are_counted_not_loaded(paths):
    _dfdc_tree(paths, missing={("f1", 1)})
    records, header = make_converter("dfdc", {"expected_videos": None}).convert(paths)
    assert len(records) == 8 and header["missing_frames"] == 1
    # frame_index keeps the position in the JSON, so the gap is visible
    assert [r.frame_index for r in records if r.video_id == "DFDC_Fake/f1"] == [0, 2]


def test_dfdc_expected_video_count_is_enforced(paths):
    _dfdc_tree(paths)
    with pytest.raises(SourceError, match="3 videos .* expected 4704"):
        SOURCES.get("dfdc")().convert(paths)


def test_dfdc_frame_subsampling_matches_linspace(paths):
    _dfdc_tree(paths, n_frames=10)
    records, _ = make_converter("dfdc", {"expected_videos": None, "max_frames_per_video": 4}).convert(paths)
    kept = [r.frame_index for r in records if r.video_id == "DFDC_Real/r1"]
    assert kept == list(range(4))  # indexes are renumbered after subsampling, as the reference does
    assert [r.face_path for r in records if r.video_id == "DFDC_Real/r1"] == [
        f"DFDC/r1/{i:03d}.png" for i in sorted({int(round(float(x))) for x in np.linspace(0, 9, 4)})
    ]


def test_dfdc_no_readable_frames_and_missing_json(paths):
    with pytest.raises(SourceError, match="not found"):
        SOURCES.get("dfdc")().convert(paths)
    assert SOURCES.get("dfdc").unavailable_reason(paths) is not None
    _dfdc_tree(paths, missing={(v, i) for v in ("r1", "f1", "f2") for i in range(3)})
    with pytest.raises(SourceError, match="no readable frames"):
        make_converter("dfdc", {"expected_videos": None}).convert(paths)


def test_dfdcp_classes_keep_fake_a_and_b_apart(paths):
    for cls, mp in (("DFDCP_Real", "real"), ("DFDCP_FakeA", "A"), ("DFDCP_FakeB", "B")):
        touch(paths.dfdc / "DFDCP" / mp / "v.png")
    data = {"DFDCP": {
        "DFDCP_Real": {"test": {"v": {"label": 0, "frames": ["DFDCP\\real\\v.png"]}}},
        "DFDCP_FakeA": {"test": {"v": {"label": 1, "frames": ["DFDCP\\A\\v.png"]}}},
        "DFDCP_FakeB": {"test": {"v": {"label": 1, "frames": ["DFDCP\\B\\v.png"]}}},
    }}
    (paths.dfdc / "DFDCP.json").write_text(json.dumps(data), encoding="utf-8")
    records, _ = make_converter("dfdcp", {"expected_videos": 3}).convert(paths)
    assert [(r.video_id, r.manipulation, r.label) for r in records] == [
        ("DFDCP_Real/v", "real", 0), ("DFDCP_FakeA/v", "DFDCP_FakeA", 1), ("DFDCP_FakeB/v", "DFDCP_FakeB", 1)]
    assert {r.dataset for r in records} == {"dfdcp"}


def test_json_candidates_follow_the_expected_order(paths):
    cands = SOURCES.get("dfdc").json_candidates(paths)
    assert cands[0] == paths.dfdc / "DFDC.json" and cands[1] == paths.datasets / "DFDC.json"


# --- WildDeepfake ------------------------------------------------------------------------------


def _wdf_tree(paths):
    for i in range(1, 6):
        touch(paths.wilddeepfake / "real_test" / "7" / f"{i}.png")
    for i in (1, 2, 10):
        touch(paths.wilddeepfake / "fake_test" / "3" / f"{i}.png")
    touch(paths.wilddeepfake / "fake_test" / "3" / "notes.txt")


def test_wilddeepfake_sampling_and_natural_order(paths):
    _wdf_tree(paths)
    records, header = make_converter("wilddeepfake", {"frames_per_sequence": 3}).convert(paths)
    real = [r for r in records if r.label == 0]
    fake = [r for r in records if r.label == 1]
    assert [r.face_path for r in real] == ["real_test/7/1.png", "real_test/7/3.png", "real_test/7/5.png"]
    assert [r.frame_index for r in real] == [0, 2, 4]
    assert [r.face_path for r in fake] == ["fake_test/3/1.png", "fake_test/3/2.png", "fake_test/3/10.png"]  # 10 after 2
    assert (real[0].video_id, real[0].manipulation, fake[0].manipulation, real[0].split) == ("real_test/7", "real", "fake", "test")
    assert records[0].face_root == "wilddeepfake" and records[0].compression == "raw"
    assert header["num_sequences"] == 2


def test_wilddeepfake_manifest_name_and_missing_root(paths):
    assert make_converter("wilddeepfake", {"frames_per_sequence": 16}).manifest_name == "wilddeepfake_16f"
    assert SOURCES.get("wilddeepfake").unavailable_reason(paths) is not None
    paths.wilddeepfake.mkdir(parents=True)
    with pytest.raises(SourceError, match="no WildDeepfake"):
        SOURCES.get("wilddeepfake")().convert(paths)


# --- DF40 --------------------------------------------------------------------------------------


def _df40_tree(paths):
    root = paths.df40
    json_dir = root / "dataset_json-x" / "dataset_json"
    json_dir.mkdir(parents=True)
    # blendface: fakes and reals shared with the FF++ real folder
    touch(root / "blendface" / "ff" / "001" / "000.png")
    touch(root / "blendface" / "ff" / "001" / "001.png")
    touch(root / "FaceForensics++_real_data_for_DF40" / "FaceForensics++" / "original_sequences" / "youtube" / "c23" / "frames" / "001" / "000.png")
    blend = {"FaceSwap_blendface": {
        "blendface_Real": {"test": {"001": {"frames": ["./FaceForensics++/original_sequences/youtube/c23/frames/001/000.png"]}}},
        "blendface_Fake": {"test": {"001": {"frames": ["DF40/blendface/ff/001/000.png", "DF40/blendface/ff/001/001.png", "DF40/blendface/ff/001/002.png"]}}},
    }}
    (json_dir / "blendface_ff.json").write_text(json.dumps(blend), encoding="utf-8")
    # heygen has its own reals
    touch(root / "heygen" / "real" / "a" / "000.png")
    touch(root / "heygen" / "fake" / "a" / "000.png")
    heygen = {"FaceReenact_heygen": {
        "heygen_real": {"test": {"a": {"frames": ["DF40/heygen/real/a/000.png"]}}},
        "heygen_fake": {"test": {"a": {"frames": ["DF40/heygen/fake/a/000.png"]}}},
    }}
    (json_dir / "heygen.json").write_text(json.dumps(heygen), encoding="utf-8")


def test_df40_reals_groups_categories(paths):
    _df40_tree(paths)
    records, header = make_converter("df40", {"categories": ["FS", "FR"], "methods": ["blendface", "heygen"]}).convert(paths)
    by = {(r.manipulation, r.label): r for r in records}
    blend_fake = [r for r in records if r.manipulation == "blendface"]
    assert [r.face_path for r in blend_fake] == ["blendface/ff/001/000.png", "blendface/ff/001/001.png"]
    assert blend_fake[0].video_id == "blendface/001" and blend_fake[0].category == "FS" and blend_fake[0].real_group == "ffpp"
    ffpp_real = [r for r in records if r.video_id == "ffpp_real/001"]
    assert len(ffpp_real) == 1 and ffpp_real[0].real_group == "ffpp" and ffpp_real[0].category is None
    assert ffpp_real[0].face_path.startswith("FaceForensics++_real_data_for_DF40/")
    heygen_real = [r for r in records if r.video_id == "heygen_real/a"][0]
    assert heygen_real.real_group == "heygen" and heygen_real.manipulation == "real"
    assert by[("heygen", 1)].category == "FR" and by[("heygen", 1)].real_group == "heygen"
    assert header["per_method"]["blendface"]["missing_frames"] == 1
    assert header["methods_used"] == ["blendface", "heygen"] and header["methods_missing"] == {}
    assert all(r.split == "test" and r.compression == "raw" and r.face_root == "df40" for r in records)


def test_df40_empty_files_are_counted_not_loaded(paths):
    _df40_tree(paths)
    (paths.df40 / "blendface" / "ff" / "001" / "001.png").write_bytes(b"")
    records, header = make_converter("df40", {"categories": ["FS"], "methods": ["blendface"]}).convert(paths)
    assert [r.face_path for r in records if r.label == 1] == ["blendface/ff/001/000.png"]
    stats = header["per_method"]["blendface"]
    assert (stats["empty_frames"], stats["missing_frames"], stats["fake_frames"]) == (1, 1, 1)


def test_df40_missing_method_is_reported_and_bad_params_rejected(paths):
    _df40_tree(paths)
    _, header = make_converter("df40", {"categories": ["FS"], "methods": ["blendface", "faceswap"]}).convert(paths)
    assert header["methods_missing"] == {"faceswap": "no json"}
    with pytest.raises(SourceError, match="categories"):
        make_converter("df40", {"categories": ["XX"]}).convert(paths)
    with pytest.raises(SourceError, match="methods"):
        make_converter("df40", {"categories": ["FS"], "methods": ["heygen"]}).convert(paths)


def test_df40_unavailable(paths):
    assert SOURCES.get("df40").unavailable_reason(paths) is not None
    _df40_tree(paths)
    assert SOURCES.get("df40").unavailable_reason(paths) is None


# --- DOLOS -------------------------------------------------------------------------------------


def _dolos_tree(paths):
    base = paths.dolos / "celebahq"
    touch(base / "real" / "test" / "10.png")
    touch(base / "real" / "test" / "9.png")
    touch(base / "fake" / "lama" / "images" / "test" / "10.png")
    touch(base / "fake" / "ldm" / "test" / "9.png")
    touch(base / "fake" / "ldm" / "masks" / "test" / "9.png")
    touch(base / "fake" / "ldm" / "masks" / "test" / "10.png")  # another method's image of the same name
    touch(base / "fake" / "other" / "images" / "test" / "1.png")
    touch(base / "masks" / "test" / "10.png")


def test_dolos_records(paths):
    _dolos_tree(paths)
    records, header = SOURCES.get("dolos")().convert(paths)
    assert [(r.manipulation, r.face_path) for r in records] == [
        ("real", "celebahq/real/test/9.png"), ("real", "celebahq/real/test/10.png"),
        ("lama", "celebahq/fake/lama/images/test/10.png"), ("ldm", "celebahq/fake/ldm/test/9.png"),
    ]
    assert all(r.invert_mask_polarity and r.split == "test" and r.dataset == "dolos" and r.face_root == "dolos" for r in records)
    assert [r.mask_path for r in records] == [None, "celebahq/masks/test/10.png", "celebahq/masks/test/10.png",
                                              "celebahq/fake/ldm/masks/test/9.png"]
    assert [r.video_id for r in records] == ["9", "10", "10", "9"]
    assert header["methods_found"] == ["lama", "ldm"] and header["methods_missing"] == ["pluralistic", "repaint-p2-9k"]


def test_dolos_methods_none_lists_every_folder(paths):
    _dolos_tree(paths)
    with pytest.raises(SourceError, match="1 DOLOS fakes have no mask.*other"):
        make_converter("dolos", {"methods": None}).convert(paths)
    records, header = make_converter("dolos", {"methods": None, "require_masks": False}).convert(paths)
    assert header["methods_found"] == ["lama", "ldm", "other"]
    assert {r.manipulation for r in records} == {"real", "lama", "ldm", "other"}


def test_dolos_empty_is_an_error(paths):
    paths.dolos.mkdir(parents=True)
    with pytest.raises(SourceError, match="no DOLOS images"):
        SOURCES.get("dolos")().convert(paths)


def test_df40_json_search_skips_image_folders(tmp_path):
    from phdnet.data.sources.df40 import find_json_files

    for rel in ("dataset_json-1/dataset_json/simswap_ff.json", "SimSwap/dataset_json/hidden.json", "dataset_json-1/other/x.json"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("{}", encoding="utf-8")
    assert list(find_json_files(str(tmp_path))) == ["simswap_ff.json"]
