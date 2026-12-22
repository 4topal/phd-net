from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from phdnet.data.splits import FfppSplits
from phdnet.extract.config import ExtractConfig
from phdnet.extract.jobs import JOB_SOURCES, ExtractionJob, build_jobs
from phdnet.paths import ProjectPaths


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


@pytest.fixture
def paths(tmp_path) -> ProjectPaths:
    base = ProjectPaths.from_env()
    return dataclasses.replace(
        base,
        project=tmp_path / "project",
        ffpp=tmp_path / "ffpp",
        celebdf=tmp_path / "celebdf",
        ffiw=tmp_path / "ffiw",
        processed=tmp_path / "processed",
    )


def test_registry_names():
    assert JOB_SOURCES.names() == ["celebdf", "dfd", "dfd_maskguided", "faceshifter", "ffiw10k", "ffpp"]


def test_ffpp_jobs_order_and_fields(paths):
    root = paths.ffpp
    for stem in ("001", "000"):
        touch(root / "original_sequences" / "youtube" / "c23" / "videos" / f"{stem}.mp4")
        touch(root / "manipulated_sequences" / "Deepfakes" / "c23" / "videos" / f"{stem}_{stem}.mp4")
    touch(root / "manipulated_sequences" / "NeuralTextures" / "c23" / "videos" / "000_001.mp4")
    mask = touch(root / "manipulated_sequences" / "Deepfakes" / "masks" / "videos" / "000_000.mp4")
    touch(root / "original_sequences" / "youtube" / "c23" / "videos" / "notes.txt")
    plan = build_jobs("ffpp", ExtractConfig(compressions=("c23",)), paths)
    got = [(j.label, j.manipulation, j.video_id) for j in plan.jobs]
    assert got == [
        (0, "youtube", "000"), (0, "youtube", "001"),
        (1, "Deepfakes", "000_000"), (1, "Deepfakes", "001_001"),
        (1, "NeuralTextures", "000_001"),
    ]
    first = plan.jobs[0]
    assert first == ExtractionJob(
        path=root / "original_sequences" / "youtube" / "c23" / "videos" / "000.mp4", label=0,
        manipulation="youtube", compression="c23", split=None, video_id="000",
        rel_dir="unsplit/c23/youtube/000", mask=None, selector="largest", mask_reducer="gray", extra_fields={},
    )
    assert plan.jobs[2].mask == mask and plan.jobs[3].mask is None
    assert plan.jobs[2].rel_dir == "unsplit/c23/Deepfakes/000_000"
    assert plan.extra_metadata["compressions"] == ["c23"]
    assert plan.extra_metadata["manipulations"] == ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def test_ffpp_missing_reals_is_an_error(paths):
    paths.ffpp.mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="youtube real videos"):
        build_jobs("ffpp", ExtractConfig(compressions=("c23",)), paths)


def test_missing_dataset_root_is_an_error(paths):
    with pytest.raises(FileNotFoundError, match="root not found"):
        build_jobs("ffpp", ExtractConfig(), paths)


def test_faceshifter_keeps_only_test_split(paths, monkeypatch):
    splits = FfppSplits({"train": {"000"}, "val": {"001"}, "test": {"002", "003"}}, "hash", "fake")
    monkeypatch.setattr(FfppSplits, "from_paths", classmethod(lambda cls, p: splits))
    videos = paths.ffpp / "manipulated_sequences" / "FaceShifter" / "c23" / "videos"
    for stem in ("000_001", "002_003", "003_002", "002_000"):
        touch(videos / f"{stem}.mp4")
    plan = build_jobs("faceshifter", ExtractConfig(compressions=("c23",)), paths)
    assert [j.video_id for j in plan.jobs] == ["002_003", "003_002"]
    job = plan.jobs[0]
    assert (job.label, job.manipulation, job.compression, job.split, job.rel_dir, job.mask) == (1, "FaceShifter", "c23", "test", "c23/002_003", None)


def test_faceshifter_without_test_matches_is_an_error(paths, monkeypatch):
    splits = FfppSplits({"train": {"000"}, "val": set(), "test": {"002"}}, "hash", "fake")
    monkeypatch.setattr(FfppSplits, "from_paths", classmethod(lambda cls, p: splits))
    touch(paths.ffpp / "manipulated_sequences" / "FaceShifter" / "c23" / "videos" / "000_000.mp4")
    with pytest.raises(FileNotFoundError, match="official FF"):
        build_jobs("faceshifter", ExtractConfig(compressions=("c23",)), paths)


def _dfd_tree(paths: ProjectPaths) -> Path:
    root = paths.ffpp
    for stem in ("a__x", "b__y"):
        touch(root / "original_sequences" / "actors" / "c23" / "videos" / f"{stem}.mp4")
    for stem in ("01_02__x__AAAA", "02_01__y__BBBB"):
        touch(root / "manipulated_sequences" / "DeepFakeDetection" / "c23" / "videos" / f"{stem}.mp4")
    return touch(root / "manipulated_sequences" / "DeepFakeDetection" / "masks" / "videos" / "02_01__y__BBBB.mp4")


def test_dfd_jobs(paths):
    mask = _dfd_tree(paths)
    plan = build_jobs("dfd", ExtractConfig(compressions=("c23",)), paths)
    assert [(j.label, j.manipulation, j.video_id) for j in plan.jobs] == [
        (0, "actors", "a__x"), (0, "actors", "b__y"),
        (1, "DeepFakeDetection", "01_02__x__AAAA"), (1, "DeepFakeDetection", "02_01__y__BBBB"),
    ]
    assert {j.selector for j in plan.jobs} == {"largest"}
    assert [j.mask for j in plan.jobs] == [None, None, None, mask]
    assert plan.jobs[0].rel_dir == "c23/actors/a__x" and plan.jobs[0].split == "test"
    assert plan.extra_metadata == {"compressions": ["c23"]}


def test_dfd_maskguided_jobs(paths):
    mask = _dfd_tree(paths)
    plan = build_jobs("dfd_maskguided", ExtractConfig(compressions=("c23",)), paths)
    assert [j.video_id for j in plan.jobs] == ["01_02__x__AAAA", "02_01__y__BBBB"]
    assert {j.selector for j in plan.jobs} == {"mask_overlap"} and plan.jobs[1].mask == mask
    assert plan.extra_metadata == {
        "compressions": ["c23"], "face_select": "mask_overlap", "min_mask_overlap": 0.05, "reals_from": "manifest_dfd_v3.json",
    }


def _celebdf_tree(paths: ProjectPaths, lines: str) -> None:
    root = paths.celebdf
    root.mkdir(parents=True)
    (root / "List_of_testing_videos.txt").write_text(lines, encoding="utf-8")
    for rel in ("Celeb-real/id0_0000.mp4", "Celeb-synthesis/id0_id1_0000.mp4", "YouTube-real/00001.mp4"):
        touch(root / rel)


# the official format: "<1 real | 0 fake> <path>"; a bare path is accepted too
CELEBDF_LINES = "1 Celeb-real/id0_0000.mp4\n\n0 Celeb-synthesis/id0_id1_0000.mp4\nYouTube-real\\00001.mp4\n1 Celeb-real/missing.mp4\n"


def test_celebdf_list(paths):
    _celebdf_tree(paths, CELEBDF_LINES)
    plan = build_jobs("celebdf", ExtractConfig(allow_missing_videos=True), paths)
    assert [(j.label, j.manipulation, j.video_id, j.rel_dir) for j in plan.jobs] == [
        (0, "Celeb-real", "id0_0000", "Celeb-real/id0_0000"),
        (1, "Celeb-synthesis", "id0_id1_0000", "Celeb-synthesis/id0_id1_0000"),
        (0, "YouTube-real", "00001", "YouTube-real/00001"),
    ]
    assert all(j.compression is None and j.split == "test" and j.extra_fields == {"official_518_test_list": True} for j in plan.jobs)
    assert plan.extra_metadata["official_518_test_list"] is True
    assert plan.extra_metadata["missing_videos"] == ["Celeb-real/missing.mp4"]


def test_celebdf_incomplete_is_an_error(paths):
    _celebdf_tree(paths, CELEBDF_LINES)
    with pytest.raises(FileNotFoundError, match="allow_missing_videos"):
        build_jobs("celebdf", ExtractConfig(), paths)


def test_celebdf_label_folder_mismatch(paths):
    _celebdf_tree(paths, "0 Celeb-real/id0_0000.mp4\n")
    with pytest.raises(ValueError, match="disagree"):
        build_jobs("celebdf", ExtractConfig(allow_missing_videos=True), paths)


def _ffiw_tree(paths: ProjectPaths) -> None:
    root = paths.ffiw
    touch(root / "source" / "val" / "val_00000000.mp4")
    for stem in ("val_00000000", "val_00000001"):
        touch(root / "target" / "val" / f"{stem}.mp4")
    touch(root / "target_mask" / "val" / "val_00000001_mask.mp4")


def test_ffiw10k_jobs(paths):
    _ffiw_tree(paths)
    plan = build_jobs("ffiw10k", ExtractConfig(), paths)
    assert [(j.label, j.manipulation, j.video_id, j.rel_dir) for j in plan.jobs] == [
        (0, "source", "val_00000000", "val/source/val_00000000"),
        (1, "target", "val_00000000", "val/target/val_00000000"),
        (1, "target", "val_00000001", "val/target/val_00000001"),
    ]
    assert {j.selector for j in plan.jobs} == {"all"} and all(j.multi_face for j in plan.jobs)
    assert [j.mask_reducer for j in plan.jobs] == ["gray", "max", "max"]
    assert plan.jobs[2].mask is not None and plan.jobs[1].mask is None
    assert plan.extra_metadata == {"val_split": "val", "multi_face": True, "max_faces": 8, "mask_reduce": "max"}


def test_config_overrides_replace_defaults(paths):
    _ffiw_tree(paths)
    config = ExtractConfig(selectors={"ffiw10k": "largest"}, mask_reducers={"ffiw10k": "gray"}, max_faces=3)
    plan = build_jobs("ffiw10k", config, paths)
    assert {j.selector for j in plan.jobs} == {"largest"} and not plan.jobs[0].multi_face
    assert {j.mask_reducer for j in plan.jobs} == {"gray"}
    assert plan.extra_metadata["multi_face"] is False and plan.extra_metadata["mask_reduce"] == "gray"


def test_unknown_names_are_errors(paths):
    _ffiw_tree(paths)
    with pytest.raises(KeyError, match="unknown datasets"):
        build_jobs("ffiw10k", ExtractConfig(selectors={"nope": "all"}), paths)
    with pytest.raises(KeyError, match="face selector"):
        build_jobs("ffiw10k", ExtractConfig(selectors={"ffiw10k": "nope"}), paths)
    with pytest.raises(KeyError, match="mask reducer"):
        build_jobs("ffiw10k", ExtractConfig(mask_reducers={"ffiw10k": "nope"}), paths)
    with pytest.raises(KeyError, match="job source"):
        build_jobs("nope", ExtractConfig(), paths)
