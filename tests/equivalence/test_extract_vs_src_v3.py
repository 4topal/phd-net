"""phdnet.extract vs src_v3.extractor_v3 on the real raw videos and the existing processed data.

1. Job lists: every builder returns the jobs of the matching ``_run_*`` function (same order/fields).
2. Detector parity: same frames, identical detections (RetinaFace, SCRFD, YuNet). Needs a GPU.
3. End to end: a few videos per dataset are extracted into a temp root and compared with
   ``data/processed_v3`` (manifest entries and every PNG byte for byte). Needs a GPU.

Intentional differences (see the report of the phase): ``ExtractionJob`` uses ``selector`` /
``mask_reducer`` names instead of the ``face_select`` / ``mask_reduce`` / ``multi_face`` keys;
new manifest metadata keys ``align_failures``, ``write_failures``, ``config_sha256``, ``phdnet``.
"""

from __future__ import annotations

import contextlib
import dataclasses
import importlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from phdnet.config.load import load_config
from phdnet.config.schema import validate_config
from phdnet.extract.config import ExtractConfig
from phdnet.extract.jobs import JOB_SOURCES, ExtractionJob, build_jobs
from phdnet.extract.run import process_jobs
from phdnet.extract.video import sample_video
from phdnet.paths import ProjectPaths

pytestmark = [pytest.mark.equivalence, pytest.mark.slow]

CONFIG_FILE = Path(__file__).resolve().parents[2] / "configs" / "extract" / "retinaface_32f.yaml"

# (dataset, [(manipulation, video_id), ...]) -- all c23 where there is a compression
E2E_SELECTION: dict[str, list[tuple[str, str]]] = {
    "ffpp": [("youtube", "000"), ("Deepfakes", "000_003")],
    "faceshifter": [("FaceShifter", "000_003"), ("FaceShifter", "003_000")],
    "dfd": [("actors", "01__exit_phone_room"), ("DeepFakeDetection", "02_01__meeting_serious__YVGY8LOK")],
    "dfd_maskguided": [("DeepFakeDetection", "02_01__meeting_serious__YVGY8LOK"), ("DeepFakeDetection", "02_06__secret_conversation__O9WOC1KJ")],
    "ffiw10k": [("source", "val_00000000"), ("target", "val_00000000")],
}


@pytest.fixture(scope="module")
def paths() -> ProjectPaths:
    return ProjectPaths.from_env()


@pytest.fixture(scope="module")
def legacy():
    return importlib.import_module("src_v3.extractor_v3")


@pytest.fixture(scope="module")
def config() -> ExtractConfig:
    return validate_config(ExtractConfig, load_config(CONFIG_FILE, ["compressions=[c23]"]))


def _has_videos(directory: Path) -> bool:
    return directory.is_dir() and any(directory.glob("*.mp4"))


def _dataset_available(name: str, paths: ProjectPaths) -> bool:
    ffpp = paths.ffpp
    return {
        "ffpp": _has_videos(ffpp / "original_sequences" / "youtube" / "c23" / "videos"),
        "faceshifter": _has_videos(ffpp / "manipulated_sequences" / "FaceShifter" / "c23" / "videos"),
        "dfd": _has_videos(ffpp / "manipulated_sequences" / "DeepFakeDetection" / "c23" / "videos"),
        "dfd_maskguided": _has_videos(ffpp / "manipulated_sequences" / "DeepFakeDetection" / "c23" / "videos"),
        "celebdf": _has_videos(paths.celebdf / "Celeb-real") or _has_videos(paths.celebdf / "Celeb-synthesis"),
        "ffiw10k": _has_videos(paths.ffiw / "target" / "val"),
    }[name]


def _require_gpu() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU: run with run.ps1 -Gpu (the processed data was produced on a GPU)")


def _legacy_ctx(legacy, output_dir: Path, config: ExtractConfig, **extra: Any) -> dict[str, Any]:
    ctx: dict[str, Any] = {
        "ffpp_root": None, "faceshifter_root": None, "celebdf_root": None, "ffiw_root": None,
        "compressions": tuple(config.compressions), "output_dir": output_dir, "max_faces": config.max_faces,
        "overwrite": False, "num_frames": config.frames_per_video, "out_size": (config.img_size, config.img_size),
        "crop_scale": config.crop_scale,
    }
    ctx.update(extra)
    return ctx


_LEGACY_RUNNERS = {
    "ffpp": "_run_ffpp", "faceshifter": "_run_faceshifter", "dfd": "_run_dfd", "celebdf": "_run_celebdf", "ffiw10k": "_run_ffiw",
}


@contextlib.contextmanager
def _listed_is_file():
    """Answer ``Path.is_file`` from one listing per folder while the reference builders run.

    src_v3 stats every video and mask, ~20k calls that take minutes on the container's Windows mount.
    The raw datasets are mounted read-only, so a listing gives the same answers.
    """
    listings: dict[str, frozenset[str]] = {}

    def is_file(self: Path) -> bool:
        folder = os.path.dirname(os.path.abspath(self))
        if folder not in listings:
            try:
                with os.scandir(folder) as entries:
                    listings[folder] = frozenset(e.name for e in entries if e.is_file())
            except (FileNotFoundError, NotADirectoryError):
                listings[folder] = frozenset()
        return self.name in listings[folder]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "is_file", is_file)
        yield


def _capture_legacy_jobs(legacy, name: str, ctx: dict[str, Any], monkeypatch) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    captured: dict[str, Any] = {}

    def fake_process(dataset_name, jobs, run_ctx, manifest_path, extra_metadata=None):
        captured.update(dataset=dataset_name, jobs=jobs, extra=extra_metadata or {})
        return {}

    monkeypatch.setattr(legacy, "_process_jobs", fake_process)
    with _listed_is_file():
        if name == "dfd_maskguided":
            legacy._run_dfd(ctx, mask_guided=True)
        else:
            getattr(legacy, _LEGACY_RUNNERS[name])(ctx)
    return captured["jobs"], captured["extra"]


def _as_job(job: dict[str, Any]) -> ExtractionJob:
    if job.get("face_select") == "mask":
        selector = "mask_overlap"
    elif job.get("multi_face"):
        selector = "all"
    else:
        selector = "largest"
    return ExtractionJob(
        path=job["path"], label=job["label"], manipulation=job["manipulation"], compression=job["compression"],
        split=job["split"], video_id=job["video_id"], rel_dir=job["rel_dir"], mask=job["mask"], selector=selector,
        mask_reducer=job.get("mask_reduce", "gray"), extra_fields=job["extra_fields"],
    )


def test_celebdf_list_fixed(paths, legacy, config, tmp_path, monkeypatch):
    """Intentional difference: src_v3 never strips the list label ("1 YouTube-real/00170.mp4"), so it
    resolves no video at all; the new builder resolves every listed video that is on disk."""
    list_file = paths.celebdf / "List_of_testing_videos.txt"
    if not list_file.is_file():
        pytest.skip(f"{list_file} not found")
    with pytest.raises(FileNotFoundError):
        _capture_legacy_jobs(legacy, "celebdf", _legacy_ctx(legacy, tmp_path, config), monkeypatch)
    listed = [line.split(" ", 1)[1].strip() for line in list_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    present = [rel for rel in listed if (paths.celebdf / rel).is_file()]
    assert len(listed) == 518 and present
    plan = build_jobs("celebdf", config.model_copy(update={"allow_missing_videos": True}), paths)
    assert [job.path.relative_to(paths.celebdf).as_posix() for job in plan.jobs] == present
    assert len(plan.extra_metadata["missing_videos"]) == len(listed) - len(present)
    if len(present) < len(listed):
        with pytest.raises(FileNotFoundError, match="allow_missing_videos"):
            build_jobs("celebdf", config, paths)


@pytest.mark.parametrize("name", sorted(set(JOB_SOURCES.names()) - {"celebdf"}))
def test_job_lists_equal_legacy(name, paths, legacy, config, tmp_path, monkeypatch):
    if not _dataset_available(name, paths):
        pytest.skip(f"raw videos for {name} not found")
    ctx = _legacy_ctx(legacy, tmp_path, config)
    old_jobs, old_extra = _capture_legacy_jobs(legacy, name, ctx, monkeypatch)
    plan = build_jobs(name, config, paths)
    assert len(plan.jobs) == len(old_jobs) > 0
    for new, old in zip(plan.jobs, old_jobs):
        assert new == _as_job(old)
    assert plan.extra_metadata == old_extra


def _select_jobs(jobs: list[ExtractionJob], wanted: list[tuple[str, str]]) -> list[ExtractionJob]:
    chosen = [job for job in jobs if (job.manipulation, job.video_id) in set(wanted) and job.compression in (None, "c23")]
    assert len(chosen) == len(wanted), f"selection {wanted} not found in the job list"
    return chosen


def _frames_of(paths: ProjectPaths, rel: str, count: int) -> list[np.ndarray]:
    path = {
        "ffpp": paths.ffpp / "original_sequences" / "youtube" / "c23" / "videos" / "000.mp4",
        "ffpp_fake": paths.ffpp / "manipulated_sequences" / "Deepfakes" / "c23" / "videos" / "000_003.mp4",
        "dfd": paths.ffpp / "manipulated_sequences" / "DeepFakeDetection" / "c23" / "videos" / "02_01__meeting_serious__YVGY8LOK.mp4",
        "dfd_actor": paths.ffpp / "original_sequences" / "actors" / "c23" / "videos" / "01__exit_phone_room.mp4",
        "ffiw": paths.ffiw / "target" / "val" / "val_00000000.mp4",
    }[rel]
    if not path.is_file():
        pytest.skip(f"{path} not found")
    sampled = sample_video(path, count).frames
    return [sampled[index] for index in sorted(sampled)]


def _same_detections(old, new) -> None:
    assert len(old) == len(new)
    for old_face, new_face in zip(old, new):
        assert tuple(old_face[0]) == tuple(new_face[0])
        assert old_face[1] == new_face[1]
        if old_face[2] is None:
            assert new_face[2] is None
        else:
            assert old_face[2].dtype == new_face[2].dtype and np.array_equal(old_face[2], new_face[2])


@pytest.fixture(scope="module")
def retinaface(paths, config):
    _require_gpu()
    from phdnet.extract.detect import build_detector

    return build_detector(config, paths)


def test_retinaface_detections_equal_legacy(retinaface, legacy, paths):
    old = legacy.RetinaFaceDetectorV3(score_threshold=0.5, backend="retinaface_pytorch")
    frames: list[np.ndarray] = []
    for key, count in (("ffpp", 4), ("ffpp_fake", 4), ("dfd_actor", 4), ("dfd", 4), ("ffiw", 4)):
        frames.extend(_frames_of(paths, key, count))
    assert len(frames) >= 20
    total = 0
    for frame in frames:
        old_dets, new_dets = old.detect(frame), retinaface.detect(frame)
        _same_detections(old_dets, new_dets)
        total += len(new_dets)
    assert total > 0


@pytest.mark.parametrize("name", ["scrfd", "yunet"])
def test_onnx_detectors_equal_legacy(name, paths, legacy, config):
    _require_gpu()
    from phdnet.extract.detect import build_detector

    new = build_detector(config.model_copy(update={"detector": name}), paths)
    old = legacy.create_detector(name, score_threshold=0.5)
    frames = _frames_of(paths, "ffpp_fake", 3) + _frames_of(paths, "dfd", 3)
    total = 0
    for frame in frames:
        old_dets, new_dets = old.detect(frame), new.detect(frame)
        _same_detections(old_dets, new_dets)
        total += len(new_dets)
    assert total > 0


def _read_entries(manifest: Path, wanted: set[tuple[str, str]], compression_ok=("c23", None)) -> list[dict[str, Any]]:
    data = json.loads(manifest.read_text(encoding="utf-8"))
    return [e for e in data["entries"] if (e["manipulation"], e["video_id"]) in wanted and e["compression"] in compression_ok]


def _compare_outputs(expected_root: Path, actual_root: Path, entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Byte comparison of every PNG the entries refer to, plus the set of files written."""
    report: dict[str, Any] = {"files": 0, "differing": [], "max_abs_pixel_diff": 0, "missing": []}
    import cv2

    for sub in ("faces", "masks"):
        expected_files = {p.relative_to(expected_root / sub).as_posix() for p in (expected_root / sub).rglob("*.png")} if (expected_root / sub).is_dir() else set()
        actual_files = {p.relative_to(actual_root / sub).as_posix() for p in (actual_root / sub).rglob("*.png")} if (actual_root / sub).is_dir() else set()
        report["missing"] += sorted(f"{sub}/{x}" for x in expected_files ^ actual_files)
        for rel in sorted(expected_files & actual_files):
            report["files"] += 1
            old_bytes = (expected_root / sub / rel).read_bytes()
            new_bytes = (actual_root / sub / rel).read_bytes()
            if old_bytes != new_bytes:
                old_img = cv2.imread(str(expected_root / sub / rel), cv2.IMREAD_UNCHANGED)
                new_img = cv2.imread(str(actual_root / sub / rel), cv2.IMREAD_UNCHANGED)
                diff = int(np.abs(old_img.astype(np.int16) - new_img.astype(np.int16)).max())
                report["differing"].append(f"{sub}/{rel}")
                report["max_abs_pixel_diff"] = max(report["max_abs_pixel_diff"], diff)
    return report


def _expected_subset(processed: Path, name: str, wanted: set[tuple[str, str]], tmp_path: Path) -> tuple[list[dict[str, Any]], Path]:
    """Entries of the existing manifest for the wanted videos and a mirror dir holding only their PNGs."""
    entries = _read_entries(processed / f"manifest_{name}_v3.json", wanted)
    assert entries, f"no existing entries for {sorted(wanted)} in manifest_{name}_v3.json"
    mirror = tmp_path / "expected" / name
    for entry in entries:
        for sub, key in (("faces", "frame_path"), ("masks", "mask_path")):
            rel = entry[key]
            if rel is None:
                continue
            target = mirror / sub / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((processed / name / sub / rel).read_bytes())
    return entries, mirror


@pytest.mark.parametrize("name", list(E2E_SELECTION))
def test_end_to_end_equals_processed_data(name, retinaface, paths, legacy, config, tmp_path):
    processed = paths.processed
    if not (processed / f"manifest_{name}_v3.json").is_file() or not _dataset_available(name, paths):
        pytest.skip(f"processed data or raw videos for {name} not found")
    wanted = E2E_SELECTION[name]
    expected_entries, expected_root = _expected_subset(processed, name, set(wanted), tmp_path)
    out_paths = dataclasses.replace(paths, processed=tmp_path / "new")
    plan = build_jobs(name, config, paths)
    jobs = _select_jobs(plan.jobs, wanted)
    result = process_jobs(name, jobs, config, out_paths, retinaface, plan.extra_metadata)
    new_entries = json.loads(result.manifest_path.read_text(encoding="utf-8"))["entries"]
    report = _compare_outputs(expected_root, out_paths.processed / name, new_entries)
    entries_equal = new_entries == expected_entries
    if entries_equal and not report["differing"] and not report["missing"]:
        assert report["files"] > 0
        masks = sum(1 for e in new_entries if e["has_mask"])
        print(f"[e2e] {name}: {len(wanted)} videos, {len(new_entries)} entries identical, {report['files']} PNGs byte-identical ({masks} masks)")
        return
    # Cross-process difference: show the legacy extractor in THIS process is identical to the new
    # code (so the code is equivalent), then fail loudly with the precise numbers.
    _assert_legacy_in_process_identical(legacy, name, wanted, retinaface, config, plan, tmp_path, new_entries, out_paths.processed / name)
    detail = {
        "entries_equal": entries_equal, "n_expected": len(expected_entries), "n_new": len(new_entries),
        "png_files_compared": report["files"], "png_differing": len(report["differing"]),
        "max_abs_pixel_diff": report["max_abs_pixel_diff"], "file_set_mismatch": report["missing"][:5],
        "first_differing": report["differing"][:3],
    }
    pytest.fail(f"{name}: new code == legacy code in-process, but differs from the stored data: {detail}")


def _assert_legacy_in_process_identical(legacy, name, wanted, detector, config, plan, tmp_path, new_entries, new_root):
    ctx = _legacy_ctx(legacy, tmp_path / "legacy", config)
    old_jobs: list[dict[str, Any]] = []
    captured: dict[str, Any] = {}
    original = legacy._process_jobs

    def capture(dataset_name, jobs, run_ctx, manifest_path, extra_metadata=None):
        captured["jobs"] = jobs
        return {}

    legacy._process_jobs = capture
    try:
        if name == "dfd_maskguided":
            legacy._run_dfd(ctx, mask_guided=True)
        else:
            getattr(legacy, _LEGACY_RUNNERS[name])(ctx)
    finally:
        legacy._process_jobs = original
    old_jobs = [j for j in captured["jobs"] if (j["manipulation"], j["video_id"]) in set(wanted) and j["compression"] in (None, "c23")]
    run_ctx = _legacy_ctx(
        legacy, tmp_path / "legacy", config, detector=detector, detector_name=detector.name,
        detector_backend=detector.backend, detector_requested="retinaface",
    )
    summary = original(name, old_jobs, run_ctx, tmp_path / "legacy" / f"manifest_{name}_v3.json")
    legacy_entries = json.loads(Path(summary["manifest_path"]).read_text(encoding="utf-8"))["entries"]
    assert new_entries == legacy_entries
    report = _compare_outputs(tmp_path / "legacy" / name, new_root, legacy_entries)
    assert not report["differing"] and not report["missing"], report


logging.getLogger("phdnet.extract").setLevel(logging.WARNING)
