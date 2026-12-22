from __future__ import annotations

import dataclasses
import json

import cv2
import numpy as np
import pytest
import yaml

from phdnet.extract.align import ARCFACE_DST_112
from phdnet.extract.config import ExtractConfig
from phdnet.extract.detect import FaceDetection
from phdnet.extract.jobs import ExtractionJob
from phdnet.extract.run import extract_video, process_jobs
from phdnet.paths import ProjectPaths

SIZE = 64


def write_avi(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (SIZE, SIZE))
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()


def landmarks(shift: float = 0.0) -> np.ndarray:
    return (ARCFACE_DST_112 * (SIZE / 112.0) + shift).astype(np.float32)


class FakeDetector:
    name = "fake"
    backend = "synthetic"
    score_threshold = 0.5

    def __init__(self, faces: list[FaceDetection]) -> None:
        self.faces = faces
        self.calls = 0

    def detect(self, frame_bgr):
        self.calls += 1
        return list(self.faces)


def face(x=8.0, y=8.0, w=40.0, h=40.0, score=0.9, kps="default") -> FaceDetection:
    return FaceDetection((x, y, w, h), score, landmarks() if kps == "default" else kps)


@pytest.fixture
def paths(tmp_path) -> ProjectPaths:
    return dataclasses.replace(ProjectPaths.from_env(), processed=tmp_path / "out")


@pytest.fixture
def config() -> ExtractConfig:
    return ExtractConfig(frames_per_video=3, img_size=32)


def make_job(tmp_path, name="clip", mask=None, selector="largest", reducer="gray", extra=None, nframes=6) -> ExtractionJob:
    video = tmp_path / f"{name}.avi"
    write_avi(video, [np.full((SIZE, SIZE, 3), 40 + 20 * i, dtype=np.uint8) for i in range(nframes)])
    return ExtractionJob(
        path=video, label=1, manipulation="Deepfakes", compression="c23", split="test", video_id=name,
        rel_dir=f"c23/Deepfakes/{name}", mask=mask, selector=selector, mask_reducer=reducer, extra_fields=extra or {},
    )


def load(paths, name):
    return json.loads((paths.processed / f"manifest_{name}_v3.json").read_text(encoding="utf-8"))


def test_manifest_entries_files_and_metadata(tmp_path, paths, config):
    job = make_job(tmp_path, extra={"flag": True})
    detector = FakeDetector([face(score=0.8), face(x=1.0, w=10.0, h=10.0, score=0.99)])
    result = process_jobs("toy", [job], config, paths, detector, {"compressions": ["c23"]})
    manifest = load(paths, "toy")
    assert result.manifest_path == paths.processed / "manifest_toy_v3.json" and result.entry_count == 3
    entries = manifest["entries"]
    assert [e["frame_index"] for e in entries] == [0, 2, 5]
    first = entries[0]
    assert list(first) == [
        "frame_path", "mask_path", "has_mask", "label", "dataset", "manipulation", "compression", "split", "video_id",
        "frame_index", "face_idx", "bbox_xywh", "landmarks_5pt", "det_score", "detector", "crop_scale", "aligned", "flag",
    ]
    assert first["frame_path"] == "c23/Deepfakes/clip/frame_00000_face00.png"
    assert first["mask_path"] is None and first["has_mask"] is False and first["detector"] == "fake"
    assert first["bbox_xywh"] == [8.0, 8.0, 40.0, 40.0] and first["det_score"] == 0.8 and first["crop_scale"] == 1.3
    png = paths.processed / "toy" / "faces" / first["frame_path"]
    assert cv2.imread(str(png)).shape == (32, 32, 3)
    metadata = manifest["metadata"]
    expected = {
        "dataset", "detector", "detector_backend", "detector_requested", "score_threshold", "frames_per_video",
        "img_save_size", "crop_scale", "output_root", "generated_at", "videos_total", "videos_processed",
        "videos_skipped_existing", "videos_failed", "videos_no_face", "frames_sampled", "faces_saved", "masks_saved",
        "frames_skipped_no_mask", "frames_skipped_low_overlap", "align_failures", "write_failures", "compressions",
        "config_sha256", "phdnet",
    }
    assert set(metadata) == expected
    assert metadata["faces_saved"] == 3 and metadata["frames_sampled"] == 3 and metadata["img_save_size"] == [32, 32]
    assert metadata["detector_requested"] == "retinaface" and metadata["detector_backend"] == "synthetic"
    assert "git_commit" in metadata["phdnet"]
    resolved = paths.processed / "toy" / "config.resolved.yaml"
    assert yaml.safe_load(resolved.read_text(encoding="utf-8"))["dataset"] == "toy"
    assert len(metadata["config_sha256"]) == 64
    assert not list(paths.processed.glob("*.tmp"))


def test_resume_skips_done_videos_and_overwrite_redoes_them(tmp_path, paths, config):
    job_a, job_b = make_job(tmp_path, "a"), make_job(tmp_path, "b")
    detector = FakeDetector([face()])
    process_jobs("toy", [job_a], config, paths, detector)
    calls_after_first = detector.calls
    result = process_jobs("toy", [job_a, job_b], config, paths, detector)
    assert detector.calls == calls_after_first + 3
    assert result.entry_count == 6
    assert result.metadata["videos_skipped_existing"] == 1 and result.metadata["videos_processed"] == 1
    again = process_jobs("toy", [job_a, job_b], config.model_copy(update={"overwrite": True}), paths, detector)
    assert again.metadata["videos_skipped_existing"] == 0 and again.entry_count == 6
    assert detector.calls == calls_after_first + 3 + 6


def test_unparseable_manifest_is_an_error(tmp_path, paths, config):
    paths.processed.mkdir(parents=True)
    (paths.processed / "manifest_toy_v3.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError):
        process_jobs("toy", [make_job(tmp_path)], config, paths, FakeDetector([face()]))


def test_missing_and_unreadable_videos_are_counted(tmp_path, paths, config):
    bad = tmp_path / "bad.avi"
    bad.write_bytes(b"junk")
    broken = dataclasses.replace(make_job(tmp_path), path=bad, video_id="bad")
    gone = dataclasses.replace(make_job(tmp_path), path=tmp_path / "gone.avi", video_id="gone")
    result = process_jobs("toy", [broken, gone], config, paths, FakeDetector([face()]))
    assert result.metadata["videos_failed"] == 2 and result.entry_count == 0


def test_no_face_video_is_counted(tmp_path, paths, config):
    result = process_jobs("toy", [make_job(tmp_path)], config, paths, FakeDetector([]))
    assert result.metadata["videos_no_face"] == 1 and result.metadata["videos_failed"] == 0


def test_faces_without_landmarks_are_skipped(tmp_path, paths, config):
    result = process_jobs("toy", [make_job(tmp_path)], config, paths, FakeDetector([face(kps=None)]))
    assert result.entry_count == 0 and result.metadata["videos_no_face"] == 1


def test_align_failures_are_counted(tmp_path, paths, config):
    bad_scale = config.model_copy(update={"crop_scale": -1.0})
    result = process_jobs("toy", [make_job(tmp_path)], bad_scale, paths, FakeDetector([face()]))
    assert result.metadata["align_failures"] == 3 and result.entry_count == 0


def test_multi_face_selector_and_face_indices(tmp_path, paths, config):
    job = make_job(tmp_path, selector="all")
    detector = FakeDetector([face(score=0.6), face(score=0.9, x=2.0)])
    result = process_jobs("toy", [job], config, paths, detector)
    entries = load(paths, "toy")["entries"]
    assert result.entry_count == 6
    assert [(e["face_idx"], e["det_score"]) for e in entries[:2]] == [(0, 0.9), (1, 0.6)]
    assert (paths.processed / "toy" / "faces" / "c23/Deepfakes/clip/frame_00000_face01.png").is_file()


def _mask_video(tmp_path, value=(255, 255, 255), x0=32):
    frames = []
    for _ in range(6):
        frame = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
        frame[:, x0:] = value
        frames.append(frame)
    path = tmp_path / "mask.avi"
    write_avi(path, frames)
    return path


def test_masks_are_written_and_reduced(tmp_path, paths, config):
    job = make_job(tmp_path, mask=_mask_video(tmp_path, value=(255, 0, 255)), reducer="max")
    result = process_jobs("toy", [job], config, paths, FakeDetector([face()]))
    entry = load(paths, "toy")["entries"][0]
    assert entry["has_mask"] and entry["mask_path"] == entry["frame_path"] and result.metadata["masks_saved"] == 3
    mask = cv2.imread(str(paths.processed / "toy" / "masks" / entry["mask_path"]), cv2.IMREAD_GRAYSCALE)
    assert set(np.unique(mask)) <= {0, 255} and mask.any()
    gray_job = dataclasses.replace(job, mask_reducer="gray", video_id="clip_gray", rel_dir="c23/Deepfakes/clip_gray")
    process_jobs("toy2", [gray_job], config, paths, FakeDetector([face()]))
    gray_mask = cv2.imread(str(paths.processed / "toy2" / "masks" / "c23/Deepfakes/clip_gray/frame_00000_face00.png"), cv2.IMREAD_GRAYSCALE)
    assert not gray_mask.any()  # grey conversion empties a magenta mask


def test_mask_guided_selection_and_drops(tmp_path, paths, config):
    left, right = face(x=2.0, w=20.0, h=20.0, score=0.99), face(x=36.0, w=20.0, h=20.0, score=0.6)
    job = make_job(tmp_path, mask=_mask_video(tmp_path), selector="mask_overlap")
    result = process_jobs("toy", [job], config, paths, FakeDetector([left, right]))
    entries = load(paths, "toy")["entries"]
    assert [e["bbox_xywh"][0] for e in entries] == [36.0] * 3
    assert all(e["face_select"] == "mask" and e["mask_overlap"] == 1.0 for e in entries)
    assert result.metadata["frames_skipped_low_overlap"] == 0
    only_left = process_jobs("toy_l", [dataclasses.replace(job, video_id="l", rel_dir="l")], config, paths, FakeDetector([left]))
    assert only_left.entry_count == 0 and only_left.metadata["frames_skipped_low_overlap"] == 3
    no_mask = process_jobs("toy_n", [dataclasses.replace(make_job(tmp_path, "n"), selector="mask_overlap")], config, paths, FakeDetector([left]))
    assert no_mask.metadata["frames_skipped_no_mask"] == 3 and no_mask.metadata["videos_no_face"] == 1


def test_extract_video_status(tmp_path, paths, config):
    outcome = extract_video(make_job(tmp_path), "toy", FakeDetector([face()]), config, tmp_path / "f", tmp_path / "m")
    assert outcome.status == "ok" and outcome.faces == 3 and outcome.frames == 3
