"""Extraction orchestrator: job list -> aligned crops, masks and the extractor manifest.

Output layout and manifest format are those of the reference extractor (the converters in
``phdnet.data.sources`` read them unchanged): faces and masks under
``<processed>/<dataset>/faces|masks/<rel_dir>/frame_<idx>_face<k>.png`` and the manifest at
``<processed>/manifest_<dataset>_v3.json``.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from tqdm import tqdm

from phdnet.config.save import save_resolved
from phdnet.extract.align import MASK_REDUCERS, align_crop
from phdnet.extract.config import ExtractConfig
from phdnet.extract.detect import Detector
from phdnet.extract.jobs import ExtractionJob, build_jobs
from phdnet.extract.select import SELECTORS
from phdnet.extract.video import read_mask_frames, sample_video
from phdnet.paths import ProjectPaths
from phdnet.utils.gitinfo import git_info
from phdnet.utils.hashing import sha256_file

logger = logging.getLogger("phdnet.extract.run")

ResumeKey = tuple[str, str, str, str]


@dataclass
class VideoOutcome:
    status: str  # ok | no_face | unreadable | empty
    entries: list[dict[str, Any]]
    frames: int = 0
    faces: int = 0
    masks: int = 0
    skipped_no_mask: int = 0
    skipped_low_overlap: int = 0
    align_failures: int = 0
    write_failures: int = 0


@dataclass(frozen=True)
class ExtractionResult:
    manifest_path: Path
    metadata: dict[str, Any]
    entry_count: int


def entry_key(entry: dict[str, Any]) -> ResumeKey:
    return (
        str(entry.get("dataset", "")),
        str(entry.get("manipulation") or ""),
        str(entry.get("compression") or ""),
        str(entry.get("video_id", "")),
    )


def job_key(dataset: str, job: ExtractionJob) -> ResumeKey:
    return (dataset, str(job.manipulation or ""), str(job.compression or ""), str(job.video_id))


def load_manifest_entries(manifest_path: Path, overwrite: bool) -> tuple[list[dict[str, Any]], set[ResumeKey]]:
    """Entries of an earlier run (empty with ``overwrite`` or when there is none). A manifest that
    exists but cannot be parsed is an error, never silently restarted."""
    if overwrite or not manifest_path.is_file():
        return [], set()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise ValueError(f"{manifest_path}: no 'entries' list; pass overwrite=true to start again")
    return entries, {entry_key(entry) for entry in entries}


def write_manifest(manifest_path: Path, metadata: dict[str, Any], entries: list[dict[str, Any]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_name(manifest_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump({"metadata": metadata, "entries": entries}, handle, ensure_ascii=False)
    tmp_path.replace(manifest_path)


def _round_box(bbox: tuple[float, float, float, float]) -> list[float]:
    return [round(float(v), 2) for v in bbox[:4]]


def extract_video(
    job: ExtractionJob,
    dataset: str,
    detector: Detector,
    config: ExtractConfig,
    faces_root: Path,
    masks_root: Path,
) -> VideoOutcome:
    sampled = sample_video(job.path, config.frames_per_video)
    if not sampled.readable:
        logger.warning("cannot open video: %s", job.path)
        return VideoOutcome("unreadable", [])
    frames = sampled.frames
    if not frames:
        logger.warning("no frames decoded from %s", job.path)
        return VideoOutcome("empty", [])
    mask_frames: dict[int, np.ndarray] = {}
    if job.mask is not None:
        loaded = read_mask_frames(job.mask, frames.keys())
        if loaded is None:
            logger.warning("cannot open mask video: %s", job.mask)
        else:
            mask_frames = loaded
    selector = SELECTORS.get(job.selector).from_config(config)
    reducer = MASK_REDUCERS.get(job.mask_reducer)
    out_size = (config.img_size, config.img_size)
    outcome = VideoOutcome("no_face", [], frames=len(frames))
    for frame_index in sorted(frames):
        frame = frames[frame_index]
        raw_mask = mask_frames.get(frame_index)
        mask = reducer.reduce(raw_mask) if raw_mask is not None else None
        if selector.requires_mask and mask is None:
            # a mask-guided frame without a mask is dropped, never guessed
            outcome.skipped_no_mask += 1
            continue
        selected = selector.select(detector.detect(frame), mask)
        if selected is None:
            outcome.skipped_low_overlap += 1
            continue
        for face_idx, chosen in enumerate(selected):
            bbox, score, kps = chosen.detection
            if kps is None:
                continue
            try:
                src_points = np.asarray(kps, dtype=np.float64).reshape(5, 2)
            except (TypeError, ValueError):
                continue
            if not np.all(np.isfinite(src_points)):
                continue
            try:
                aligned_face, aligned_mask, _affine = align_crop(frame, src_points, out_size=out_size, scale=config.crop_scale, mask=mask)
            except (ValueError, cv2.error) as exc:
                logger.warning("alignment failed for %s frame %d (%s)", job.path, frame_index, exc)
                outcome.align_failures += 1
                continue
            file_name = "frame_%05d_face%02d.png" % (frame_index, face_idx)
            rel_path = (Path(job.rel_dir) / file_name).as_posix()
            face_png = faces_root / job.rel_dir / file_name
            face_png.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(face_png), aligned_face):
                logger.warning("failed to write %s", face_png)
                outcome.write_failures += 1
                continue
            outcome.faces += 1
            mask_rel_path = None
            if aligned_mask is not None:
                mask_png = masks_root / job.rel_dir / file_name
                mask_png.parent.mkdir(parents=True, exist_ok=True)
                if cv2.imwrite(str(mask_png), aligned_mask):
                    outcome.masks += 1
                    mask_rel_path = rel_path
                else:
                    logger.warning("failed to write %s", mask_png)
                    outcome.write_failures += 1
            entry: dict[str, Any] = {
                "frame_path": rel_path,
                "mask_path": mask_rel_path,
                "has_mask": mask_rel_path is not None,
                "label": int(job.label),
                "dataset": dataset,
                "manipulation": job.manipulation,
                "compression": job.compression,
                "split": job.split,
                "video_id": job.video_id,
                "frame_index": int(frame_index),
                "face_idx": int(face_idx),
                "bbox_xywh": _round_box(bbox),
                "landmarks_5pt": [[round(float(px), 2), round(float(py), 2)] for px, py in src_points.tolist()],
                "det_score": round(float(score), 4),
                "detector": detector.name,
                "crop_scale": float(config.crop_scale),
                "aligned": True,
            }
            if chosen.mask_overlap is not None:
                entry["face_select"] = "mask"
                entry["mask_overlap"] = round(float(chosen.mask_overlap), 4)
            entry.update(job.extra_fields)
            outcome.entries.append(entry)
    outcome.status = "ok" if outcome.faces > 0 else "no_face"
    return outcome


def _dumped_config(name: str, config: ExtractConfig) -> dict[str, Any]:
    return {**config.model_dump(mode="json"), "dataset": name}


def process_jobs(
    name: str,
    jobs: list[ExtractionJob],
    config: ExtractConfig,
    paths: ProjectPaths,
    detector: Detector,
    extra_metadata: dict[str, Any] | None = None,
) -> ExtractionResult:
    """Extract ``jobs`` (skipping the ones already in the manifest unless ``overwrite``) and write the manifest."""
    out_root = paths.processed
    manifest_path = out_root / f"manifest_{name}_v3.json"
    run_dir = out_root / name
    save_resolved(_dumped_config(name, config), run_dir)
    config_sha = sha256_file(run_dir / "config.resolved.yaml")
    entries, done_keys = load_manifest_entries(manifest_path, config.overwrite)
    faces_root = run_dir / "faces"
    masks_root = run_dir / "masks"
    stats: dict[str, Any] = {
        "videos_total": len(jobs),
        "videos_processed": 0,
        "videos_skipped_existing": 0,
        "videos_failed": 0,
        "videos_no_face": 0,
        "frames_sampled": 0,
        "faces_saved": 0,
        "masks_saved": 0,
        "frames_skipped_no_mask": 0,
        "frames_skipped_low_overlap": 0,
        "align_failures": 0,
        "write_failures": 0,
    }
    if entries:
        logger.info("%s: resuming with %d entries already in %s", name, len(entries), manifest_path)
    for job in tqdm(jobs, desc=name, unit="video"):
        if job_key(name, job) in done_keys and not config.overwrite:
            stats["videos_skipped_existing"] += 1
            continue
        if not job.path.is_file():
            logger.warning("%s: video not found: %s", name, job.path)
            stats["videos_failed"] += 1
            continue
        outcome = extract_video(job, name, detector, config, faces_root, masks_root)
        entries.extend(outcome.entries)
        stats["videos_processed"] += 1
        stats["frames_sampled"] += outcome.frames
        stats["faces_saved"] += outcome.faces
        stats["masks_saved"] += outcome.masks
        stats["frames_skipped_no_mask"] += outcome.skipped_no_mask
        stats["frames_skipped_low_overlap"] += outcome.skipped_low_overlap
        stats["align_failures"] += outcome.align_failures
        stats["write_failures"] += outcome.write_failures
        if outcome.status in ("unreadable", "empty"):
            stats["videos_failed"] += 1
        elif outcome.faces == 0:
            stats["videos_no_face"] += 1
            logger.warning("%s: no faces extracted from %s", name, job.path)
    metadata: dict[str, Any] = {
        "dataset": name,
        "detector": detector.name,
        "detector_backend": detector.backend,
        "detector_requested": config.detector,
        "score_threshold": float(getattr(detector, "score_threshold", math.nan)),
        "frames_per_video": config.frames_per_video,
        "img_save_size": [config.img_size, config.img_size],
        "crop_scale": float(config.crop_scale),
        "output_root": str(out_root),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    metadata.update(stats)
    metadata.update(extra_metadata or {})
    metadata["config_sha256"] = config_sha
    metadata["phdnet"] = git_info(paths.project)
    write_manifest(manifest_path, metadata, entries)
    logger.info("%s: %d total entries, %d faces saved, %d masks saved, manifest at %s", name, len(entries), stats["faces_saved"], stats["masks_saved"], manifest_path)
    return ExtractionResult(manifest_path, metadata, len(entries))


def extract_dataset(name: str, config: ExtractConfig, paths: ProjectPaths, detector: Detector) -> ExtractionResult:
    """Extract the whole dataset ``name`` under ``paths.processed``."""
    plan = build_jobs(name, config, paths)
    return process_jobs(name, plan.jobs, config, paths, detector, plan.extra_metadata)
