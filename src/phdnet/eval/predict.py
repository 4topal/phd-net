"""The predict step: score catalog selections once and write prediction files.

A run is (catalog entry + filters, perturbation). Several runs share one loaded scorer through
``runs``; each run then goes to ``<output>/<name>``, a config without ``runs`` writes to ``<output>``.
Finished folders are reused when nothing that determines their content changed.
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
from pydantic import Field
from torch.utils.data import DataLoader, Dataset

from phdnet.config import ConfigError, StrictModel
from phdnet.data.catalog import Catalog
from phdnet.data.dataset import DatasetConfig, FrameDataset, RealOnRealDataset
from phdnet.data.schema import FrameRecord
from phdnet.eval.perturb import NoPerturbation, Perturbation, parse_perturbation
from phdnet.eval.pixel_stats import compute_pixel_stats
from phdnet.eval.predictions import META_FILE, PixelStats, Predictions, save_predictions
from phdnet.eval.scorer import Scorer, ScorerConfig, parse_scorer, resolve_device, resolve_path
from phdnet.paths import ProjectPaths
from phdnet.utils.gitinfo import git_info
from phdnet.utils.hashing import sha256_file

LOG = logging.getLogger(__name__)

REAL_ON_REAL = "real_on_real"
_PIXEL_BACKLOG = 4  # batches of masks kept in memory while their statistics are computed

Masks = Literal["none", "summary"]


class PredictError(ValueError):
    """The requested predictions cannot be produced or would silently replace other ones."""


class RealOnRealConfig(StrictModel):
    """Control set: the reals of the selection, each blended with an identical copy of itself."""

    seed: int = 0


class RunConfig(StrictModel):
    """One run of a multi-run config; unset fields come from the top level."""

    name: str | None = None
    catalog: str | None = None
    filters: dict[str, Any] | None = None
    perturbation: dict[str, Any] | None = None
    max_frames: int | None = Field(None, gt=0)
    masks: Masks | None = None
    max_embeddings: int | None = Field(None, ge=0)
    real_on_real: RealOnRealConfig | None = None


class PredictConfig(StrictModel):
    catalog: str | None = None
    catalog_file: str = "configs/data/catalog.yaml"
    filters: dict[str, Any] = {}
    scorer: dict[str, Any]
    perturbation: dict[str, Any] = {"kind": "none"}
    max_frames: int | None = Field(None, gt=0)  # evenly spaced over the selection; null = all
    # The quaternion phase map holds 3x4x6 complex 224x224 responses per image (~0.1 GB of GPU memory each).
    batch_size: int = Field(32, gt=0)
    num_workers: int = Field(2, ge=0)
    device: str = "cuda"
    input_size: int = Field(224, gt=0)
    masks: Masks = "summary"
    max_embeddings: int = Field(4000, ge=0)  # 0 = none
    real_on_real: RealOnRealConfig | None = None
    output: str
    overwrite: bool = False
    runs: tuple[RunConfig, ...] | None = None


@dataclass(frozen=True)
class _Run:
    """A run with everything decided: what to compute, where, and the fingerprint stored with it."""

    catalog: str
    filters: dict[str, Any]
    perturbation: Perturbation
    max_frames: int | None
    masks: Masks
    max_embeddings: int
    real_on_real: RealOnRealConfig | None
    folder: Path
    fingerprint: dict[str, Any]


def evenly_spaced_indices(n: int, max_n: int | None) -> np.ndarray:
    """``_cap_indices`` of the reference code: at most ``max_n`` evenly spaced indices of ``range(n)``."""
    if n <= 0:
        return np.empty((0,), dtype=np.int64)
    if max_n is None or max_n <= 0 or n <= max_n:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, int(max_n)).round().astype(np.int64))


class ScoringDataset(Dataset):
    """A FrameDataset sample with the perturbation applied to its 224 px uint8 image."""

    def __init__(self, base: FrameDataset, perturbation: Perturbation, seed: int | None = None) -> None:
        self.base = base
        self.perturbation = perturbation
        self.seed = seed  # set for datasets that draw from the global `random` module

    def __len__(self) -> int:
        return len(self.base)

    def _sample(self, index: int) -> dict[str, Any]:
        if self.seed is None:
            return self.base[index]
        # Seeded by frame, so the sample does not depend on worker count, order or max_frames.
        record = self.base.records[index]
        state = random.getstate()
        random.seed(f"{self.seed}:{record.face_root}:{record.face_path}")
        try:
            return self.base[index]
        finally:
            random.setstate(state)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self._sample(index)
        rgb = item["rgb"]
        if not isinstance(self.perturbation, NoPerturbation):
            # The tensor is uint8 / 255, so rounding recovers the image exactly.
            u8 = (rgb.numpy() * 255.0).round().astype(np.uint8).transpose(1, 2, 0)
            out = self.perturbation(np.ascontiguousarray(u8)).astype(np.float32) / 255.0
            rgb = torch.from_numpy(np.ascontiguousarray(out.transpose(2, 0, 1)))
        return {"rgb": rgb, "target": item["mask"][0] > 0.5, "has_mask": item["has_mask"]}


def _worker_init(_: int) -> None:
    cv2.setNumThreads(0)  # one OpenCV pool per worker oversubscribes the CPU


def _default_name(catalog: str, perturbation: Perturbation) -> str:
    if isinstance(perturbation, NoPerturbation):
        return catalog
    params = perturbation.model_dump(exclude={"kind", "seed_tag"})
    return "__".join([catalog, "_".join([perturbation.kind, *(f"{k}{v}" for k, v in params.items())])])


def run_name(entry: dict[str, Any], merged: dict[str, Any]) -> str:
    """Folder name of one ``runs`` entry; ``merged`` is the entry over the top-level settings."""
    return entry.get("name") or _default_name(merged["catalog"], parse_perturbation(merged.get("perturbation") or {"kind": "none"}))


def _plan(
    config: PredictConfig, catalog: Catalog, scorer: ScorerConfig, paths: ProjectPaths, file_hashes: dict[str, str]
) -> list[_Run]:
    """Resolve and validate every run before anything is computed."""
    output = resolve_path(config.output, paths)
    manifest_hashes: dict[str, str] = {}
    runs: list[_Run] = []
    for entry in config.runs if config.runs is not None else (RunConfig(),):
        def pick(name: str) -> Any:
            return getattr(entry if name in entry.model_fields_set else config, name)

        name_of_catalog = pick("catalog")
        if name_of_catalog is None:
            raise ConfigError("every run needs a 'catalog' entry")
        real_on_real = pick("real_on_real")
        if name_of_catalog == REAL_ON_REAL and real_on_real is None:
            raise ConfigError("catalog 'real_on_real' holds plain FF++ frames; set real_on_real: {seed: ...} for the control")
        perturbation = parse_perturbation(pick("perturbation"))
        perturbation.check_available()
        catalog_entry = catalog.entry(name_of_catalog)
        for part in catalog_entry.parts:
            if part.manifest not in manifest_hashes:
                manifest_hashes[part.manifest] = sha256_file(paths.manifests / f"{part.manifest}.json")
        resolved = {
            "catalog": name_of_catalog,
            "catalog_entry": catalog_entry.model_dump(mode="json", exclude={"description"}),
            "filters": pick("filters") or {},
            "scorer": scorer.model_dump(mode="json"),
            "perturbation": perturbation.model_dump(mode="json"),
            "max_frames": pick("max_frames"),
            "masks": pick("masks"),
            "max_embeddings": pick("max_embeddings"),
            "real_on_real": None if real_on_real is None else real_on_real.model_dump(mode="json"),
            "batch_size": config.batch_size,
            "device": config.device,
            "input_size": config.input_size,
        }
        fingerprint = {
            "config": resolved,
            "files_sha256": file_hashes,
            "manifests": {part.manifest: manifest_hashes[part.manifest] for part in catalog_entry.parts},
        }
        folder = output
        if config.runs is not None:
            folder = output / (entry.name or _default_name(name_of_catalog, perturbation))
        runs.append(
            _Run(
                catalog=name_of_catalog,
                filters=resolved["filters"],
                perturbation=perturbation,
                max_frames=resolved["max_frames"],
                masks=resolved["masks"],
                max_embeddings=resolved["max_embeddings"],
                real_on_real=real_on_real,
                folder=folder,
                fingerprint=json.loads(json.dumps(fingerprint)),  # as it reads back from the meta file
            )
        )
    folders = [run.folder for run in runs]
    repeated = sorted({str(f) for f in folders if folders.count(f) > 1})
    if repeated:
        raise ConfigError(f"runs would write to the same folder (give them distinct 'name's): {repeated}")
    return runs


def _is_finished(run: _Run, overwrite: bool) -> bool:
    meta_file = run.folder / META_FILE
    if overwrite or not meta_file.is_file():
        return False
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    changed = [key for key, value in run.fingerprint.items() if meta.get(key) != value]
    if changed:
        stored = meta.get("config") or {}
        keys = sorted(k for k, v in run.fingerprint["config"].items() if stored.get(k) != v)
        raise PredictError(
            f"{run.folder} holds predictions made differently (changed: {', '.join(changed)}"
            f"{'; config keys: ' + ', '.join(keys) if keys else ''}); use another output or overwrite=true"
        )
    return True


def _records(run: _Run, catalog: Catalog) -> list[FrameRecord]:
    records = catalog.records(run.catalog, **run.filters)
    if run.real_on_real is not None:
        records = [replace(r, manipulation=REAL_ON_REAL) for r in records if r.label == 0]
        if not records:
            raise PredictError(f"no real frames in {run.catalog!r} for the real-on-real control")
    if run.masks == "summary" and any(r.label == 1 for r in records) and not any(r.has_mask for r in records):
        raise PredictError(f"no fake of {run.catalog!r} has a mask, so its pixel metrics would be empty; set masks: none")
    return [records[i] for i in evenly_spaced_indices(len(records), run.max_frames)]


def _dataset(run: _Run, records: list[FrameRecord], paths: ProjectPaths, input_size: int) -> ScoringDataset:
    if run.real_on_real is None:
        base = FrameDataset(records, paths, DatasetConfig(target_size=input_size, mode="eval", sbi_mode="none"))
        return ScoringDataset(base, run.perturbation)
    control = DatasetConfig(target_size=input_size, mode="eval", sbi_mode="multi_region", jpeg_sim_prob=0.0)
    return ScoringDataset(RealOnRealDataset(records, paths, control), run.perturbation, seed=run.real_on_real.seed)


@dataclass
class _Scores:
    logit: np.ndarray
    has_mask: np.ndarray
    her: np.ndarray | None
    embedding: np.ndarray | None
    embedding_index: np.ndarray | None
    pixel: PixelStats | None


def _score(run: _Run, scorer: Scorer, dataset: ScoringDataset, config: PredictConfig, device: torch.device) -> _Scores:
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=_worker_init,
    )
    with_mask = run.masks == "summary"
    kept = evenly_spaced_indices(len(dataset), run.max_embeddings) if run.max_embeddings else None
    logits: list[np.ndarray] = []
    has_mask: list[np.ndarray] = []
    hers: list[np.ndarray] = []
    embeddings: list[np.ndarray] = []
    pixels: list[PixelStats] = []
    pending: deque[Future[PixelStats]] = deque()
    offset = 0
    # Mask statistics are CPU work: one background thread keeps the scorer fed and preserves order.
    with ThreadPoolExecutor(max_workers=1) as pool:
        for batch in loader:
            out = scorer.score(batch["rgb"], with_mask)
            size = len(out.logit)
            logits.append(out.logit)
            has_mask.append(batch["has_mask"].numpy())
            if out.her is not None:
                hers.append(out.her)
            if kept is not None and out.embedding is not None:
                local = kept[(kept >= offset) & (kept < offset + size)] - offset
                embeddings.append(out.embedding[local])
            if with_mask and out.mask_prob is not None:
                pending.append(pool.submit(compute_pixel_stats, out.mask_prob, batch["target"].numpy()))
                while len(pending) >= _PIXEL_BACKLOG:
                    pixels.append(pending.popleft().result())
            offset += size
        pixels.extend(future.result() for future in pending)
    return _Scores(
        logit=np.concatenate(logits).astype(np.float32),
        has_mask=np.concatenate(has_mask).astype(bool),
        her=np.concatenate(hers).astype(np.float32) if hers else None,
        embedding=np.concatenate(embeddings).astype(np.float32) if embeddings else None,
        embedding_index=kept if embeddings else None,
        pixel=PixelStats.concatenate(pixels) if pixels else None,
    )


def _predictions(records: list[FrameRecord], scores: _Scores, paths: ProjectPaths, meta: dict[str, Any]) -> Predictions:
    def text(values: Any) -> np.ndarray:
        return np.array(list(values), dtype=str)

    def number(values: Any) -> np.ndarray:
        return np.array(list(values), dtype=np.int64)

    return Predictions(
        logit=scores.logit,
        label=number(r.label for r in records),
        video_key=text(r.video_key for r in records),
        dataset=text(r.dataset for r in records),
        manipulation=text(r.manipulation for r in records),
        compression=text(r.compression for r in records),
        video_id=text(r.video_id for r in records),
        frame_index=number(r.frame_index for r in records),
        face_idx=number(r.face_idx for r in records),
        face_file=text(f"{r.face_root}:{r.face_path}" for r in records),
        real_group=text(r.real_group or "" for r in records),
        category=text(r.category or "" for r in records),
        has_mask=scores.has_mask,
        her=scores.her,
        embedding=scores.embedding,
        embedding_index=scores.embedding_index,
        pixel=scores.pixel,
        meta=meta,
    )


def predict(config: PredictConfig, paths: ProjectPaths) -> Path:
    """Compute (or reuse) every run of ``config``; return the output folder."""
    scorer_config = parse_scorer(config.scorer)
    catalog = Catalog.from_yaml(resolve_path(config.catalog_file, paths), paths)
    files = scorer_config.files(paths)
    hashes = {name: sha256_file(path) for name, path in files.items()}
    runs = _plan(config, catalog, scorer_config, paths, hashes)
    pending = [run for run in runs if not _is_finished(run, config.overwrite)]
    for run in runs:
        if run not in pending:
            LOG.info("reusing %s", run.folder)
    output = resolve_path(config.output, paths)
    if not pending:
        return output
    device = resolve_device(config.device)
    scorer = scorer_config.build(device, paths, config.input_size)
    for run in pending:
        started = time.perf_counter()
        records = _records(run, catalog)
        dataset = _dataset(run, records, paths, config.input_size)
        loading_started = time.perf_counter()
        scores = _score(run, scorer, dataset, config, device)
        finished = time.perf_counter()
        pixel_status = "computed" if scores.pixel is not None else "not requested"
        if run.masks == "summary" and scores.pixel is None:
            pixel_status = "unavailable: the scorer returns no mask"
            LOG.warning("%s: %s", run.folder, pixel_status)
        meta = {
            **run.fingerprint,
            "catalog": run.catalog,
            "perturbation": run.fingerprint["config"]["perturbation"],
            "checkpoint": (
                {"path": str(files["checkpoint"]), "sha256": hashes["checkpoint"]} if "checkpoint" in files else None
            ),
            "model_config": getattr(scorer, "model_config", None),
            "pixel_statistics": pixel_status,
            **git_info(paths.project),
            "wall_time_s": finished - started,
            "frames_per_second": len(records) / (finished - loading_started),
        }
        save_predictions(_predictions(records, scores, paths, meta), run.folder)
        LOG.info("%s: %d frames, %.0f frames/s", run.folder, len(records), meta["frames_per_second"])
    return output
