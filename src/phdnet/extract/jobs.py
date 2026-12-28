"""Per-dataset extraction job builders (ports of the ``_run_*`` functions in the reference extractor).

A builder walks the raw dataset and returns the ordered job list plus the dataset-specific
manifest metadata. Nothing is decoded here. The selector and mask reducer names default to what
the reference used for the dataset and can be replaced per dataset through ``ExtractConfig``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from phdnet.data.splits import FfppSplits
from phdnet.extract.align import MASK_REDUCERS
from phdnet.extract.config import ExtractConfig
from phdnet.extract.select import SELECTORS
from phdnet.paths import ProjectPaths
from phdnet.registry import Registry

logger = logging.getLogger("phdnet.extract.jobs")

FFPP_MANIPULATIONS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
VIDEO_SUFFIXES = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"})


@dataclass(frozen=True)
class ExtractionJob:
    path: Path
    label: int
    manipulation: str | None
    compression: str | None
    split: str | None
    video_id: str
    rel_dir: str
    mask: Path | None = None
    selector: str = "largest"
    mask_reducer: str = "gray"
    extra_fields: dict[str, Any] = field(default_factory=dict)

    @property
    def multi_face(self) -> bool:
        return self.selector == "all"


@dataclass(frozen=True)
class JobPlan:
    jobs: list[ExtractionJob]
    extra_metadata: dict[str, Any]


JobBuilder = Callable[[ExtractConfig, ProjectPaths], JobPlan]
JOB_SOURCES: Registry[JobBuilder] = Registry("job source")


# --- file system helpers -------------------------------------------------------------------------


def file_names(directory: Path) -> frozenset[str]:
    """Names of the files in ``directory`` (empty when it does not exist).

    One directory listing instead of one ``is_file()`` per file: on the container's Windows mount a
    single stat costs milliseconds, which adds up to minutes over the thousands of videos and masks.
    """
    if not directory.is_dir():
        return frozenset()
    with os.scandir(directory) as entries:
        return frozenset(entry.name for entry in entries if entry.is_file())


def list_videos(directory: Path) -> list[Path]:
    return [directory / name for name in sorted(file_names(directory)) if Path(name).suffix.lower() in VIDEO_SUFFIXES]


class MaskLookup:
    """First existing mask among candidate paths; lists each mask folder once per builder call."""

    def __init__(self) -> None:
        self._listings: dict[Path, frozenset[str]] = {}

    def first(self, *candidates: Path) -> Path | None:
        for candidate in candidates:
            folder = candidate.parent
            if folder not in self._listings:
                self._listings[folder] = file_names(folder)
            if candidate.name in self._listings[folder]:
                return candidate
        return None


def first_dir(*candidates: Path | None) -> Path | None:
    for candidate in candidates:
        if candidate is not None and candidate.is_dir():
            return candidate
    return None


def first_file(*candidates: Path | None) -> Path | None:
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate
    return None


def _require_root(root: Path, label: str) -> Path:
    if not root.is_dir():
        raise FileNotFoundError(f"{label} dataset root not found: {root}; set the matching PHD_NET_* variable")
    return root


def _compressions(config: ExtractConfig) -> tuple[str, ...]:
    return config.compressions or ("c23", "c40")


def _selector_for(config: ExtractConfig, dataset: str, default: str) -> str:
    return config.selectors.get(dataset, default)


def _reducer_for(config: ExtractConfig, dataset: str, default: str) -> str:
    """Override only for jobs that have a mask (the reducer is irrelevant without one)."""
    return config.mask_reducers.get(dataset, default)


def ffpp_mask_video(lookup: MaskLookup, ffpp_root: Path, manipulation: str, stem: str) -> Path | None:
    return lookup.first(
        ffpp_root / "manipulated_sequences" / manipulation / "masks" / "videos" / f"{stem}.mp4",
        ffpp_root / manipulation / "masks" / "videos" / f"{stem}.mp4",
        ffpp_root / "manipulated_sequences" / manipulation / "masks" / f"{stem}.mp4",
    )


def dfd_mask_video(lookup: MaskLookup, ffpp_root: Path, stem: str) -> Path | None:
    return lookup.first(
        ffpp_root / "manipulated_sequences" / "DeepFakeDetection" / "masks" / "videos" / f"{stem}.mp4",
        ffpp_root / "DeepFakeDetection" / "masks" / "videos" / f"{stem}.mp4",
        ffpp_root / "manipulated_sequences" / "DeepFakeDetection" / "masks" / f"{stem}.mp4",
    )


def faceshifter_videos_dir(config: ExtractConfig, paths: ProjectPaths, ffpp_root: Path, compression: str) -> Path | None:
    if config.faceshifter_root is not None:
        base = config.faceshifter_root
        found = first_dir(base / compression / "videos", base / "raw" / "videos", base / "videos", base)
        if found is not None:
            return found
    found = first_dir(
        ffpp_root / "FaceShifter" / compression / "videos",
        ffpp_root / "faceshifter" / compression / "videos",
        ffpp_root / "manipulated_sequences" / "FaceShifter" / compression / "videos",
    )
    if found is not None:
        return found
    return first_dir(
        paths.project / "datasets" / "FaceShifter" / compression / "videos",
        paths.project / "FaceShifter" / compression / "videos",
    )


# --- builders ------------------------------------------------------------------------------------


@JOB_SOURCES.register("ffpp")
def build_ffpp(config: ExtractConfig, paths: ProjectPaths) -> JobPlan:
    """FF++ reals (youtube) and the four manipulations.

    ``split`` is always None and ``rel_dir`` starts with ``unsplit``: the reference split lookup never
    matched (see docs), the real data was extracted that way and the official split is assigned
    later by ``phdnet.data.sources.ffpp``.
    """
    root = _require_root(paths.ffpp, "FF++ (FaceForensics++)")
    compressions = _compressions(config)
    selector = _selector_for(config, "ffpp", "largest")
    reducer = _reducer_for(config, "ffpp", "gray")
    masks = MaskLookup()
    jobs: list[ExtractionJob] = []
    for compression in compressions:
        real_dir = first_dir(
            root / "original_sequences" / "youtube" / compression / "videos",
            root / "youtube" / compression / "videos",
            root / compression / "videos",
        )
        if real_dir is None:
            raise FileNotFoundError(
                f"FF++ youtube real videos not found for compression {compression}; "
                f"expected {root / 'original_sequences' / 'youtube' / compression / 'videos'}"
            )
        for video_path in list_videos(real_dir):
            stem = video_path.stem
            jobs.append(
                ExtractionJob(
                    path=video_path, label=0, manipulation="youtube", compression=compression, split=None,
                    video_id=stem, rel_dir=f"unsplit/{compression}/youtube/{stem}", mask=None,
                    selector=selector, mask_reducer="gray",
                )
            )
        for manipulation in FFPP_MANIPULATIONS:
            manip_dir = first_dir(
                root / "manipulated_sequences" / manipulation / compression / "videos",
                root / manipulation / compression / "videos",
            )
            if manip_dir is None:
                logger.warning("FF++ %s videos not found for compression %s; skipping this manipulation", manipulation, compression)
                continue
            for video_path in list_videos(manip_dir):
                stem = video_path.stem
                mask = ffpp_mask_video(masks, root, manipulation, stem)
                jobs.append(
                    ExtractionJob(
                        path=video_path, label=1, manipulation=manipulation, compression=compression, split=None,
                        video_id=stem, rel_dir=f"unsplit/{compression}/{manipulation}/{stem}", mask=mask,
                        selector=selector, mask_reducer=reducer if mask is not None else "gray",
                    )
                )
    if not jobs:
        raise FileNotFoundError(f"no FF++ videos found under {root}")
    real_count = sum(1 for job in jobs if job.label == 0)
    logger.info("ffpp: queued %d youtube real videos and %d manipulated videos for compressions %s", real_count, len(jobs) - real_count, ", ".join(compressions))
    return JobPlan(jobs, {"compressions": list(compressions), "manipulations": list(FFPP_MANIPULATIONS)})


@JOB_SOURCES.register("faceshifter")
def build_faceshifter(config: ExtractConfig, paths: ProjectPaths) -> JobPlan:
    """FaceShifter videos whose id is in the official FF++ test split."""
    root = _require_root(paths.ffpp, "FF++ (FaceForensics++)")
    splits = FfppSplits.from_paths(paths)
    compressions = _compressions(config)
    selector = _selector_for(config, "faceshifter", "largest")
    jobs: list[ExtractionJob] = []
    for compression in compressions:
        videos_dir = faceshifter_videos_dir(config, paths, root, compression)
        if videos_dir is None:
            raise FileNotFoundError(
                f"FaceShifter videos directory not found for compression {compression}; "
                "set faceshifter_root or place the dataset next to the FF++ root"
            )
        videos = list_videos(videos_dir)
        kept = [video for video in videos if splits.split_of(video.stem) == "test"]
        logger.info("faceshifter %s: %d of %d videos pass the official FF++ test split", compression, len(kept), len(videos))
        for video_path in kept:
            stem = video_path.stem
            jobs.append(
                ExtractionJob(
                    path=video_path, label=1, manipulation="FaceShifter", compression=compression, split="test",
                    video_id=stem, rel_dir=f"{compression}/{stem}", mask=None, selector=selector,
                )
            )
    if not jobs:
        raise FileNotFoundError("no FaceShifter videos matched the official FF++ test split")
    return JobPlan(jobs, {"compressions": list(compressions)})


def _dfd_plan(config: ExtractConfig, paths: ProjectPaths, mask_guided: bool) -> JobPlan:
    """DFD c23/c40. ``mask_guided`` keeps only the fakes and picks, per frame, the face the
    manipulation mask covers (the reals come from the plain ``dfd`` manifest)."""
    root = _require_root(paths.ffpp, "FF++ (FaceForensics++)")
    name = "dfd_maskguided" if mask_guided else "dfd"
    compressions = _compressions(config)
    real_selector = _selector_for(config, name, "largest")
    fake_selector = _selector_for(config, name, "mask_overlap" if mask_guided else "largest")
    reducer = _reducer_for(config, name, "gray")
    masks = MaskLookup()
    jobs: list[ExtractionJob] = []
    for compression in compressions:
        actors_dir = first_dir(
            root / "original_sequences" / "actors" / compression / "videos",
            root / "actors" / compression / "videos",
        )
        if actors_dir is None:
            raise FileNotFoundError(
                f"DeepFakeDetection actors videos not found for compression {compression}; "
                f"expected {root / 'original_sequences' / 'actors' / compression / 'videos'}"
            )
        dfd_dir = first_dir(
            root / "manipulated_sequences" / "DeepFakeDetection" / compression / "videos",
            root / "DeepFakeDetection" / compression / "videos",
        )
        if dfd_dir is None:
            raise FileNotFoundError(
                f"DeepFakeDetection fake videos not found for compression {compression}; "
                f"expected {root / 'manipulated_sequences' / 'DeepFakeDetection' / compression / 'videos'}"
            )
        actor_videos = list_videos(actors_dir)
        dfd_videos = list_videos(dfd_dir)
        logger.info("dfd %s: found %d actors videos and %d DeepFakeDetection videos", compression, len(actor_videos), len(dfd_videos))
        if len(actor_videos) != 363:
            logger.warning("dfd %s: expected 363 actors videos, found %d", compression, len(actor_videos))
        if len(dfd_videos) != 3068:
            logger.warning("dfd %s: expected 3068 DeepFakeDetection videos, found %d", compression, len(dfd_videos))
        for video_path in [] if mask_guided else actor_videos:
            stem = video_path.stem
            jobs.append(
                ExtractionJob(
                    path=video_path, label=0, manipulation="actors", compression=compression, split="test",
                    video_id=stem, rel_dir=f"{compression}/actors/{stem}", mask=None, selector=real_selector,
                )
            )
        for video_path in dfd_videos:
            stem = video_path.stem
            mask = dfd_mask_video(masks, root, stem)
            jobs.append(
                ExtractionJob(
                    path=video_path, label=1, manipulation="DeepFakeDetection", compression=compression, split="test",
                    video_id=stem, rel_dir=f"{compression}/DeepFakeDetection/{stem}", mask=mask, selector=fake_selector,
                    mask_reducer=reducer if mask is not None else "gray",
                )
            )
    if not jobs:
        raise FileNotFoundError(f"no DeepFakeDetection videos found under {root}")
    extra: dict[str, Any] = {"compressions": list(compressions)}
    if mask_guided:
        extra.update({"face_select": fake_selector, "min_mask_overlap": config.min_mask_overlap, "reals_from": "manifest_dfd_v3.json"})
    return JobPlan(jobs, extra)


@JOB_SOURCES.register("dfd")
def build_dfd(config: ExtractConfig, paths: ProjectPaths) -> JobPlan:
    return _dfd_plan(config, paths, mask_guided=False)


@JOB_SOURCES.register("dfd_maskguided")
def build_dfd_maskguided(config: ExtractConfig, paths: ProjectPaths) -> JobPlan:
    return _dfd_plan(config, paths, mask_guided=True)


CELEBDF_TEST_VIDEOS = 518


def parse_celebdf_line(raw_line: str) -> tuple[int | None, str] | None:
    """``"1 YouTube-real/00170.mp4"`` -> (label, path) with label 0 = real, 1 = fake; None if blank.

    The official list writes 1 for real and 0 for fake, the opposite of our convention. A line
    without the number gives label None.
    """
    text = raw_line.strip().replace("\\", "/")
    if not text:
        return None
    head, _, rest = text.partition(" ")
    if head in ("0", "1") and rest.strip():
        return 1 - int(head), rest.strip()
    return None, text


@JOB_SOURCES.register("celebdf")
def build_celebdf(config: ExtractConfig, paths: ProjectPaths) -> JobPlan:
    """The official 518-video Celeb-DF test list.

    Fixes the reference code, which looked for files named after the whole line, list label included, and so
    resolved no video. Missing videos are an error unless ``allow_missing_videos`` is set.
    """
    root = _require_root(paths.celebdf, "Celeb-DF")
    selector = _selector_for(config, "celebdf", "largest")
    list_file = first_file(
        root / "List_of_testing_videos.txt",
        root / "list_of_testing_videos.txt",
        root / "lists" / "List_of_testing_videos.txt",
    )
    if list_file is None:
        raise FileNotFoundError(f"Celeb-DF List_of_testing_videos.txt not found under {root}")
    jobs: list[ExtractionJob] = []
    missing: list[str] = []
    for raw_line in list_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        parsed = parse_celebdf_line(raw_line)
        if parsed is None:
            continue
        listed_label, token = parsed
        label = 0 if ("YouTube-real" in token or "Celeb-real" in token) else 1
        if listed_label is not None and listed_label != label:
            raise ValueError(f"celebdf: list label and folder disagree in {list_file}: {raw_line.strip()!r}")
        if "/" in token:
            category = token.split("/")[0]
        else:
            category = "Celeb-synthesis" if label == 1 else "Celeb-real"
        candidates = [root / token]
        if "/" not in token:
            candidates.extend(
                [root / "Celeb-real" / token, root / "Celeb-synthesis" / token, root / "YouTube-real" / token, root / "Celeb-fake" / token]
            )
        video_path = first_file(*candidates)
        if video_path is None:
            missing.append(token)
            continue
        stem = video_path.stem
        jobs.append(
            ExtractionJob(
                path=video_path, label=label, manipulation=category, compression=None, split="test",
                video_id=stem, rel_dir=f"{category}/{stem}", mask=None, selector=selector,
                extra_fields={"official_518_test_list": True},
            )
        )
    if not jobs:
        raise FileNotFoundError(f"no Celeb-DF test videos could be resolved from {list_file}")
    if missing or len(jobs) != CELEBDF_TEST_VIDEOS:
        message = (
            f"celebdf: resolved {len(jobs)} of the {CELEBDF_TEST_VIDEOS} official test videos; "
            f"{len(missing)} listed videos not found, e.g. {missing[:3]}"
        )
        if not config.allow_missing_videos:
            raise FileNotFoundError(f"{message} (allow_missing_videos=true extracts the rest)")
        logger.warning(message)
    return JobPlan(jobs, {"official_518_test_list": True, "test_list_file": str(list_file), "missing_videos": missing})


@JOB_SOURCES.register("ffiw10k")
def build_ffiw10k(config: ExtractConfig, paths: ProjectPaths) -> JobPlan:
    """FFIW-10K val: source reals and target fakes, several faces per frame, magenta masks."""
    root = _require_root(paths.ffiw, "FFIW10K")
    split = "val"
    selector = _selector_for(config, "ffiw10k", "all")
    reducer = _reducer_for(config, "ffiw10k", "max")
    masks = MaskLookup()
    source_dir = first_dir(root / "source" / split, root / split / "source")
    target_dir = first_dir(root / "target" / split, root / split / "target")
    mask_dir = first_dir(root / "target_mask" / split, root / split / "target_mask", root / "mask" / split)
    if source_dir is None or target_dir is None:
        raise FileNotFoundError(f"FFIW10K {split} directories not found under {root}; expected source/{split} and target/{split}")
    source_videos = list_videos(source_dir)
    target_videos = list_videos(target_dir)
    logger.info("ffiw10k: found %d source real videos and %d target fake videos in %s", len(source_videos), len(target_videos), split)
    if len(source_videos) != 250:
        logger.warning("ffiw10k: expected 250 source val videos, found %d", len(source_videos))
    if len(target_videos) != 250:
        logger.warning("ffiw10k: expected 250 target val videos, found %d", len(target_videos))
    jobs: list[ExtractionJob] = []
    for video_path in source_videos:
        stem = video_path.stem
        jobs.append(
            ExtractionJob(
                path=video_path, label=0, manipulation="source", compression=None, split=split,
                video_id=stem, rel_dir=f"{split}/source/{stem}", mask=None, selector=selector,
            )
        )
    for video_path in target_videos:
        stem = video_path.stem
        mask = None
        if mask_dir is not None:
            mask = masks.first(mask_dir / f"{stem}_mask.mp4", mask_dir / f"{stem}.mp4")
        jobs.append(
            ExtractionJob(
                path=video_path, label=1, manipulation="target", compression=None, split=split,
                video_id=stem, rel_dir=f"{split}/target/{stem}", mask=mask, selector=selector, mask_reducer=reducer,
            )
        )
    if not jobs:
        raise FileNotFoundError(f"no FFIW10K val videos found under {root}")
    return JobPlan(jobs, {"val_split": split, "multi_face": selector == "all", "max_faces": config.max_faces, "mask_reduce": reducer})


def build_jobs(name: str, config: ExtractConfig, paths: ProjectPaths) -> JobPlan:
    """Run the builder of ``name`` after checking that the config only names known things."""
    for table, label in ((config.selectors, "selectors"), (config.mask_reducers, "mask_reducers")):
        unknown = sorted(set(table) - set(JOB_SOURCES.names()))
        if unknown:
            raise KeyError(f"{label} given for unknown datasets {unknown}; available: {', '.join(JOB_SOURCES.names())}")
    plan = JOB_SOURCES.get(name)(config, paths)
    for job in plan.jobs:
        SELECTORS.get(job.selector)
        MASK_REDUCERS.get(job.mask_reducer)
    return plan
