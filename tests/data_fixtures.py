"""Synthetic project trees for the data-layer tests (files are empty: only names matter)."""

from __future__ import annotations

import json
from pathlib import Path

from phdnet.data.splits import compute_split_hash
from phdnet.paths import ProjectPaths

TRAIN_IDS = [f"{i:03d}" for i in range(0, 720)]
VAL_IDS = [f"{i:03d}" for i in range(720, 860)]
TEST_IDS = [f"{i:03d}" for i in range(860, 1000)]


def make_paths(root: Path) -> ProjectPaths:
    names = list(ProjectPaths.__dataclass_fields__)
    kwargs = {name: root / name for name in names}
    kwargs["project"] = root
    kwargs["datasets"] = root / "datasets"
    kwargs["processed"] = root / "data" / "processed_v3"
    kwargs["manifests"] = root / "data" / "manifests_v2"
    kwargs["outputs"] = root / "outputs_v3"
    kwargs["dfdc"] = root / "datasets" / "dfdc"
    kwargs["wilddeepfake"] = root / "datasets" / "wilddeepfake"
    kwargs["dolos"] = root / "datasets" / "dolos" / "wacv_data"
    kwargs["df40"] = root / "datasets" / "df40test"
    kwargs["ffiw"] = root / "datasets" / "ffiw10k"
    kwargs["ffpp"] = root / "datasets" / "FF_Dataset"
    kwargs["celebdf"] = root / "datasets" / "celebdf_v2"
    kwargs["deepfakebench_jsons"] = root / "datasets" / "deepfakebench_jsons"
    return ProjectPaths(**kwargs)


def split_cache(extra_train_pairs: tuple[str, ...] = ()) -> dict:
    return {
        "source": "official_ffpp_deepfakebench",
        "split_hash": "0" * 64,
        "train": {"base_ids": list(TRAIN_IDS), "pair_ids": list(extra_train_pairs)},
        "val": {"base_ids": list(VAL_IDS), "pair_ids": []},
        "test": {"base_ids": list(TEST_IDS), "pair_ids": []},
    }


def write_split_cache(paths: ProjectPaths) -> Path:
    target = paths.outputs / "splits" / "ffpp_official_splits.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(split_cache()), encoding="utf-8")
    return target


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


def entry(frame_path, label, manipulation, video_id, compression="c23", frame_index=0, mask_path=None, split=None, dataset="ffpp", **extra):
    return {
        "frame_path": frame_path, "mask_path": mask_path, "label": label, "manipulation": manipulation,
        "compression": compression, "dataset": dataset, "video_id": video_id, "frame_index": frame_index,
        "face_idx": 0, "split": split, **extra,
    }


def write_extractor_manifest(paths: ProjectPaths, subdir: str, entries: list[dict], create_files: bool = True, **top) -> Path:
    """processed/<subdir>/manifest... plus the face/mask files the entries reference."""
    if create_files:
        for e in entries:
            touch(paths.processed / subdir / "faces" / e["frame_path"])
            if e.get("mask_path"):
                touch(paths.processed / subdir / "masks" / e["mask_path"])
    target = paths.processed / f"manifest_{subdir}_v3.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"metadata": {"dataset": subdir}, "entries": entries, **top}), encoding="utf-8")
    return target


def write_official_split(paths: ProjectPaths) -> str:
    """Files as published with FF++ (lists of id pairs) under the FF++ folder; returns the split hash."""
    folder = paths.ffpp / "splits"
    folder.mkdir(parents=True, exist_ok=True)
    ids = {"train": TRAIN_IDS, "val": VAL_IDS, "test": TEST_IDS}
    for name, values in ids.items():
        pairs = [list(pair) for pair in zip(values[::2], values[1::2])]
        (folder / f"{name}.json").write_text(json.dumps(pairs), encoding="utf-8")
    return compute_split_hash({name: set(values) for name, values in ids.items()})
