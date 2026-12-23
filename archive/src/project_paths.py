from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def get_datasets_root() -> Path:
    configured = os.environ.get("PHD_NET_DATASETS")
    if configured:
        return Path(configured).expanduser().resolve()

    repository_datasets = PROJECT_ROOT / "datasets"
    if repository_datasets.is_dir():
        return repository_datasets

    return repository_datasets


def get_ffpp_root() -> Path:
    configured = os.environ.get("PHD_NET_FFPP")
    if configured:
        return Path(configured).expanduser().resolve()

    candidates = [
        Path("/datasets_ffpp"),
        get_datasets_root() / "FF_Dataset",
        get_datasets_root() / "ffpp",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand

    return get_datasets_root() / "FF_Dataset"


def get_celebdf_root() -> Path:
    configured = os.environ.get("PHD_NET_CELEBDF")
    if configured:
        return Path(configured).expanduser().resolve()

    candidates = [
        Path("/datasets_celebdf"),
        get_datasets_root() / "celebdf_v2",
        get_datasets_root() / "celebdf",
    ]
    for cand in candidates:
        if cand.is_dir() and (cand / "List_of_testing_videos.txt").is_file():
            return cand

    for cand in candidates:
        if cand.is_dir():
            return cand

    return get_datasets_root() / "celebdf_v2"
