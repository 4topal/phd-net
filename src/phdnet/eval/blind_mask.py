"""Blind_Center_Mask baseline: the mean of seeded FF++ training masks (benchmark protocol section 4).

Frames and arithmetic are those of ``calibrate_on_ffpp_val`` in the reference code. Unlike the reference there is no
fallback to validation masks: if the training masks cannot be used, this raises.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field

from phdnet.config import ConfigError, StrictModel
from phdnet.data.catalog import Catalog
from phdnet.data.dataset import CLEAN_MASKED_MANIPULATIONS
from phdnet.data.image_io import load_binary_mask
from phdnet.data.schema import FrameRecord
from phdnet.eval.scorer import resolve_path
from phdnet.paths import ProjectPaths
from phdnet.utils.gitinfo import git_info
from phdnet.utils.hashing import sha256_file


class BlindMaskConfig(StrictModel):
    catalog: str = "ffpp_c23_train"
    catalog_file: str = "configs/data/catalog.yaml"
    filters: dict[str, Any] = {}
    manipulations: tuple[str, ...] = CLEAN_MASKED_MANIPULATIONS
    count: int = Field(500, gt=0)
    seed: int = 42
    input_size: int = Field(224, gt=0)
    output: str  # .npy; a .json with the same stem describes it


def select_records(records: list[FrameRecord], config: BlindMaskConfig) -> list[FrameRecord]:
    """Seeded sample (in draw order) of the masked fakes, taken in catalog order."""
    masked = [r for r in records if r.label == 1 and r.manipulation in config.manipulations and r.has_mask]
    if not masked:
        raise ValueError(f"no masked fakes of {list(config.manipulations)} in catalog entry {config.catalog!r}")
    pick = np.random.default_rng(config.seed).choice(len(masked), size=min(config.count, len(masked)), replace=False)
    return [masked[int(i)] for i in pick]


def mean_mask(records: list[FrameRecord], paths: ProjectPaths, input_size: int) -> tuple[np.ndarray, int]:
    """(float32 mean of the masks that have positive pixels, number of masks used)."""

    def load(record: FrameRecord) -> np.ndarray:
        mask = load_binary_mask(record.mask_file(paths), record.invert_mask_polarity, input_size)
        if mask is None:
            raise FileNotFoundError(f"unreadable mask {str(record.mask_file(paths))!r}")
        return (mask >= 128).astype(np.float32)

    total = np.zeros((input_size, input_size), dtype=np.float32)
    used = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for mask in pool.map(load, records):  # keeps draw order: float sums depend on it
            if float(mask.sum()) > 0:
                total += mask
                used += 1
    if used == 0:
        raise ValueError(f"all {len(records)} sampled masks are empty")
    return (total / float(used)).astype(np.float32), used


def build_blind_mask(config: BlindMaskConfig, paths: ProjectPaths) -> Path:
    out = resolve_path(config.output, paths)
    if out.suffix != ".npy":
        raise ConfigError(f"blind mask output must end in .npy, got {config.output!r}")
    catalog = Catalog.from_yaml(resolve_path(config.catalog_file, paths), paths)
    chosen = select_records(catalog.records(config.catalog, **config.filters), config)
    mask, used = mean_mask(chosen, paths, config.input_size)
    manifests = dict.fromkeys(part.manifest for part in catalog.entry(config.catalog).parts)
    info = {
        "config": config.model_dump(mode="json"),
        "manifests": {name: sha256_file(paths.manifests / f"{name}.json") for name in manifests},
        "sampled": len(chosen),
        "used": used,
        "seed": config.seed,
        **git_info(paths.project),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "wb") as handle:
        np.save(handle, mask)
    os.replace(tmp, out)
    out.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return out
