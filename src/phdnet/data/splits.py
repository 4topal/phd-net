"""FaceForensics++ official 720/140/140 split (DeepfakeBench lists).

Port of ``src_v3/config_v3.load_official_ffpp_splits`` and the membership logic of
``src_v3/dataset_v3._filter_ffpp_official``. Unlike src_v3 this module is read-only: it never
writes the split cache. Membership uses base ids only: a video id belongs to a split when it is a
base id of that split, or a pair ``a_b`` whose two parts are both base ids of that split.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from phdnet.paths import ProjectPaths

SPLIT_NAMES = ("train", "val", "test")
EXPECTED_SIZES = {"train": 720, "val": 140, "test": 140}
CACHE_SOURCE_TAG = "official_ffpp_deepfakebench"
CACHE_RELATIVE = Path("splits") / "ffpp_official_splits.json"
DEEPFAKEBENCH_JSON = "FaceForensics++.json"


class SplitError(ValueError):
    """The official split definition is missing or inconsistent."""


def _coerce_id_list(node: Any) -> list[str]:
    if isinstance(node, dict):
        return [str(key) for key in node]
    if isinstance(node, (list, tuple)):
        return [str(item) for item in node]
    raise SplitError(f"unsupported id container: {type(node).__name__}")


def compute_split_hash(base_sets: Mapping[str, set[str]]) -> str:
    digest = hashlib.sha256()
    for name in SPLIT_NAMES:
        digest.update(name.encode("utf-8"))
        digest.update(b":")
        digest.update("\n".join(sorted(base_sets[name])).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def is_valid_split_cache(data: Any) -> bool:
    """Same validation as ``config_v3._is_valid_split_cache``."""
    if not isinstance(data, dict):
        return False
    if data.get("source") != CACHE_SOURCE_TAG:
        return False
    split_hash = data.get("split_hash")
    if not isinstance(split_hash, str) or len(split_hash) != 64:
        return False
    base_sets: list[set[str]] = []
    for name, expected in EXPECTED_SIZES.items():
        node = data.get(name)
        if not isinstance(node, dict):
            return False
        base_ids = node.get("base_ids")
        pair_ids = node.get("pair_ids")
        if not isinstance(base_ids, list) or not isinstance(pair_ids, list):
            return False
        if len(base_ids) != expected:
            return False
        base_set = {str(item) for item in base_ids}
        if len(base_set) != expected:
            return False
        if len({str(item) for item in pair_ids}) != len(pair_ids):
            return False
        base_sets.append(base_set)
    if len(base_sets[0] | base_sets[1] | base_sets[2]) != 1000:
        return False
    if base_sets[0] & base_sets[1] or base_sets[0] & base_sets[2] or base_sets[1] & base_sets[2]:
        return False
    return True


def _base_sets_from_deepfakebench(path: Path) -> dict[str, set[str]]:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    try:
        real_entry = payload["FaceForensics++"]["FF-real"]
    except (KeyError, TypeError) as exc:
        raise SplitError(f"{path}: FaceForensics++ / FF-real entry not found") from exc
    base_sets: dict[str, set[str]] = {}
    for name in SPLIT_NAMES:
        try:
            node = real_entry[name]["c23"]
        except (KeyError, TypeError) as exc:
            raise SplitError(f"{path}: FF-real / {name} / c23 entry not found") from exc
        base_sets[name] = {str(item) for item in _coerce_id_list(node)}
    present = base_sets["train"] | base_sets["val"] | base_sets["test"]
    # The DeepfakeBench lists omit a few ids; the official protocol puts them in train.
    for index in range(1000):
        ident = f"{index:03d}"
        if ident not in present:
            base_sets["train"].add(ident)
    for name, expected in EXPECTED_SIZES.items():
        if len(base_sets[name]) != expected:
            raise SplitError(f"FF++ {name} split has {len(base_sets[name])} ids, expected {expected}")
    seen: dict[str, str] = {}
    for name in SPLIT_NAMES:
        for ident in base_sets[name]:
            if ident in seen:
                raise SplitError(f"id {ident} is in two splits ({seen[ident]}, {name})")
            seen[ident] = name
    if len(seen) != 1000:
        raise SplitError(f"expected 1000 distinct ids, got {len(seen)}")
    return base_sets


class FfppSplits:
    """Official FF++ split membership. Read-only."""

    def __init__(self, base_sets: Mapping[str, set[str]], split_hash: str, origin: str) -> None:
        self._base_sets = {name: frozenset(base_sets[name]) for name in SPLIT_NAMES}
        self.split_hash = split_hash
        self.origin = origin

    @classmethod
    def from_paths(cls, paths: ProjectPaths) -> FfppSplits:
        """Cache under the outputs root if valid, else the DeepfakeBench JSON (never writes)."""
        cache = paths.outputs / CACHE_RELATIVE
        if cache.is_file():
            try:
                with open(cache, "r", encoding="utf-8") as handle:
                    cached = json.load(handle)
            except (OSError, ValueError):
                cached = None
            if is_valid_split_cache(cached):
                return cls.from_cache_dict(cached, origin=str(cache))
        json_path = paths.deepfakebench_jsons / DEEPFAKEBENCH_JSON
        if not json_path.is_file():
            raise FileNotFoundError(f"official FF++ split JSON not found: {json_path}")
        base_sets = _base_sets_from_deepfakebench(json_path)
        return cls(base_sets, compute_split_hash(base_sets), origin=str(json_path))

    @classmethod
    def from_cache_dict(cls, data: Mapping[str, Any], origin: str = "<dict>") -> FfppSplits:
        if not is_valid_split_cache(data):
            raise SplitError(f"invalid FF++ split cache ({origin})")
        base_sets = {name: {str(x) for x in data[name]["base_ids"]} for name in SPLIT_NAMES}
        return cls(base_sets, str(data["split_hash"]), origin=origin)

    def base_ids(self, split: str) -> frozenset[str]:
        return self._base_sets[split]

    def _in_split(self, candidate: str, split: str) -> bool:
        base = self._base_sets[split]
        if candidate in base:
            return True
        parts = candidate.split("_")
        return len(parts) == 2 and parts[0] in base and parts[1] in base

    def split_of(self, video_id: str) -> str | None:
        """Split of a video id (tries the id, its basename and its stem); None if in no split."""
        vid = str(video_id)
        base = os.path.basename(vid.replace("\\", "/"))
        stem = os.path.splitext(base)[0]
        for split in SPLIT_NAMES:
            for candidate in (vid, base, stem):
                if candidate and self._in_split(candidate, split):
                    return split
        return None
