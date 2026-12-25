"""DF40 test split: one DeepfakeBench JSON per method (FF++-based where available)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from phdnet.data.schema import FrameRecord
from phdnet.data.sources.base import (
    SOURCES,
    SourceConverter,
    SourceError,
    SourceParams,
    build_header,
    file_input,
    is_image,
    read_json,
    rel_to_root,
)
from phdnet.paths import ProjectPaths
from phdnet.utils.listing import walk_tree

DF40_METHOD_CATEGORIES: dict[str, list[str]] = {
    "FS": ["blendface", "deepfacelab", "e4s", "facedancer", "faceswap", "fsgan", "inswap", "mobileswap", "simswap", "uniface"],
    "FR": ["danet", "facevid2vid", "fomm", "heygen", "hyperreenact", "lia", "mcnet", "MRAA", "one_shot_free", "pirender", "sadtalker", "tpsm", "wav2lip"],
    "EFS": ["ddim", "DiT", "MidJourney", "pixart", "RDDM", "sd2.1", "SiT", "StyleGAN2", "StyleGAN3", "StyleGANXL", "VQGAN", "whichfaceisreal"],
    "FE": ["CollabDiff", "e4e", "stargan", "starganv2", "styleclip"],
}
JSON_ALIASES = {"whichfaceisreal": "whichisreal"}
SKIP_DIRS = {"__macosx", "cdf", "cdfv2"}
REAL_DIR_NAME = "faceforensics++_real_data_for_df40"


class Df40Params(SourceParams):
    categories: tuple[str, ...] = ("FS", "FR", "EFS", "FE")
    methods: tuple[str, ...] | None = None  # restrict to these methods (default: all of the categories)
    max_frames_per_video: int = 32


def find_json_files(root: str) -> dict[str, str]:
    """Lower-cased file name -> path of every ``*.json`` inside a folder named ``dataset_json``.

    The per-method image folders are not searched: they hold tens of thousands of directories, and
    walking them took ~20 minutes on the container's Windows mount.
    """
    image_dirs = {REAL_DIR_NAME, *(m.lower() for names in DF40_METHOD_CATEGORIES.values() for m in names)}
    files: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        if dirpath == root:
            dirnames[:] = [d for d in dirnames if d.lower() not in image_dirs]
        if os.path.basename(dirpath).lower() != "dataset_json":
            continue
        for name in filenames:
            if name.lower().endswith(".json"):
                files[name.lower()] = os.path.join(dirpath, name)
    return files


def method_json(json_files: dict[str, str], method: str) -> str | None:
    """"<method>_ff.json" if present, else "<method>.json"; aggregates and Celeb-DF lists are never used."""
    base = JSON_ALIASES.get(method.lower(), method.lower())
    for name in (f"{base}_ff.json", f"{base}.json"):
        if name in json_files:
            return json_files[name]
    return None


class SuffixIndex:
    """Resolves DeepfakeBench-style relative paths against a folder whose nesting differs from the JSON
    (e.g. "StyleGAN2/ff/078/x.png" stored as "StyleGAN2/StyleGAN2/ff/078/x.png")."""

    def __init__(self, base_dir: str) -> None:
        self.by_tail: dict[tuple[str, str], list[str]] = {}
        for dirpath, _dirnames, filenames in walk_tree(base_dir, skip=SKIP_DIRS):
            parent = os.path.basename(dirpath).lower()
            for name in filenames:
                if is_image(name):
                    self.by_tail.setdefault((parent, name.lower()), []).append(os.path.join(dirpath, name))

    def resolve(self, rel_parts: list[str]) -> str | None:
        if len(rel_parts) < 2:
            return None
        candidates = self.by_tail.get((rel_parts[-2].lower(), rel_parts[-1].lower()), [])
        suffix = "/" + "/".join(rel_parts).lower()
        matches = sorted(c for c in candidates if c.replace("\\", "/").lower().endswith(suffix))
        return matches[0] if matches else None


@SOURCES.register("df40")
class Df40Source(SourceConverter):
    """Fakes get manipulation=<method>. Reals get manipulation="real" and ``real_group``: "ffpp" for
    the shared FF++ c23 reals, or the method name for methods with their own reals (CollabDiff,
    heygen, ...). Fakes carry the real_group of their own JSON. Frames listed in a JSON but absent
    on disk are counted (``per_method[...].missing_frames``), not loaded; so are zero-byte files
    (``empty_frames``: 5 MidJourney and 4 starganv2 images of the public download)."""

    name = "df40"
    params_model = Df40Params

    @classmethod
    def unavailable_reason(cls, paths: ProjectPaths) -> str | None:
        if paths.df40.is_dir() and find_json_files(str(paths.df40)):
            return None
        return f"no dataset_json folder under {paths.df40}"

    def _methods(self) -> list[tuple[str, str]]:
        params: Df40Params = self.params  # type: ignore[assignment]
        requested = [c.upper() for c in params.categories]
        unknown = [c for c in requested if c not in DF40_METHOD_CATEGORIES]
        if unknown:
            raise SourceError(f"unknown DF40 categories {unknown}; expected {list(DF40_METHOD_CATEGORIES)}")
        methods = [(cat, m) for cat, names in DF40_METHOD_CATEGORIES.items() if cat in requested for m in names]
        if params.methods is not None:
            wanted = {m.lower() for m in params.methods}
            known = {m.lower() for _, m in methods}
            if wanted - known:
                raise SourceError(f"DF40 methods not in the requested categories: {sorted(wanted - known)}")
            methods = [(cat, m) for cat, m in methods if m.lower() in wanted]
        return methods

    def convert(self, paths: ProjectPaths) -> tuple[list[FrameRecord], dict[str, Any]]:
        params: Df40Params = self.params  # type: ignore[assignment]
        root = paths.df40
        if not root.is_dir():
            raise SourceError(f"DF40 root not found: {root}")
        json_files = find_json_files(str(root))
        if not json_files:
            raise SourceError(f"no dataset_json folder found under {root}")
        top_dirs = {n.lower(): str(root / n) for n in os.listdir(root) if (root / n).is_dir()}
        real_dir = top_dirs.get(REAL_DIR_NAME)
        index_cache: dict[str, SuffixIndex] = {}

        def index_for(path: str | None) -> SuffixIndex | None:
            if path is None:
                return None
            if path not in index_cache:
                index_cache[path] = SuffixIndex(path)
            return index_cache[path]

        records: list[FrameRecord] = []
        seen_paths: set[str] = set()
        per_method: dict[str, dict[str, Any]] = {}
        inputs: list[dict[str, str]] = []
        for category, method in self._methods():
            json_path = method_json(json_files, method)
            alias = JSON_ALIASES.get(method.lower(), "").lower()
            method_dir = top_dirs.get(method.lower()) or top_dirs.get(alias)
            stats: dict[str, Any] = {
                "category": category,
                "json": os.path.basename(json_path) if json_path else None,
                "real_videos": 0, "fake_videos": 0, "real_frames": 0, "fake_frames": 0,
                "missing_frames": 0, "empty_frames": 0, "real_group": None,
            }
            per_method[method] = stats
            if json_path is None or method_dir is None:
                stats["status"] = "no json" if json_path is None else "no folder"
                continue
            inputs.append(file_input(json_path, paths))
            data = read_json(json_path)
            top = data[next(iter(data))] if isinstance(data, dict) and data else {}
            method_records: list[dict[str, Any]] = []
            real_group: str | None = None
            for class_key, class_node in top.items():
                is_real = class_key.lower().endswith("_real")
                split_node = class_node.get("test") if isinstance(class_node, dict) else None
                if not isinstance(split_node, dict):
                    continue
                for video_id, record in split_node.items():
                    if not isinstance(record, dict) or not isinstance(record.get("frames"), list):
                        continue
                    frames = list(record["frames"])
                    if not frames:
                        continue
                    limit = params.max_frames_per_video
                    if limit and len(frames) > limit:
                        keep = sorted({int(round(float(i))) for i in np.linspace(0, len(frames) - 1, num=limit)})
                        frames = [frames[i] for i in keep]
                    stats["real_videos" if is_real else "fake_videos"] += 1
                    for frame_index, rel in enumerate(frames):
                        parts = [p for p in str(rel).replace("\\", "/").split("/") if p and p != "."]
                        lowered = [p.lower() for p in parts]
                        if "faceforensics++" in lowered:
                            group = "ffpp"
                            rel_parts = parts[lowered.index("faceforensics++"):]
                            index = index_for(real_dir)
                            path = index.resolve(rel_parts) if index else None
                            vid_key = f"ffpp_real/{video_id}"
                        else:
                            group = method
                            start = lowered.index("df40") + 2 if "df40" in lowered else 1
                            rel_parts = parts[start:]
                            path = index_for(method_dir).resolve(rel_parts)  # type: ignore[union-attr]
                            vid_key = f"{method}_real/{video_id}" if is_real else f"{method}/{video_id}"
                        if is_real:
                            real_group = group
                        if path is None:
                            stats["missing_frames"] += 1
                            continue
                        if os.path.getsize(path) == 0:
                            stats["empty_frames"] += 1
                            continue
                        stats["real_frames" if is_real else "fake_frames"] += 1
                        if is_real and path in seen_paths:
                            continue
                        seen_paths.add(path)
                        method_records.append(
                            {"path": path, "label": 0 if is_real else 1, "vid": vid_key, "frame": frame_index, "group": group}
                        )
            stats["real_group"] = real_group
            stats["status"] = "ok" if stats["fake_frames"] > 0 and stats["real_frames"] > 0 else "missing frames"
            for entry in method_records:
                is_fake = entry["label"] == 1
                face_path = rel_to_root(entry["path"], root)
                records.append(
                    FrameRecord(
                        dataset="df40",
                        label=entry["label"],
                        manipulation=method if is_fake else "real",
                        compression="raw",
                        video_id=entry["vid"],
                        frame_index=entry["frame"],
                        face_idx=0,
                        face_root="df40",
                        face_path=face_path,
                        split="test",
                        real_group=(real_group or "") if is_fake else entry["group"],
                        category=category if is_fake else None,
                    )
                )
        if not records:
            raise SourceError("DF40: no readable frames for any method")
        methods_ok = sorted(m for m, s in per_method.items() if s["status"] == "ok")
        header = build_header(
            self.name,
            self.manifest_name,
            params,
            inputs,
            records,
            methods_used=methods_ok,
            methods_missing={m: s["status"] for m, s in per_method.items() if s["status"] != "ok"},
            per_method=per_method,
        )
        return records, header
