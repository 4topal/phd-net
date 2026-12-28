"""Reader for DeepfakeBench dataset JSONs (DFDC, DFDC-P): {top: {class: {split: {video: {frames}}}}}."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from phdnet.config.schema import StrictModel
from phdnet.data.schema import FrameRecord
from phdnet.data.sources.base import (
    SourceConverter,
    SourceError,
    SourceParams,
    build_header,
    file_input,
    missing_files,
    read_json,
    rel_to_root,
    root_of,
)
from phdnet.paths import ProjectPaths


class DeepfakeBenchParams(SourceParams):
    split: str = "test"
    max_frames_per_video: int = 32
    expected_videos: int | None = None  # sanity check of the number of videos in ``split``


class DeepfakeBenchSource(SourceConverter):
    """Frame paths are relative to the JSON's folder and use Windows separators.

    The same video id can appear under two classes (DFDCP_FakeA / DFDCP_FakeB point at different
    files), so ``video_id`` is ``<class>/<video>``. Frames listed in the JSON but absent on disk
    are skipped and counted (``missing_frames`` in the header), as the reference does.
    """

    json_name: ClassVar[str]
    top_key: ClassVar[str]
    class_defs: ClassVar[tuple[tuple[str, int, str], ...]]  # (class key, label, manipulation)
    params_model = DeepfakeBenchParams

    @classmethod
    def json_candidates(cls, paths: ProjectPaths) -> list[Path]:
        root = paths.dfdc
        # The reference order; its last candidate (<project>/datasets/dfdc) is dropped: it only ever hid a
        # misconfigured datasets root behind the project's own folder.
        return [root / cls.json_name, root.parent / cls.json_name, root / "dfdc" / cls.json_name]

    @classmethod
    def json_file(cls, paths: ProjectPaths) -> Path:
        for candidate in cls.json_candidates(paths):
            if candidate.is_file():
                return candidate
        raise SourceError(f"{cls.json_name} not found: {', '.join(str(c) for c in cls.json_candidates(paths))}")

    @classmethod
    def unavailable_reason(cls, paths: ProjectPaths) -> str | None:
        if any(c.is_file() for c in cls.json_candidates(paths)):
            return None
        return f"{cls.json_name} not found under {paths.dfdc}"

    def convert(self, paths: ProjectPaths) -> tuple[list[FrameRecord], dict[str, Any]]:
        params: DeepfakeBenchParams = self.params  # type: ignore[assignment]
        json_path = self.json_file(paths)
        data = read_json(json_path)
        if not isinstance(data, dict) or not isinstance(data.get(self.top_key), dict):
            raise SourceError(f"{json_path}: top-level key {self.top_key!r} not found")
        top = data[self.top_key]
        base = os.path.dirname(os.path.normpath(json_path))
        root_key, root = root_of(base, paths)
        records: list[FrameRecord] = []
        videos_per_class: dict[str, int] = {}
        missing_frames = 0
        # Frames are checked one folder listing at a time, in the order they are visited.
        for class_key, label, manipulation in self.class_defs:
            class_node = top.get(class_key)
            if not isinstance(class_node, dict):
                raise SourceError(f"{json_path}: class {class_key!r} not found under {self.top_key!r}")
            split_node = class_node.get(params.split)
            if not isinstance(split_node, dict):
                raise SourceError(f"{json_path}: split {params.split!r} not found for {class_key!r}")
            count = 0
            for video_id, record in split_node.items():
                if not isinstance(record, dict) or not isinstance(record.get("frames"), list):
                    continue
                count += 1
                frames = list(record["frames"])
                limit = params.max_frames_per_video
                if limit and len(frames) > limit:
                    keep = sorted({int(round(float(i))) for i in np.linspace(0, len(frames) - 1, num=limit)})
                    frames = [frames[i] for i in keep]
                existing = self._existing(base, frames)
                for frame_index, (rel, path) in enumerate(zip(frames, existing)):
                    if path is None:
                        missing_frames += 1
                        continue
                    records.append(
                        FrameRecord(
                            dataset=self.name,
                            label=label,
                            manipulation=manipulation,
                            compression="raw",
                            video_id=f"{class_key}/{video_id}",
                            frame_index=frame_index,
                            face_idx=0,
                            face_root=root_key,
                            face_path=rel_to_root(path, root),
                            split=params.split,
                        )
                    )
            videos_per_class[class_key] = count
        n_videos = sum(videos_per_class.values())
        if not records:
            raise SourceError(f"{json_path}: no readable frames for split {params.split!r}")
        if params.expected_videos is not None and n_videos != params.expected_videos:
            raise SourceError(f"{json_path}: {n_videos} videos in split {params.split!r}, expected {params.expected_videos}")
        header = build_header(
            self.name,
            self.manifest_name,
            params,
            [file_input(json_path, paths)],
            records,
            num_videos=n_videos,
            videos_per_class=videos_per_class,
            missing_frames=missing_frames,
        )
        return records, header

    @staticmethod
    def _existing(base: str, frames: list[Any]) -> list[str | None]:
        """Normalised frame paths, None where the file is absent."""
        paths = []
        for rel in frames:
            parts = [part for part in str(rel).replace("\\", "/").split("/") if part]
            paths.append(os.path.normpath(os.path.join(base, *parts)))
        gone = set(missing_files(paths))
        return [None if path in gone else path for path in paths]
