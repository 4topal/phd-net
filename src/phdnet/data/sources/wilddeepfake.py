"""WildDeepfake test split (real_test / fake_test image sequences)."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from phdnet.data.schema import FrameRecord
from phdnet.data.sources.base import (
    SOURCES,
    SourceConverter,
    SourceError,
    SourceParams,
    build_header,
    is_image,
    natural_key,
    rel_to_root,
)
from phdnet.paths import ProjectPaths
from phdnet.utils.listing import walk_tree


class WildDeepfakeParams(SourceParams):
    frames_per_sequence: int = 16


def find_sequences(base_dir: str) -> list[tuple[str, list[str]]]:
    """(folder, naturally sorted image paths) for every folder that holds images, in the reference order."""
    if not base_dir or not os.path.isdir(base_dir):
        return []
    sequences = []
    for dirpath, _dirnames, filenames in walk_tree(base_dir):
        images = [name for name in filenames if is_image(name)]
        if images:
            full = sorted((os.path.normpath(os.path.join(dirpath, name)) for name in images), key=natural_key)
            sequences.append((dirpath, full))
    sequences.sort(key=lambda pair: natural_key(pair[0]))
    return sequences


@SOURCES.register("wilddeepfake")
class WildDeepfakeSource(SourceConverter):
    name = "wilddeepfake"
    params_model = WildDeepfakeParams

    @property
    def manifest_name(self) -> str:
        return f"wilddeepfake_{self.params.frames_per_sequence}f"  # type: ignore[attr-defined]

    @classmethod
    def unavailable_reason(cls, paths: ProjectPaths) -> str | None:
        if (paths.wilddeepfake / "real_test").is_dir() or (paths.wilddeepfake / "fake_test").is_dir():
            return None
        return f"real_test / fake_test not found under {paths.wilddeepfake}"

    def convert(self, paths: ProjectPaths) -> tuple[list[FrameRecord], dict[str, Any]]:
        params: WildDeepfakeParams = self.params  # type: ignore[assignment]
        root = paths.wilddeepfake
        limit = params.frames_per_sequence
        records: list[FrameRecord] = []
        sequences_seen = 0
        for sub, label, manipulation in (("real_test", 0, "real"), ("fake_test", 1, "fake")):
            for seq_dir, frames in find_sequences(str(root / sub)):
                sequences_seen += 1
                count = len(frames)
                if limit > 0 and count > limit:
                    sampled = sorted({int(round(float(i))) for i in np.linspace(0, count - 1, num=limit)})
                else:
                    sampled = list(range(count))
                seq_id = os.path.relpath(seq_dir, root).replace(os.sep, "/")
                for index in sampled:
                    records.append(
                        FrameRecord(
                            dataset="wilddeepfake",
                            label=label,
                            manipulation=manipulation,
                            compression="raw",
                            video_id=seq_id,
                            frame_index=index,
                            face_idx=0,
                            face_root="wilddeepfake",
                            face_path=rel_to_root(frames[index], root),
                            split="test",
                        )
                    )
        if not records:
            raise SourceError(f"no WildDeepfake sequences found under {root}")
        header = build_header(self.name, self.manifest_name, params, [], records, num_sequences=sequences_seen)
        return records, header
