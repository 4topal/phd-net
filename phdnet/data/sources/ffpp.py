"""FaceForensics++ (c23/c40, reals + Deepfakes/Face2Face/FaceSwap/NeuralTextures/...)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from phdnet.data.sources.base import SOURCES, SourceError, SourceParams, file_input
from phdnet.data.sources.extractor import ExtractorSource
from phdnet.data.splits import FfppSplits
from phdnet.paths import ProjectPaths


@SOURCES.register("ffpp")
class FfppSource(ExtractorSource):
    """The split of every record comes from the official FF++ split, not from the manifest."""

    name = "ffpp"
    params_model = SourceParams
    default_compression = "c23"

    def __init__(self, params: SourceParams | None = None) -> None:
        super().__init__(params)
        self._splits: FfppSplits | None = None

    def prepare(self, paths: ProjectPaths) -> list[dict[str, str]]:
        self._splits = FfppSplits.from_paths(paths)
        return [file_input(self._splits.origin, paths)]

    def split_for(self, entry: Mapping[str, Any], paths: ProjectPaths) -> str | None:
        if self._splits is None:
            raise SourceError("ffpp: split definition not loaded")
        return self._splits.split_of(str(entry.get("video_id", "")))

    def select(self, payload, records):
        if self._splits is None:
            raise SourceError("ffpp: split definition not loaded")
        counts: dict[str, int] = {}
        for record in records:
            key = record.split or "none"
            counts[key] = counts.get(key, 0) + 1
        return records, {"split_hash": self._splits.split_hash, "records_per_split": counts}
