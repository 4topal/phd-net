"""Base converter for the manifests written by our face extractor (``manifest_<name>_v3.json``).

Entries carry ``frame_path`` / ``mask_path`` relative to ``<processed>/<subdir>/faces`` and
``<processed>/<subdir>/masks``. The converter resolves them once and checks that the files exist.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from phdnet.data.schema import FrameRecord
from phdnet.data.sources.base import (
    SourceConverter,
    SourceError,
    SourceParams,
    build_header,
    clean_relative,
    file_input,
    read_json,
    require_files,
)
from phdnet.paths import ProjectPaths


class ExtractorSource(SourceConverter):
    """Subclasses set ``name`` (= processed subdir) and the per-source defaults."""

    default_compression: ClassVar[str] = "c23"
    # extractor manifest file stem; defaults to ``name`` (dfd_maskguided uses its own folder)
    subdir: ClassVar[str | None] = None

    @classmethod
    def _subdir(cls) -> str:
        return cls.subdir or cls.name

    @classmethod
    def manifest_candidates(cls, paths: ProjectPaths) -> list[Path]:
        file_name = f"manifest_{cls._subdir()}_v3.json"
        return [paths.processed / cls._subdir() / file_name, paths.processed / file_name]

    @classmethod
    def manifest_file(cls, paths: ProjectPaths) -> Path:
        for candidate in cls.manifest_candidates(paths):
            if candidate.is_file():
                return candidate
        raise SourceError(f"extractor manifest not found: {', '.join(str(c) for c in cls.manifest_candidates(paths))}")

    @classmethod
    def unavailable_reason(cls, paths: ProjectPaths) -> str | None:
        if any(c.is_file() for c in cls.manifest_candidates(paths)):
            return None
        return f"extractor manifest not found: {cls.manifest_candidates(paths)[-1]}"

    # --- hooks -------------------------------------------------------------------------------

    def select(self, payload: Mapping[str, Any], records: list[FrameRecord]) -> tuple[list[FrameRecord], dict[str, Any]]:
        """Source-specific selection after conversion (official id lists); returns extra header info."""
        return records, {}

    def split_for(self, entry: Mapping[str, Any], paths: ProjectPaths) -> str | None:
        value = entry.get("split")
        return str(value) if value else None

    def prepare(self, paths: ProjectPaths) -> list[dict[str, str]]:
        """Load source-specific inputs (e.g. the FF++ split); returns extra header inputs."""
        return []

    # --- conversion --------------------------------------------------------------------------

    def _record(self, entry: Mapping[str, Any], index: int, paths: ProjectPaths) -> FrameRecord:
        sub = self._subdir()
        for key in ("frame_path", "label", "manipulation", "video_id", "frame_index"):
            if entry.get(key) in (None, ""):
                raise SourceError(f"{self.name}: entry {index} has no {key!r}")
        label = entry["label"]
        if label not in (0, 1):
            raise SourceError(f"{self.name}: entry {index} has label {label!r}, expected 0 or 1")
        mask = entry.get("mask_path")
        mask_rel = f"{sub}/masks/{clean_relative(mask)}" if mask else None
        return FrameRecord(
            dataset=str(entry.get("dataset") or self.name),
            label=int(label),
            manipulation=str(entry["manipulation"]),
            compression=str(entry.get("compression") or self.default_compression),
            video_id=str(entry["video_id"]),
            frame_index=int(entry["frame_index"]),
            face_idx=int(entry.get("face_idx") or 0),
            face_root="processed",
            face_path=f"{sub}/faces/{clean_relative(entry['frame_path'])}",
            split=self.split_for(entry, paths),
            mask_root="processed" if mask_rel else None,
            mask_path=mask_rel,
            invert_mask_polarity=bool(entry.get("invert_mask_polarity")),
        )

    def convert(self, paths: ProjectPaths) -> tuple[list[FrameRecord], dict[str, Any]]:
        manifest = self.manifest_file(paths)
        extra_inputs = self.prepare(paths)
        payload = read_json(manifest)
        if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
            raise SourceError(f"{manifest}: expected an object with an 'entries' list")
        records = [self._record(entry, index, paths) for index, entry in enumerate(payload["entries"])]
        records, selection = self.select(payload, records)
        if not records:
            raise SourceError(f"{self.name}: no records after conversion ({manifest})")
        if self.params.check_files:
            require_files((str(paths.processed / r.face_path) for r in records), f"{self.name} face")
            require_files((str(paths.processed / r.mask_path) for r in records if r.mask_path), f"{self.name} mask")
        header = build_header(
            self.name,
            self.manifest_name,
            self.params,
            [file_input(manifest, paths), *extra_inputs],
            records,
            defaulted_compression=sum(1 for entry in payload["entries"] if not entry.get("compression")),
            **selection,
        )
        return records, header
