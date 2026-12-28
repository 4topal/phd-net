"""Named selections over manifests (the dataset catalog).

An entry is an ordered list of parts. A part reads one source manifest (``<manifests>/<name>.json``)
and keeps the records that pass its filters; parts are concatenated in order and optionally
deduplicated. Filter semantics replicate ``phdnet.training.dataset._filter_items_common`` /
``_dedupe_items``: compression and manipulation are compared case-insensitively, ``manipulations``
restricts fakes only, ``exclude_manipulations`` applies to every record.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

from phdnet.config.schema import StrictModel, validate_config
from phdnet.data.schema import FrameRecord, read_manifest
from phdnet.paths import ProjectPaths

FILTER_KEYS = ("split", "compressions", "manipulations", "exclude_manipulations", "labels")


class CatalogError(ValueError):
    """Unknown catalog entry, bad override or a selection that came out wrong."""


class PartFilters(StrictModel):
    split: str | None = None
    compressions: tuple[str, ...] | None = None
    manipulations: tuple[str, ...] | None = None
    exclude_manipulations: tuple[str, ...] | None = None
    labels: tuple[int, ...] | None = None


class CatalogPart(PartFilters):
    manifest: str


class CatalogEntry(StrictModel):
    parts: tuple[CatalogPart, ...]
    dedupe: bool = False
    description: str = ""


class CatalogFile(StrictModel):
    entries: dict[str, CatalogEntry]


def _lower(values: Iterable[str]) -> set[str]:
    return {str(v).strip().lower() for v in values}


def filter_records(records: Iterable[FrameRecord], f: PartFilters) -> list[FrameRecord]:
    comp_set = None if f.compressions is None else _lower(f.compressions)
    man_set = None if f.manipulations is None else _lower(f.manipulations)
    excl_set = set() if f.exclude_manipulations is None else _lower(f.exclude_manipulations)
    label_set = None if f.labels is None else set(f.labels)
    out = []
    for r in records:
        if f.split is not None and r.split != f.split:
            continue
        if label_set is not None and r.label not in label_set:
            continue
        if comp_set is not None and r.compression.strip().lower() not in comp_set:
            continue
        man = r.manipulation.strip().lower()
        if excl_set and man in excl_set:
            continue
        if r.label == 1 and man_set is not None and man not in man_set:
            continue
        out.append(r)
    return out


def dedupe_records(records: Iterable[FrameRecord]) -> list[FrameRecord]:
    """First occurrence of each (face file, label, manipulation)."""
    seen: set[tuple[str, str, int, str]] = set()
    out = []
    for r in records:
        key = (r.face_root, r.face_path, r.label, r.manipulation)
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


class Catalog:
    def __init__(self, entries: dict[str, CatalogEntry], paths: ProjectPaths) -> None:
        self._entries = entries
        self._paths = paths
        self._manifests: dict[str, list[FrameRecord]] = {}

    @classmethod
    def from_yaml(cls, path: str | Path, paths: ProjectPaths) -> Catalog:
        with open(path, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
        return cls(validate_config(CatalogFile, raw or {}).entries, paths)

    def names(self) -> list[str]:
        return list(self._entries)

    def entry(self, name: str) -> CatalogEntry:
        try:
            return self._entries[name]
        except KeyError:
            raise CatalogError(f"unknown catalog entry {name!r}; available: {', '.join(self._entries)}") from None

    def _manifest_records(self, manifest: str) -> list[FrameRecord]:
        if manifest not in self._manifests:
            file = self._paths.manifests / f"{manifest}.json"
            if not file.is_file():
                raise CatalogError(f"manifest {manifest!r} not built: {file} (run `phdnet build-manifest`)")
            self._manifests[manifest] = read_manifest(file)[0]
        return self._manifests[manifest]

    def records(self, name: str, **filter_overrides: Any) -> list[FrameRecord]:
        """Records of one entry. ``filter_overrides`` (see FILTER_KEYS) replace that filter in every part."""
        unknown = set(filter_overrides) - set(FILTER_KEYS)
        if unknown:
            raise CatalogError(f"unknown filter override(s) {sorted(unknown)}; allowed: {list(FILTER_KEYS)}")
        entry = self.entry(name)
        out: list[FrameRecord] = []
        for part in entry.parts:
            merged = {**part.model_dump(exclude={"manifest"}), **filter_overrides}
            filters = validate_config(PartFilters, merged)
            out.extend(filter_records(self._manifest_records(part.manifest), filters))
        if entry.dedupe:
            out = dedupe_records(out)
        if not out:
            raise CatalogError(f"catalog entry {name!r} selected no records (overrides: {filter_overrides or 'none'})")
        return out
