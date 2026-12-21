"""Shared pieces of the source converters: registry, errors, file checks, header, id matching."""

from __future__ import annotations

import json
import os
import posixpath
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar

from phdnet.config.schema import StrictModel
from phdnet.data.schema import FrameRecord, split_root
from phdnet.paths import ProjectPaths
from phdnet.registry import Registry
from phdnet.utils.hashing import sha256_file

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
_EXAMPLES = 5


class SourceError(RuntimeError):
    """A source's input is missing or inconsistent. Converters never continue past this."""


class SourceParams(StrictModel):
    """Params every converter accepts."""

    check_files: bool = True


class SourceConverter:
    """Base of all converters: ``convert(paths)`` returns records and the manifest ``source`` header."""

    name: ClassVar[str]
    params_model: ClassVar[type[SourceParams]] = SourceParams

    def __init__(self, params: SourceParams | None = None) -> None:
        self.params = params if params is not None else self.params_model()

    @property
    def manifest_name(self) -> str:
        """File stem under ``paths.manifests``; parametrised sources override it."""
        return self.name

    @classmethod
    def unavailable_reason(cls, paths: ProjectPaths) -> str | None:
        """None if the input exists, else why it does not (``--all`` skips such sources, loudly)."""
        raise NotImplementedError

    def convert(self, paths: ProjectPaths) -> tuple[list[FrameRecord], dict[str, Any]]:
        raise NotImplementedError


SOURCES: Registry[type[SourceConverter]] = Registry("source")


def is_image(name: str) -> bool:
    return str(name).lower().endswith(IMAGE_EXTS)


def natural_key(value: str) -> tuple[Any, ...]:
    """Sort key of src_v3 ``_natural_key``: basename, digit runs compared as integers."""
    base = os.path.basename(str(value)).lower()
    parts: list[tuple[int, Any]] = []
    digits = ""
    for ch in base:
        if ch.isdigit():
            digits += ch
        else:
            if digits:
                parts.append((1, int(digits)))
                digits = ""
            parts.append((0, ch))
    if digits:
        parts.append((1, int(digits)))
    return tuple(parts)


def list_images(directory: str) -> list[str]:
    """Image files directly inside ``directory``, normalised and naturally sorted."""
    if not directory or not os.path.isdir(directory):
        return []
    files = []
    for name in os.listdir(directory):
        full = os.path.join(directory, name)
        if os.path.isfile(full) and is_image(name):
            files.append(os.path.normpath(full))
    files.sort(key=natural_key)
    return files


def id_variants(value: Any) -> set[str]:
    """Spellings of a video id/path used to match official lists (src_v3 ``_id_variants``)."""
    text = str(value if value is not None else "").replace("\\", "/").strip()
    if not text:
        return set()
    variants = {text, text.lower()}
    stem = os.path.splitext(text)[0]
    variants.update((stem, stem.lower()))
    base = os.path.basename(text)
    variants.update((base, base.lower()))
    base_stem = os.path.splitext(base)[0]
    variants.update((base_stem, base_stem.lower()))
    variants.discard("")
    return variants


def id_set(values: Iterable[Any]) -> set[str]:
    out: set[str] = set()
    for value in values:
        if isinstance(value, dict):
            value = next((value[k] for k in ("video_id", "video", "id", "name", "path", "video_path") if value.get(k) not in (None, "")), "")
        out |= id_variants(value)
    return out


def find_listed(container: Mapping[str, Any], keys: Sequence[str]) -> list[Any] | None:
    """First list-valued entry among ``keys`` (case-insensitive) in the manifest top level or metadata."""
    wanted = {k.lower() for k in keys}
    for scope in (container, container.get("metadata") if isinstance(container.get("metadata"), dict) else {}):
        for key, value in scope.items():
            if str(key).lower() in wanted and isinstance(value, (list, tuple, set)):
                return list(value)
    return None


def missing_files(files: Iterable[str]) -> list[str]:
    """Files that do not exist, checked through one directory listing per folder."""
    listings: dict[str, frozenset[str] | None] = {}
    missing = []
    for file in files:
        parent, name = os.path.split(file)
        if parent not in listings:
            try:
                listings[parent] = frozenset(os.listdir(parent))
            except OSError:
                listings[parent] = None
        listing = listings[parent]
        if listing is None or name not in listing:
            missing.append(file)
    return missing


def require_files(files: Iterable[str], what: str) -> None:
    missing = missing_files(files)
    if missing:
        examples = "; ".join(missing[:_EXAMPLES])
        raise SourceError(f"{len(missing)} referenced {what} file(s) do not exist; first: {examples}")


def rel_to_root(path: str | Path, root: Path) -> str:
    """Path relative to ``root`` as POSIX; raises SourceError if it is not below ``root``."""
    try:
        return Path(path).relative_to(root).as_posix()
    except ValueError as exc:
        raise SourceError(f"{path} is not under {root}") from exc


def root_of(directory: str | Path, paths: ProjectPaths) -> tuple[str, Path]:
    """(root key, root path) of the deepest ProjectPaths root containing ``directory``."""
    key, _ = split_root(directory, paths)
    return key, Path(getattr(paths, key))


def clean_relative(value: str) -> str:
    """Normalise a manifest-relative path; reject anything that escapes its folder."""
    cleaned = posixpath.normpath(str(value).replace("\\", "/"))
    if cleaned.startswith("..") or posixpath.isabs(cleaned):
        raise SourceError(f"manifest path escapes its folder: {value!r}")
    return cleaned


def file_input(path: str | Path, paths: ProjectPaths) -> dict[str, str]:
    """Header entry for one input file: project root key, relative path and sha256."""
    key, rel = split_root(path, paths)
    return {"root": key, "path": rel, "sha256": sha256_file(path)}


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def build_header(
    name: str,
    manifest_name: str,
    params: SourceParams,
    inputs: Sequence[Mapping[str, str]],
    records: Sequence[FrameRecord],
    **extra: Any,
) -> dict[str, Any]:
    header: dict[str, Any] = {
        "converter": name,
        "manifest_name": manifest_name,
        "params": params.model_dump(mode="json"),
        "inputs": [dict(item) for item in inputs],
        "num_records": len(records),
        "num_real": sum(1 for r in records if r.label == 0),
        "num_fake": sum(1 for r in records if r.label == 1),
    }
    header.update(extra)
    return header
