"""Frame record and manifest v2: the one data contract shared by every phdnet data module.

A record is one face crop. Its files are stored as (root, relative POSIX path); ``root`` names a
field of :class:`phdnet.paths.ProjectPaths`, so the same manifest resolves on the host
(``D:/phd-net/...``) and in the container (``/workspace/...``, ``/datasets/...``). Paths are
resolved once by the converter that writes the manifest; readers never guess locations.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from phdnet.paths import ProjectPaths

SCHEMA_VERSION = 2
ROOT_KEYS = tuple(f.name for f in fields(ProjectPaths))

# Legacy (src_v3) item keys that map onto FrameRecord fields; anything else goes to ``extra``.
_LEGACY_CORE_KEYS = {
    "rgb_path", "mask_path", "label", "manipulation", "compression", "video_id",
    "frame_index", "face_idx", "dataset", "invert_mask_polarity", "real_group", "df40_category",
}


class ManifestError(ValueError):
    """A manifest or record violates the v2 contract."""


@dataclass(frozen=True)
class FrameRecord:
    dataset: str
    label: int
    manipulation: str
    compression: str
    video_id: str
    frame_index: int
    face_idx: int
    face_root: str
    face_path: str
    split: str | None = None
    mask_root: str | None = None
    mask_path: str | None = None
    invert_mask_polarity: bool = False
    real_group: str | None = None
    category: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.label not in (0, 1):
            raise ManifestError(f"label must be 0 or 1, got {self.label!r} ({self.face_path})")
        if self.face_root not in ROOT_KEYS:
            raise ManifestError(f"unknown face_root {self.face_root!r}; expected one of {ROOT_KEYS}")
        if (self.mask_root is None) != (self.mask_path is None):
            raise ManifestError(f"mask_root and mask_path must both be set or both be None ({self.face_path})")
        if self.mask_root is not None and self.mask_root not in ROOT_KEYS:
            raise ManifestError(f"unknown mask_root {self.mask_root!r}; expected one of {ROOT_KEYS}")
        for name in ("face_path", "mask_path"):
            value = getattr(self, name)
            if value is not None and (PurePosixPath(value).is_absolute() or "\\" in value or value.startswith("..")):
                raise ManifestError(f"{name} must be a relative POSIX path, got {value!r}")

    @property
    def video_key(self) -> str:
        """Video identity for aggregation: one video per (dataset, manipulation, compression, id)."""
        return f"{self.dataset}/{self.manipulation}/{self.compression}/{self.video_id}"

    @property
    def has_mask(self) -> bool:
        return self.mask_path is not None

    def face_file(self, paths: ProjectPaths) -> Path:
        return getattr(paths, self.face_root) / self.face_path

    def mask_file(self, paths: ProjectPaths) -> Path | None:
        if self.mask_root is None or self.mask_path is None:
            return None
        return getattr(paths, self.mask_root) / self.mask_path

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["extra"] = dict(self.extra)
        return data

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> FrameRecord:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ManifestError(f"unknown record fields {sorted(unknown)}")
        return cls(**{**data, "extra": dict(data.get("extra") or {})})


def split_root(path: str | Path, paths: ProjectPaths) -> tuple[str, str]:
    """Express an absolute path as (root key, relative POSIX path), using the deepest matching root.

    Raises ManifestError if no ProjectPaths root contains it.
    """
    target = Path(path)
    best: tuple[str, str] | None = None
    best_depth = -1
    for key in ROOT_KEYS:
        root = getattr(paths, key)
        try:
            rel = target.relative_to(root)
        except ValueError:
            continue
        depth = len(root.parts)
        if depth > best_depth:
            best, best_depth = (key, rel.as_posix()), depth
    if best is None:
        raise ManifestError(f"{path} is not under any project root {paths.to_dict()}")
    return best


def record_from_legacy_item(item: Mapping[str, Any], paths: ProjectPaths, split: str | None = None) -> FrameRecord:
    """Build a FrameRecord from a src_v3 item dict (used by converters and equivalence tests).

    src_v3 items carry absolute ``rgb_path`` and ``mask_path`` ('' when absent).
    """
    face_root, face_path = split_root(item["rgb_path"], paths)
    mask_value = str(item.get("mask_path") or "")
    mask_root = mask_path = None
    if mask_value:
        mask_root, mask_path = split_root(mask_value, paths)
    category = item.get("df40_category")
    return FrameRecord(
        dataset=str(item.get("dataset", "")),
        label=int(item["label"]),
        manipulation=str(item.get("manipulation", "")),
        compression=str(item.get("compression", "")),
        video_id=str(item.get("video_id", "")),
        frame_index=int(item.get("frame_index", 0)),
        face_idx=int(item.get("face_idx", 0)),
        face_root=face_root,
        face_path=face_path,
        split=split,
        mask_root=mask_root,
        mask_path=mask_path,
        invert_mask_polarity=bool(item.get("invert_mask_polarity", False)),
        real_group=(str(item["real_group"]) if item.get("real_group") is not None else None),
        category=(str(category) if category else None),
        extra={k: v for k, v in item.items() if k not in _LEGACY_CORE_KEYS},
    )


def write_manifest(path: str | Path, records: Iterable[FrameRecord], source: Mapping[str, Any]) -> Path:
    """Write a v2 manifest. ``source`` describes the converter and its inputs (with sha256)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": dict(source),
        "records": [record.to_json() for record in records],
    }
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    tmp.replace(out)
    return out


def read_manifest(path: str | Path) -> tuple[list[FrameRecord], dict[str, Any]]:
    """Read a v2 manifest; returns (records in file order, header without records)."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"manifest not found: {src}")
    with open(src, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise ManifestError(f"{src}: expected schema_version {SCHEMA_VERSION}, got {payload.get('schema_version') if isinstance(payload, dict) else type(payload).__name__}")
    records = [FrameRecord.from_json(entry) for entry in payload["records"]]
    header = {key: value for key, value in payload.items() if key != "records"}
    return records, header
