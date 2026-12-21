"""Run converters and write manifests under ``paths.manifests``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from phdnet.config.schema import validate_config
from phdnet.data.schema import write_manifest
from phdnet.data.sources import SOURCES
from phdnet.data.sources.base import SourceConverter, SourceError
from phdnet.paths import ProjectPaths


@dataclass(frozen=True)
class BuildResult:
    source: str
    manifest: Path | None
    num_records: int
    num_real: int
    num_fake: int
    skipped_reason: str | None = None


def parse_overrides(items: Sequence[str]) -> dict[str, dict[str, Any]]:
    """``wilddeepfake.frames_per_sequence=16`` -> {"wilddeepfake": {"frames_per_sequence": 16}}."""
    out: dict[str, dict[str, Any]] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        source, dot, param = key.partition(".")
        if not sep or not dot or not source or not param:
            raise SourceError(f"override must look like <source>.<param>=<value>, got {item!r}")
        if source not in SOURCES:
            raise SourceError(f"override for unknown source {source!r}; available: {', '.join(SOURCES.names())}")
        out.setdefault(source, {})[param] = yaml.safe_load(raw)
    return out


def make_converter(name: str, params: Mapping[str, Any] | None = None) -> SourceConverter:
    cls = SOURCES.get(name)
    return cls(validate_config(cls.params_model, dict(params or {})))


def build_manifests(
    names: Sequence[str],
    paths: ProjectPaths,
    overrides: Mapping[str, Mapping[str, Any]] | None = None,
    skip_unavailable: bool = False,
) -> list[BuildResult]:
    """Convert each named source and write ``<manifests>/<manifest_name>.json``.

    With ``skip_unavailable`` a source whose input is absent is reported as skipped (``--all``);
    otherwise that is an error.
    """
    overrides = overrides or {}
    results: list[BuildResult] = []
    for name in names:
        cls = SOURCES.get(name)
        reason = cls.unavailable_reason(paths)
        if reason is not None:
            if not skip_unavailable:
                raise SourceError(f"{name}: {reason}")
            results.append(BuildResult(name, None, 0, 0, 0, skipped_reason=reason))
            continue
        converter = make_converter(name, overrides.get(name))
        records, header = converter.convert(paths)
        target = paths.manifests / f"{converter.manifest_name}.json"
        write_manifest(target, records, header)
        results.append(BuildResult(name, target, header["num_records"], header["num_real"], header["num_fake"]))
    return results
