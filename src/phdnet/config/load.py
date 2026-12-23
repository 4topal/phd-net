from __future__ import annotations

import copy
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"config {path} must contain a mapping at top level, got {type(data).__name__}")
    return data


def merge_dicts(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    """Dicts merge recursively; lists and scalars (including None) replace."""
    result = copy.deepcopy(base)
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_dicts(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load_with_extends(path: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
    path = path.resolve()
    if path in stack:
        chain = " -> ".join(str(p) for p in (*stack, path))
        raise ValueError(f"cyclic 'extends': {chain}")
    data = _read_yaml(path)
    extends = data.pop("extends", None)
    if extends is None:
        parents: list[str] = []
    elif isinstance(extends, str):
        parents = [extends]
    elif isinstance(extends, list) and all(isinstance(item, str) for item in extends):
        parents = extends
    else:
        raise ValueError(f"'extends' in {path} must be a string or a list of strings, got {extends!r}")
    merged: dict[str, Any] = {}
    for parent in parents:
        merged = merge_dicts(merged, _load_with_extends(path.parent / parent, (*stack, path)))
    return merge_dicts(merged, data)


def apply_override(config: dict[str, Any], override: str) -> None:
    key, sep, raw = override.partition("=")
    key = key.strip()
    if not sep:
        raise ValueError(f"malformed override '{override}': expected 'a.b.c=value'")
    parts = key.split(".")
    if not key or any(not part for part in parts):
        raise ValueError(f"malformed override '{override}': empty key segment")
    value = yaml.safe_load(raw)
    node = config
    for part in parts[:-1]:
        child = node.get(part)
        if child is None:
            child = node[part] = {}
        elif not isinstance(child, dict):
            raise ValueError(f"override '{override}': '{part}' is not a mapping")
        node = child
    node[parts[-1]] = value


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> dict[str, Any]:
    config = _load_with_extends(Path(path), ())
    for override in overrides:
        apply_override(config, override)
    return config
