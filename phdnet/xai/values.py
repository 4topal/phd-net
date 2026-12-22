"""Values of an analysis: numbers, or an explicit reason why there is none.

An undefined value is never replaced by 0: it is written as null next to its reason and it does not
enter any mean.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

ALL_FAKES = "all_fakes"


@dataclass(frozen=True)
class Undefined:
    reason: str


def to_json(value: Any, prefix: str = "") -> tuple[Any, dict[str, str]]:
    """``(plain data, {dotted key: reason})``; undefined and non-finite values become None."""
    reasons: dict[str, str] = {}

    def walk(item: Any, key: str) -> Any:
        if isinstance(item, Undefined):
            reasons[key] = item.reason
            return None
        if isinstance(item, Mapping):
            return {str(k): walk(v, f"{key}.{k}" if key else str(k)) for k, v in item.items()}
        if isinstance(item, np.ndarray):
            item = item.tolist()
        if isinstance(item, (list, tuple)):
            return [walk(v, f"{key}[{i}]") for i, v in enumerate(item)]
        if isinstance(item, np.generic):
            item = item.item()
        if isinstance(item, float) and not math.isfinite(item):
            reasons[key] = "not a finite number"
            return None
        return item

    return walk(value, prefix), reasons


def scalar_items(value: Mapping[str, Any], prefix: str = "") -> Iterator[tuple[str, float | None]]:
    """Dotted numeric leaves of :func:`to_json` output; curves and texts are not aggregated."""
    for name, item in value.items():
        key = f"{prefix}.{name}" if prefix else name
        if isinstance(item, Mapping):
            yield from scalar_items(item, key)
        elif item is None or (isinstance(item, (int, float)) and not isinstance(item, bool)):
            yield key, None if item is None else float(item)


def summarise(values: Sequence[float | None]) -> dict[str, Any]:
    defined = [v for v in values if v is not None]
    return {
        "n": len(defined),
        "n_undefined": len(values) - len(defined),
        "mean": float(np.mean(defined)) if defined else None,
        "std": float(np.std(defined, ddof=1)) if len(defined) > 1 else None,
    }


def aggregate(samples: Sequence[tuple[str, int, Mapping[str, Any]]], groups: Sequence[str]) -> dict[str, Any]:
    """Per group and over all fakes; ``samples`` are ``(group, label, plain results)``.

    Real and manipulated faces are never averaged together: the same number means different
    things for them.
    """
    flat = [(group, label, dict(scalar_items(results))) for group, label, results in samples]
    keys = list(dict.fromkeys(key for _, _, items in flat for key in items))
    members = {name: [items for group, _, items in flat if group == name] for name in groups}
    members[ALL_FAKES] = [items for _, label, items in flat if label == 1]
    return {
        name: {key: summarise([items[key] for items in rows if key in items]) for key in keys}
        for name, rows in members.items()
        if rows
    }
