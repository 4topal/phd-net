"""How an undefined metric is reported: NaN plus the reason, next to the value."""

from __future__ import annotations

from typing import Any

NAN = float("nan")


def undefined(result: dict[str, Any], reason: str, *keys: str) -> None:
    """Set ``result[key]`` to NaN and record why."""
    reasons = result.setdefault("reasons", {})
    for key in keys:
        result[key] = NAN
        reasons[key] = reason
