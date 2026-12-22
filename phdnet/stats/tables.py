"""Cells and files of the statistics tables (written with the report step's renderers)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from phdnet.eval.report import FORMATS, Table


def number(value: float | None) -> float | None:
    """NaN becomes None, which the table writer prints as the missing mark."""
    return None if value is None or not math.isfinite(value) else float(value)


def p_cell(value: float | None) -> str | None:
    """p-values would read as 0.0000 with the writer's four decimals."""
    if number(value) is None:
        return None
    return "<0.0001" if value < 1e-4 else f"{value:.4f}"


def mark(adjusted_p: float | None) -> str | None:
    if number(adjusted_p) is None:
        return None
    for threshold, stars in ((0.001, "***"), (0.01, "**"), (0.05, "*")):
        if adjusted_p < threshold:
            return stars
    return "ns"


def write_tables(tables: Sequence[Table], out: str | Path) -> list[Path]:
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for table in tables:
        for suffix, render in FORMATS.items():
            path = target / f"{table.name}.{suffix}"
            path.write_text(render(table), encoding="utf-8", newline="\n")
            written.append(path)
    return written
