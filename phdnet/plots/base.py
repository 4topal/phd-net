"""The figure registry and the readers of the result files the figures use."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from matplotlib.figure import Figure

from phdnet.config import StrictModel
from phdnet.eval.evaluate import METRICS_FILE
from phdnet.eval.predictions import PredictionError, Predictions, load_predictions
from phdnet.plots.style import FigureError, Styles
from phdnet.registry import Registry


class FigureSpec(StrictModel):
    """Settings of one figure; subclasses add their inputs and ``draw``."""

    kind: str
    name: str

    def draw(self, styles: Styles) -> Figure:
        raise NotImplementedError


FIGURES: Registry[type[FigureSpec]] = Registry("figure")


def read_json(path: str | Path, filename: str) -> dict[str, Any]:
    """``path`` is the file itself or the folder that directly holds ``filename``."""
    file = Path(path)
    if file.is_dir():
        file = file / filename
    if not file.is_file():
        raise FigureError(f"missing input: {file}")
    return json.loads(file.read_text(encoding="utf-8"))


def read_metrics(path: str | Path) -> dict[str, Any]:
    return read_json(path, METRICS_FILE)


def read_predictions(path: str | Path) -> Predictions:
    try:
        return load_predictions(path)
    except (FileNotFoundError, PredictionError) as exc:
        raise FigureError(f"missing or invalid predictions: {exc}") from exc


def pick(data: Any, path: str, source: str) -> Any:
    """Value at a key path written with slashes (metric names contain dots); it must exist and be defined."""
    node = data
    for key in path.split("/"):
        if not isinstance(node, dict) or key not in node:
            raise FigureError(f"{source} has no {path!r}")
        node = node[key]
    if node is None or (isinstance(node, list) and not node):
        raise FigureError(f"{source}: {path!r} is undefined")
    return node
