"""Training curves and the evolution of the internal gates, from train_history.json of ``train_v3``."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from pydantic import Field

from phdnet.plots.base import FIGURES, FigureSpec, read_json
from phdnet.plots.style import GREY, SINGLE_COLUMN, FigureError, Styles, new_figure

HISTORY_FILE = "train_history.json"


def _value(entry: dict[str, Any], *path: Any) -> float:
    node: Any = entry
    for key in path:
        if isinstance(node, list):
            node = node[key]
        elif isinstance(node, dict):
            node = node.get(key)
        else:
            return math.nan
    return math.nan if node is None else float(node)


def _telemetry(name: str) -> Callable[[dict[str, Any]], float]:
    return lambda e: _value(e, "telemetry", name)


def _band(band: int) -> Callable[[dict[str, Any]], float]:
    """Mean of one DCT band scale over the colour channels."""

    def read(entry: dict[str, Any]) -> float:
        scales = entry.get("telemetry", {}).get("freq_band_scales")
        return math.nan if scales is None else float(np.mean([channel[band] for channel in scales]))

    return read


# (title, [(line label, line style, reader)]). Video AUC is what checkpoints are selected by. Histories
# of the reference computed it over 140 reals and 140 fakes, each fake averaging the four manipulations of a
# source pair (their "n_videos: 2" comes from a separate, unused call with shuffled arguments).
PANELS: tuple[tuple[str, tuple[tuple[str, str, Callable], ...]], ...] = (
    ("Training loss", (("", "-", lambda e: _value(e, "train_loss")),)),
    ("Val. video AUC", (("", "-", lambda e: _value(e, "val", "video", "auc")),)),
    ("Val. Dice (Avg-3)", (("", "-", lambda e: _value(e, "val", "pixel", "avg3", "dice_at_0.50")),)),
    (r"Phase gate $\alpha$", (("", "-", _telemetry("phase_gate_alpha")),)),
    (r"DFSC-28 $|\gamma|$", (
        ("spatial", "-", _telemetry("dfsc_28_gamma_s_abs_mean")),
        ("frequency", "--", _telemetry("dfsc_28_gamma_f_abs_mean")),
    )),
    (r"DFSC-14 $|\gamma|$", (
        ("spatial", "-", _telemetry("dfsc_14_gamma_s_abs_mean")),
        ("frequency", "--", _telemetry("dfsc_14_gamma_f_abs_mean")),
    )),
    ("DCT band scales", (("low", "-", _band(0)), ("mid", "--", _band(1)), ("high", ":", _band(2)))),
)


def load_histories(paths: list[str]) -> list[dict[str, Any]]:
    out = []
    for path in paths:
        history = read_json(path, HISTORY_FILE)
        if not history.get("stage1"):
            raise FigureError(f"{path} has no stage-1 epochs")
        out.append(history)
    return out


def seed_band(
    histories: list[dict[str, Any]], stage: str, read: Callable
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(epoch index, mean, min, max) over the seeds that reached each epoch and recorded the value."""
    length = max(len(h.get(stage) or []) for h in histories)
    values = np.full((len(histories), length), np.nan)
    for row, history in enumerate(histories):
        for epoch, entry in enumerate(history.get(stage) or []):
            values[row, epoch] = read(entry)
    keep = np.flatnonzero(np.isfinite(values).any(axis=0))
    values = values[:, keep]
    if not keep.size:
        return keep, keep, keep, keep
    return keep, np.nanmean(values, axis=0), np.nanmin(values, axis=0), np.nanmax(values, axis=0)


@FIGURES.register("training")
class TrainingFigure(FigureSpec):
    runs: dict[str, list[str]]  # model -> train_history.json of one or several seeds
    columns: int = Field(2, ge=1, le=4)

    def draw(self, styles: Styles) -> Figure:
        histories = {model: load_histories(paths) for model, paths in self.runs.items()}
        first_stage2 = max(len(h["stage1"]) for runs in histories.values() for h in runs)
        panels = []
        for title, lines in PANELS:
            series = []
            for model, runs in histories.items():
                for label, linestyle, read in lines:
                    for stage, offset in (("stage1", 1), ("stage2", 1 + first_stage2)):
                        x, mean, low, high = seed_band(runs, stage, read)
                        if x.size:
                            series.append((model, label, linestyle, x + offset, mean, low, high))
            if series:  # e.g. a baseline has no gates; a panel nobody fills is not drawn
                panels.append((title, series))
        if not panels:
            raise FigureError("the histories hold none of the plotted values")
        columns = min(self.columns, len(panels))
        rows = math.ceil((len(panels) + 1) / columns)
        figure = new_figure(SINGLE_COLUMN * max(columns, 2) / 2, 1.45 * rows + 0.1)
        grid = figure.subplots(rows, columns, squeeze=False).ravel()
        has_stage2 = any(h.get("stage2") for runs in histories.values() for h in runs)
        last = max(len(h["stage1"]) + len(h.get("stage2") or []) for runs in histories.values() for h in runs)
        for axes, (title, series) in zip(grid, panels):
            for model, _label, linestyle, x, mean, low, high in series:
                look = styles.of(model)
                axes.plot(x, mean, color=look.color, linestyle=linestyle, marker=look.marker if x.size == 1 else None)
                axes.fill_between(x, low, high, color=look.color, alpha=0.18, linewidth=0)
            if has_stage2:
                axes.axvline(first_stage2 + 0.5, color=GREY, linewidth=0.7, linestyle=":")
            names = dict.fromkeys((label, ls) for _, label, ls, *_ in series if label)
            if names:
                proxies = [Line2D([], [], color=GREY, linestyle=ls) for _, ls in names]
                # Headroom above the data, so the key of the line styles covers nothing.
                low, high = axes.get_ylim()
                axes.set_ylim(low, high + 0.42 * (high - low))
                axes.legend(proxies, [n for n, _ in names], loc="upper left", ncols=len(names), fontsize=5.5,
                            handlelength=1.3, columnspacing=0.5, handletextpad=0.3, borderaxespad=0.1,
                            frameon=True, framealpha=1.0, facecolor="white", edgecolor="none")
            axes.set_title(title)
            axes.set_xlim(0.5, last + 0.5)
            axes.set_xlabel("Epoch")
        for axes in grid[len(panels) :]:
            axes.axis("off")
        handles = [Line2D([], [], color=styles.of(m).color, linestyle=styles.of(m).linestyle) for m in histories]
        labels = [f"{m} ({len(runs)} seed{'s' if len(runs) > 1 else ''})" for m, runs in histories.items()]
        if has_stage2:
            handles.append(Line2D([], [], color=GREY, linestyle=":", linewidth=0.7))
            labels.append("stage 2 starts")
        grid[len(panels)].legend(handles, labels, loc="center")
        return figure
