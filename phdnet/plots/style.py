"""Okabe-Ito colours, print sizes and saving. A model keeps its colour and marker in every figure."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from matplotlib.figure import Figure

OKABE_ITO = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442")
MARKERS = ("o", "s", "^", "D", "v", "P", "X", "*")
# Beyond eight models the colours repeat with hollow markers and another line style (never a generated hue).
LINESTYLES = ("-", "--", ":")
GREY = "#777777"
SINGLE_COLUMN = 8.5 / 2.54  # inches
DOUBLE_COLUMN = 17.8 / 2.54

RC = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 7.5,
    "axes.titlesize": 7.5,
    "axes.labelsize": 7.5,
    "legend.fontsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.2,
    "lines.markersize": 3.5,
    "legend.frameon": False,
    "pdf.fonttype": 42,
}


class FigureError(ValueError):
    """An input of a figure is missing or does not fit; no figure is written."""


@dataclass(frozen=True)
class Look:
    color: str
    marker: str
    linestyle: str
    face: str  # marker face: the colour, or "none" (hollow) from the ninth model on


@dataclass(frozen=True)
class Styles:
    """Looks by position of the model in the plot config's ``models`` list."""

    models: tuple[str, ...]

    def of(self, model: str) -> Look:
        if model not in self.models:
            raise FigureError(f"model {model!r} is not in the config's 'models' list {list(self.models)}")
        i = self.models.index(model)
        if i >= len(OKABE_ITO) * len(LINESTYLES):
            raise FigureError("too many models to tell apart")
        color = OKABE_ITO[i % 8]
        return Look(color, MARKERS[i % 8], LINESTYLES[i // 8], color if i < 8 else "none")


def new_figure(width: float, height: float) -> Figure:
    return Figure(figsize=(width, height), layout="constrained")


def legend_below(figure: Figure, handles: Sequence, labels: Sequence[str], columns: int) -> None:
    """A legend outside the axes cannot cover data."""
    figure.legend(handles, labels, loc="outside lower center", ncols=columns, handlelength=2.0, columnspacing=1.0)


def save(figure: Figure, folder: str | Path, name: str) -> list[Path]:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    figure.savefig(paths[0])
    figure.savefig(paths[1], dpi=300)
    return paths
