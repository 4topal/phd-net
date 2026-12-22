"""ROC curves with an inset of the low false-positive range."""

from __future__ import annotations

from typing import Literal

from matplotlib.figure import Figure
from pydantic import Field

from phdnet.plots.base import FIGURES, FigureSpec, pick, read_metrics
from phdnet.plots.style import GREY, SINGLE_COLUMN, FigureError, Styles, legend_below, new_figure


@FIGURES.register("roc")
class RocFigure(FigureSpec):
    runs: dict[str, str]  # model -> metrics.json of the same benchmark
    level: Literal["video", "frame"] = "video"
    aggregator: str = "mean"
    inset_max_fpr: float = Field(0.1, gt=0.0, le=1.0)

    def draw(self, styles: Styles) -> Figure:
        prefix = "frame" if self.level == "frame" else f"video/{self.aggregator}"
        curves, benchmarks = {}, set()
        for model, path in self.runs.items():
            data = read_metrics(path)
            benchmarks.add(data["benchmark"])
            curves[model] = tuple(
                pick(data, f"{prefix}/{key}", path) for key in ("curves/roc_fpr", "curves/roc_tpr", "auc")
            )
        if len(benchmarks) != 1:
            raise FigureError(f"a ROC figure compares one benchmark, got {sorted(benchmarks)}")

        figure = new_figure(SINGLE_COLUMN, SINGLE_COLUMN + 0.18 * len(curves) + 0.1)
        axes = figure.subplots()
        inset = axes.inset_axes((0.50, 0.09, 0.47, 0.43))
        handles, labels, floor = [], [], 1.0
        for model, (fpr, tpr, auc) in curves.items():
            look = styles.of(model)
            (line,) = axes.plot(fpr, tpr, color=look.color, linestyle=look.linestyle)
            inset.plot(fpr, tpr, color=look.color, linestyle=look.linestyle, linewidth=1.0)
            floor = min(floor, max((t for f, t in zip(fpr, tpr) if f <= self.inset_max_fpr), default=0.0))
            handles.append(line)
            labels.append(f"{model} (AUC {auc:.3f})")
        axes.plot((0, 1), (0, 1), color=GREY, linewidth=0.6, linestyle=":")
        axes.set(xlim=(-0.01, 1.01), ylim=(-0.01, 1.01), aspect="equal")
        axes.set_xlabel("False positive rate")
        axes.set_ylabel("True positive rate")
        axes.set_title(f"{benchmarks.pop()} ({self.level} level)")
        inset.set_xlim(0.0, self.inset_max_fpr)
        inset.set_ylim(max(0.0, min(floor - 0.3, 0.9)), 1.005)
        inset.tick_params(labelsize=5.5, pad=1)
        inset.set_title("low FPR", fontsize=6, pad=2)
        legend_below(figure, handles, labels, 1)
        return figure
