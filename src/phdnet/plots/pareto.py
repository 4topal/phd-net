"""Detection AUC against computational cost."""

from __future__ import annotations

from typing import Literal

from matplotlib.figure import Figure
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

from phdnet.config import StrictModel
from phdnet.plots.base import FIGURES, FigureSpec, pick, read_json, read_metrics
from phdnet.plots.style import SINGLE_COLUMN, FigureError, Styles, legend_below, new_figure

PROFILE_FILE = "profile.json"


class ParetoRun(StrictModel):
    metrics: str
    profile: str


@FIGURES.register("pareto")
class ParetoFigure(FigureSpec):
    runs: dict[str, ParetoRun]
    metric: str = "video/mean/auc"
    metric_label: str = "Video AUC"
    mode: Literal["detection", "with_mask"] = "detection"

    def draw(self, styles: Styles) -> Figure:
        points, benchmarks = {}, set()
        for model, run in self.runs.items():
            metrics = read_metrics(run.metrics)
            profile = read_json(run.profile, PROFILE_FILE)
            benchmarks.add(metrics["benchmark"])
            flops = pick(profile, f"complexity/{self.mode}/total/flops", run.profile)
            points[model] = (flops / 1e9, pick(metrics, self.metric, run.metrics))
        if len(benchmarks) != 1:
            raise FigureError(f"a Pareto figure compares one benchmark, got {sorted(benchmarks)}")
        legend_rows = (len(points) + 1) // 2
        figure = new_figure(SINGLE_COLUMN, 2.6 + 0.16 * legend_rows)
        axes = figure.subplots()
        handles = []
        for model, (gflops, value) in points.items():
            look = styles.of(model)
            (handle,) = axes.plot(gflops, value, color=look.color, marker=look.marker, linestyle="none", markersize=6,
                                  markerfacecolor=look.face)
            handles.append(handle)
        xs = [x for x, _ in points.values()]
        axes.set_xscale("log")
        axes.set_xlim(min(xs) / 1.5, max(xs) * 1.5)
        # Few points span less than a decade, where the default log axis would have no labels.
        axes.xaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0) if max(xs) / min(xs) > 2 else (1, 1.5, 2, 3, 4, 5, 7)))
        axes.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        axes.xaxis.set_minor_formatter(NullFormatter())
        axes.margins(y=0.15)
        axes.set_xlabel("GFLOPs per image (log scale)")
        axes.set_ylabel(self.metric_label)
        axes.set_title(f"{benchmarks.pop()}")
        legend_below(figure, handles, list(points), 2)
        return figure
