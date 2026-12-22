"""Metric against perturbation severity, one panel per perturbation."""

from __future__ import annotations

import math
from pathlib import Path

from matplotlib.figure import Figure
from pydantic import Field

from phdnet.eval.evaluate import METRICS_FILE
from phdnet.plots.base import FIGURES, FigureSpec, pick, read_metrics
from phdnet.plots.style import DOUBLE_COLUMN, FigureError, Styles, new_figure

# kind -> (panel title, parameter, whether severity grows with the parameter); panel order of the protocol
SEVERITY: dict[str, tuple[str, str, bool]] = {
    "saturation": ("Saturation (CS)", "factor", False),
    "contrast": ("Contrast (CC)", "factor", False),
    "blockwise": ("Block-wise (BW)", "count", True),
    "gaussian_noise": ("Gaussian noise (GNC)", "variance", True),
    "gaussian_blur": ("Gaussian blur (GB)", "kernel", True),
    "jpeg": ("JPEG quality", "quality", False),
    "h264_crf": ("H.264 CRF (VC)", "crf", True),
}


def load_sweep(folder: str, metric: str) -> tuple[float, dict[str, list[tuple[float, float]]]]:
    """(clean value, kind -> [(parameter, value)] by growing severity) from the metrics.json under ``folder``."""
    loaded = [read_metrics(f) for f in sorted(Path(folder).rglob(METRICS_FILE))]
    if not loaded:
        raise FigureError(f"no {METRICS_FILE} under {folder}")
    perturbed = [d for d in loaded if d["perturbation"]["kind"] != "none"]
    if not perturbed:
        raise FigureError(f"{folder} holds no perturbed results")
    # The clean reference must be the same model on exactly the same frames.
    identity = {(d["benchmark"], d["checkpoint_sha256"], d["frames_sha256"]) for d in perturbed}
    if len(identity) != 1:
        raise FigureError(f"{folder} mixes benchmarks, checkpoints or frame sets")
    clean = [
        d for d in loaded
        if d["perturbation"]["kind"] == "none"
        and (d["benchmark"], d["checkpoint_sha256"], d["frames_sha256"]) in identity
    ]
    if not clean:
        raise FigureError(f"{folder} has no clean result on the perturbed frames")
    sweeps: dict[str, list[tuple[float, float]]] = {}
    for data in perturbed:
        kind = data["perturbation"]["kind"]
        if kind not in SEVERITY:
            raise FigureError(f"no severity order for perturbation {kind!r}; add it to SEVERITY")
        parameter = data["perturbation"][SEVERITY[kind][1]]
        sweeps.setdefault(kind, []).append((parameter, pick(data, metric, folder)))
    for kind, points in sweeps.items():
        points.sort(reverse=not SEVERITY[kind][2])
        if len({p for p, _ in points}) != len(points):
            raise FigureError(f"{folder}: two results of {kind} with the same level")
    return pick(clean[0], metric, folder), sweeps


@FIGURES.register("robustness")
class RobustnessFigure(FigureSpec):
    runs: dict[str, str]  # model -> folder with the metrics.json of its clean and perturbed runs
    metric: str = "video/mean/auc"
    metric_label: str = "Video AUC"
    columns: int = Field(4, ge=1, le=4)

    def draw(self, styles: Styles) -> Figure:
        sweeps = {model: load_sweep(folder, self.metric) for model, folder in self.runs.items()}
        levels = [{k: [p for p, _ in points] for k, points in sweep.items()} for _, sweep in sweeps.values()]
        if any(other != levels[0] for other in levels[1:]):
            raise FigureError("the models were not evaluated on the same perturbation levels")
        kinds = [k for k in SEVERITY if k in levels[0]]
        columns = min(self.columns, len(kinds))
        # One more cell for the legend.
        rows = math.ceil((len(kinds) + 1) / columns)
        figure = new_figure(DOUBLE_COLUMN * max(columns, 2) / 4, 1.65 * rows + 0.1)
        grid = figure.subplots(rows, columns, sharey=True, squeeze=False).ravel()
        handles = {}
        for axes, kind in zip(grid, kinds):
            for model, (clean, sweep) in sweeps.items():
                look = styles.of(model)
                values = [clean, *(v for _, v in sweep[kind])]
                (handles[model],) = axes.plot(
                    range(len(values)), values, color=look.color, linestyle=look.linestyle, marker=look.marker,
                    markerfacecolor=look.face,
                )
            ticks = ["clean", *(f"{p:g}" for p in levels[0][kind])]
            axes.set_xticks(range(len(ticks)), ticks, rotation=45 if len(ticks) > 4 else 0)
            axes.set_title(SEVERITY[kind][0])
            axes.set_xlabel(SEVERITY[kind][1])
        for axes in grid[len(kinds) :]:
            axes.axis("off")
        grid[len(kinds)].legend(handles.values(), handles.keys(), loc="center")
        figure.supylabel(self.metric_label, fontsize=7.5)
        return figure
