"""Reliability before and after temperature scaling, and score histograms with the real-on-real control."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from pydantic import Field

from phdnet.eval.calibrate import CalibrationError, load_calibration
from phdnet.eval.evaluate import MetricsConfig
from phdnet.eval.metrics.binary import probability_errors, sigmoid
from phdnet.eval.predictions import Predictions
from phdnet.plots.base import FIGURES, FigureSpec, read_predictions
from phdnet.plots.style import GREY, OKABE_ITO, SINGLE_COLUMN, FigureError, Styles, new_figure


def reliability(labels: np.ndarray, probs: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """(mean probability, fraction of fakes) of the non-empty equal-width bins, as in the ECE."""
    index = np.clip(np.floor(probs * bins).astype(np.int64), 0, bins - 1)
    counts = np.bincount(index, minlength=bins)
    filled = counts > 0
    confidence = np.bincount(index, weights=probs, minlength=bins)[filled] / counts[filled]
    accuracy = np.bincount(index, weights=labels, minlength=bins)[filled] / counts[filled]
    return confidence, accuracy


@FIGURES.register("calibration")
class CalibrationFigure(FigureSpec):
    """Frame level. The reals and fakes come from ``predictions``, the control from ``real_on_real``."""

    model: str
    predictions: str
    calibration: str
    real_on_real: str
    bins: int = Field(15, ge=2)

    def _load(self) -> tuple[Predictions, Predictions, float]:
        test, control = read_predictions(self.predictions), read_predictions(self.real_on_real)
        try:
            calibration = load_calibration(self.calibration)
        except (FileNotFoundError, CalibrationError) as exc:
            raise FigureError(f"missing or invalid calibration: {exc}") from exc
        for name, predictions in (("predictions", test), ("real_on_real", control)):
            sha = (predictions.meta.get("checkpoint") or {}).get("sha256")
            if sha != calibration["checkpoint_sha256"]:
                raise FigureError(f"{name} and the calibration belong to different checkpoints")
        if control.meta.get("catalog") not in MetricsConfig().real_on_real_benchmarks:
            raise FigureError(f"{self.real_on_real} is not a real-on-real control run")
        if not ((test.label == 0).any() and (test.label == 1).any()):
            raise FigureError(f"{self.predictions} needs both real and fake frames")
        return test, control, float(calibration["frame"]["temperature"])

    def draw(self, styles: Styles) -> Figure:
        test, control, temperature = self._load()
        look = styles.of(self.model)
        logits = test.logit.astype(np.float64)
        after = sigmoid(logits / temperature)

        figure = new_figure(SINGLE_COLUMN, 5.0)
        top, bottom = figure.subplots(2, 1, height_ratios=(1.15, 1.0))
        top.plot((0, 1), (0, 1), color=GREY, linewidth=0.6, linestyle=":", label="perfect")
        for label, probs, color, marker, linestyle in (
            ("before", test.prob, GREY, "o", "--"),
            (f"after (T = {temperature:.2f})", after, look.color, look.marker, "-"),
        ):
            ece = probability_errors(test.label, probs, self.bins)["ece"]
            top.plot(*reliability(test.label, probs, self.bins), color=color, marker=marker, linestyle=linestyle,
                     label=f"{label}, ECE {ece:.3f}")
        top.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        top.set_xlabel("Predicted fake probability")
        top.set_ylabel("Fraction of fakes")
        top.set_title(f"{self.model}: reliability ({test.meta.get('catalog')}, frames)")
        top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2)

        edges = np.linspace(0.0, 1.0, 26)
        for label, scores, style in (
            ("real", after[test.label == 0], {"color": OKABE_ITO[0]}),
            ("fake", after[test.label == 1], {"color": OKABE_ITO[1]}),
            ("real-on-real", sigmoid(control.logit.astype(np.float64) / temperature),
             {"color": "#000000", "linestyle": "--"}),
        ):
            bottom.hist(scores, bins=edges, weights=np.full(scores.size, 1.0 / scores.size), label=label,
                        histtype="step", linewidth=1.1, **style)
        bottom.set_yscale("log")
        bottom.set_xlim(0.0, 1.0)
        bottom.set_xlabel("Calibrated fake probability")
        bottom.set_ylabel("Share of each group")
        bottom.set_title("Score distributions")
        bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncols=3)
        return figure
