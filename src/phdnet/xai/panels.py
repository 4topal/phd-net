"""One figure per sample: the face next to what the model looked at.

Every map is a magnitude in [0, 1], so all use one blue ramp over the grey face; the phase map is
a different quantity and gets its own orange ramp. A missing part leaves a tile that says why.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from pydantic import Field, field_validator

from phdnet.config import StrictModel
from phdnet.eval.perturb import parse_perturbation
from phdnet.xai.agreement import dice, iou, ssim
from phdnet.xai.alignment import central_fraction
from phdnet.xai.cam import explain
from phdnet.xai.context import NO_FREQUENCY, NO_MASK_HEAD, NO_PHASE, SampleContext
from phdnet.xai.stability import DEFAULT_PERTURBATIONS, perturb_tensor
from phdnet.xai.values import Undefined

BLUE = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
ORANGE = LinearSegmentedColormap.from_list("orange", ["#fde3d3", "#f47230", "#7a2e07"])
TRUTH = "#f47230"
INK, MUTED = "#191919", "#666666"


class PanelConfig(StrictModel):
    per_group: int = Field(2, ge=0)  # panels for the first samples of every group; 0 = none
    perturbation: dict[str, Any] = Field(default_factory=lambda: dict(DEFAULT_PERTURBATIONS["GNC"]))
    perturbation_label: str = "Gaussian noise"
    dpi: int = Field(130, gt=0)
    branch_gradients: bool = True  # tiles with the spatial/frequency gradient share (see the phda analysis)

    @field_validator("perturbation")
    @classmethod
    def _parsable(cls, value):
        parse_perturbation(value)
        return value


def _number(value: float | Undefined) -> str:
    return "n/a" if isinstance(value, Undefined) else f"{value:.2f}"


def _grey(rgb: np.ndarray) -> np.ndarray:
    grey = rgb @ np.array([0.299, 0.587, 0.114])
    # Lightened so that the ramp stands out on dark faces too.
    return np.repeat((0.25 + 0.75 * grey)[..., None], 3, axis=2)


def _overlay(rgb: np.ndarray, values: np.ndarray, ramp: LinearSegmentedColormap) -> np.ndarray:
    values = np.clip(values, 0.0, 1.0)
    alpha = (0.9 * values)[..., None]
    return np.clip(_grey(rgb) * (1.0 - alpha) + ramp(values)[..., :3] * alpha, 0.0, 1.0)


def _legend_ramp() -> ListedColormap:
    """The blue ramp as it looks on a mid-grey face, so that the colour bar matches the tiles."""
    values = np.linspace(0.0, 1.0, 256)
    alpha = (0.9 * values)[:, None]
    return ListedColormap(0.65 * (1.0 - alpha) + BLUE(values)[:, :3] * alpha)


def _tile(ax, image: np.ndarray, title: str, note: str = "") -> None:
    ax.imshow(image, interpolation="nearest")
    ax.set_title(title, fontsize=9, color=INK)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel(note, fontsize=8, color=MUTED)


def _absent(ax, title: str, reason: str) -> None:
    _tile(ax, np.full((224, 224, 3), to_rgb("#f2f2f2")), title)
    ax.text(0.5, 0.5, f"not available:\n{reason}", transform=ax.transAxes, ha="center", va="center", fontsize=8, color=MUTED, wrap=True)


def _outline(ax, gt: np.ndarray) -> None:
    if float(gt.max()) > 0.5:
        ax.contour(gt, levels=[0.5], colors=[TRUTH], linewidths=1.2)


def _mask_note(predicted: np.ndarray, gt: np.ndarray) -> str:
    binary = predicted >= 0.5
    if float(gt.max()) <= 0.5:
        return f"no ground truth; {100 * binary.mean():.1f}% of pixels above 0.5"
    return f"IoU {_number(iou(binary, gt >= 0.5))} · Dice {_number(dice(binary, gt >= 0.5))}"


def render_panel(context: SampleContext, config: PanelConfig, path: str | Path) -> Path:
    clean, info = context.clean, context.info
    rgb = context.rgb[0].cpu().numpy().transpose(1, 2, 0)
    gt = context.gt_mask
    if config.branch_gradients:
        fig, axes = plt.subplots(2, 4, figsize=(11.5, 6.6), layout="constrained")
        (face, mask, cam, phase), (spatial, frequency, degraded, degraded_cam) = axes
    else:
        fig, axes = plt.subplots(2, 3, figsize=(8.8, 6.6), layout="constrained")
        (face, mask, cam), (phase, degraded, degraded_cam) = axes
        spatial = frequency = None

    _tile(face, rgb, "Face")
    if clean.mask_prob is None:
        _absent(mask, "Predicted mask", NO_MASK_HEAD)
    else:
        _tile(mask, _overlay(rgb, clean.mask_prob, BLUE), "Predicted mask", _mask_note(clean.mask_prob, gt))
        _outline(mask, gt)
    name = context.primary_cam
    _tile(cam, _overlay(rgb, context.cam, BLUE), f"CAM ({name})", f"central-face share {_number(central_fraction(context.cam))}")
    _outline(cam, gt)

    phase_title = "Phase map, channel 2"
    if clean.phase_map is None or clean.phase_map.shape[0] != 3:
        _absent(phase, phase_title, NO_PHASE if clean.phase_map is None else "no chromatic channel")
    else:
        channel = clean.phase_map[2]
        phase_top = max(float(channel.max()), 1e-6)
        _tile(phase, ORANGE(channel / phase_top)[..., :3], phase_title, f"own scale: white 0, darkest {phase_top:.2f}")

    share = clean.share
    if spatial is None:
        pass
    elif share is None:
        for ax, title in ((spatial, "Spatial gradient energy"), (frequency, "Frequency gradient energy")):
            _absent(ax, title, NO_FREQUENCY)
    else:
        part = share.spatial
        for ax, title, values, value in (
            (spatial, "Spatial gradient energy", share.spatial_map, part),
            (frequency, "Frequency gradient energy", share.frequency_map, None if part is None else 1.0 - part),
        ):
            _tile(ax, _overlay(rgb, values, BLUE), title, "zero gradient" if value is None else f"share {value:.2f}")

    image = perturb_tensor(context.rgb, parse_perturbation(config.perturbation))
    result = explain(context.predictor, image, (name,), phase_map=context.predictor.phase_map(image))
    other = result.cams[name]
    _tile(degraded, image[0].cpu().numpy().transpose(1, 2, 0), f"With {config.perturbation_label}", f"P(fake) {result.prob:.3f}")
    _tile(degraded_cam, _overlay(rgb, other, BLUE), f"CAM with {config.perturbation_label}", f"SSIM to clean CAM {_number(ssim(context.cam, other))}")

    fig.colorbar(ScalarMappable(Normalize(0, 1), _legend_ramp()), ax=axes.ravel().tolist(), fraction=0.015, pad=0.01,
                 shrink=0.6, label="blue maps: mask probability, normalised CAM and energy")
    wrong = (clean.prob >= 0.5) != bool(info.label)
    fig.suptitle(
        f"{info.group} · video {info.video_id} · frame {info.frame_index} · P(fake) = {clean.prob:.3f}"
        + (" · misclassified at 0.5" if wrong else ""),
        fontsize=11, color=INK,
    )
    if float(gt.max()) > 0.5:
        fig.legend(handles=[Line2D([], [], color=TRUTH, linewidth=1.5, label="ground-truth mask outline")],
                   loc="outside lower center", frameon=False, fontsize=8)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=config.dpi, facecolor="white")
    plt.close(fig)
    return target
