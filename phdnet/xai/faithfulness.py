"""Does the model's score follow the CAM? Deletion/insertion, faithfulness correlation and IROF.

Removed pixels take the per-channel mean colour of the image.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch
from pydantic import Field, field_validator

from phdnet.xai.agreement import pearson
from phdnet.xai.cam import SIZE, is_flat
from phdnet.xai.context import ANALYSES, Predictor, SampleAnalysis, SampleContext
from phdnet.xai.values import Undefined

NO_RANKING = "CAM is constant, so there is no pixel order"


def area_under(curve: np.ndarray, intervals: int) -> float:
    return float(np.trapezoid(curve, dx=1.0 / float(intervals)))


def deletion_insertion(predictor: Predictor, rgb: torch.Tensor, cam: np.ndarray, steps: int = 20) -> dict[str, Any]:
    """Score while the most important pixels are removed from (deletion) or added to (insertion) a flat image."""
    flat = rgb.reshape(1, 3, -1)
    base = flat.mean(dim=2, keepdim=True).expand_as(flat)
    order = np.argsort(cam.ravel())[::-1].copy()
    deletions, insertions = [], []
    for k in range(steps + 1):
        count = int(round(float(k) * order.size / float(steps)))
        deleted, inserted = flat.clone(), base.clone()
        if count:
            index = torch.from_numpy(order[:count]).long().to(rgb.device)
            deleted[:, :, index] = base[:, :, index]
            inserted[:, :, index] = flat[:, :, index]
        deletions.append(deleted.reshape_as(rgb))
        insertions.append(inserted.reshape_as(rgb))
    del_curve = predictor.probabilities(torch.cat(deletions))
    ins_curve = predictor.probabilities(torch.cat(insertions))
    return {
        "del_auc": area_under(del_curve, steps),
        "ins_auc": area_under(ins_curve, steps),
        "del_curve": del_curve.tolist(),
        "ins_curve": ins_curve.tolist(),
    }


def patch_pixels(patches: np.ndarray, grid: int) -> torch.Tensor:
    """Boolean pixel mask of a flat vector of chosen patches."""
    side = SIZE // grid
    return torch.from_numpy(np.kron(patches.reshape(grid, grid), np.ones((side, side), dtype=bool)))


def faithfulness_correlation(
    predictor: Predictor, rgb: torch.Tensor, cam: np.ndarray, n_subsets: int = 24, grid: int = 8, seed: int = 42
) -> dict[str, Any]:
    """Correlation between the CAM mass of random patch subsets and the score drop when they are removed."""
    base = rgb.mean(dim=(2, 3), keepdim=True).expand_as(rgb)
    side = SIZE // grid
    attribution = cam.reshape(grid, side, grid, side).sum(axis=(1, 3)).reshape(-1)
    rng = np.random.default_rng(seed)
    n_patches = grid * grid
    chosen, masked = [], []
    for _ in range(n_subsets):
        size = int(rng.integers(1, max(2, n_patches)))
        subset = rng.choice(n_patches, size=min(size, n_patches), replace=False)
        patches = np.zeros(n_patches, dtype=bool)
        patches[subset] = True
        chosen.append(subset)
        masked.append(torch.where(patch_pixels(patches, grid).to(rgb.device)[None, None], base, rgb))
    probs = predictor.probabilities(torch.cat(masked))
    drops = float(predictor.probabilities(rgb)[0]) - probs
    sums = np.array([float(attribution[subset].sum()) for subset in chosen], dtype=np.float64)
    return {"mu_f": pearson(sums, drops), "attribution_sums": sums.tolist(), "prob_drops": drops.tolist()}


def patch_irof(predictor: Predictor, rgb: torch.Tensor, cam: np.ndarray, grid: int = 8) -> dict[str, Any]:
    """Iterative removal of square patches, most important first; higher score = faster drop."""
    base = rgb.mean(dim=(2, 3), keepdim=True).expand_as(rgb)
    side = SIZE // grid
    importance = cam.reshape(grid, side, grid, side).mean(axis=(1, 3)).reshape(-1)
    order = np.argsort(importance)[::-1].copy()
    n_patches = grid * grid
    images = []
    for k in range(n_patches + 1):
        patches = np.zeros(n_patches, dtype=bool)
        patches[order[:k]] = True
        images.append(torch.where(patch_pixels(patches, grid).to(rgb.device)[None, None], base, rgb))
    probs = predictor.probabilities(torch.cat(images))
    auc = area_under(probs, n_patches)
    return {"irof_score": 1.0 - auc, "del_patch_auc": auc, "curve": probs.tolist()}


def _divides_image(grid: int) -> int:
    if SIZE % grid:
        raise ValueError(f"grid must divide {SIZE}, got {grid}")
    return grid


@ANALYSES.register("deletion_insertion")
class DeletionInsertion(SampleAnalysis):
    kind: Literal["deletion_insertion"] = "deletion_insertion"
    steps: int = Field(20, ge=1)

    def __call__(self, context: SampleContext) -> dict[str, Any]:
        if is_flat(context.cam):
            return dict.fromkeys(("del_auc", "ins_auc"), Undefined(NO_RANKING))
        return deletion_insertion(context.predictor, context.rgb, context.cam, self.steps)


@ANALYSES.register("faithfulness_correlation")
class FaithfulnessCorrelation(SampleAnalysis):
    kind: Literal["faithfulness_correlation"] = "faithfulness_correlation"
    n_subsets: int = Field(24, ge=2)
    grid: int = Field(8, ge=2)
    seed: int = 42

    _grid = field_validator("grid")(_divides_image)

    def __call__(self, context: SampleContext) -> dict[str, Any]:
        if is_flat(context.cam):
            return {"mu_f": Undefined(NO_RANKING)}
        return faithfulness_correlation(context.predictor, context.rgb, context.cam, self.n_subsets, self.grid, self.seed)


@ANALYSES.register("irof")
class Irof(SampleAnalysis):
    kind: Literal["irof"] = "irof"
    grid: int = Field(8, ge=2)

    _grid = field_validator("grid")(_divides_image)

    def __call__(self, context: SampleContext) -> dict[str, Any]:
        if is_flat(context.cam):
            return dict.fromkeys(("irof_score", "del_patch_auc"), Undefined(NO_RANKING))
        return patch_irof(context.predictor, context.rgb, context.cam, self.grid)
