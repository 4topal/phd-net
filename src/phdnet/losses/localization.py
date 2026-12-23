"""Supervised mask loss on the samples that have a ground-truth mask."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from phdnet.losses.base import LOSS_TERMS, LossContext
from phdnet.registry import Registry

LOCALIZATION_VARIANTS: Registry[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = Registry("localization loss")


def soft_dice(probs: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    probs_f = probs.flatten(1)
    targets_f = targets.float().flatten(1)
    intersection = (probs_f * targets_f).sum(dim=1)
    denom = probs_f.sum(dim=1) + targets_f.sum(dim=1)
    return (1.0 - (2.0 * intersection + smooth) / (denom + smooth)).mean()


def _positive_samples(targets: torch.Tensor) -> torch.Tensor:
    return targets.flatten(1).sum(dim=1) > 0


@LOCALIZATION_VARIANTS.register("bce_dice")
def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    pixel_bce = F.binary_cross_entropy_with_logits(logits, targets)
    positive = _positive_samples(targets)
    if not positive.any():
        return pixel_bce
    dice = soft_dice(torch.sigmoid(logits[positive]), targets[positive])
    return 0.50 * pixel_bce + 0.50 * dice


@LOCALIZATION_VARIANTS.register("composite")
def composite_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Boundary-weighted BCE, plus Tversky and boundary Dice on samples with positive pixels."""
    positive = _positive_samples(targets)
    boundary = (F.max_pool2d(targets, 5, 1, 2) + F.max_pool2d(-targets, 5, 1, 2)).clamp(0.0, 1.0)
    pixel_weight = 1.0 + 1.0 * targets + 3.0 * boundary
    weighted_bce = (pixel_weight * F.binary_cross_entropy_with_logits(logits, targets, reduction="none")).mean()
    if not positive.any():
        return weighted_bce
    probs = torch.sigmoid(logits[positive])
    probs_f = probs.flatten(1)
    targets_f = targets[positive].flatten(1)
    tp = (probs_f * targets_f).sum(dim=1)
    fp = (probs_f * (1.0 - targets_f)).sum(dim=1)
    fn = ((1.0 - probs_f) * targets_f).sum(dim=1)
    tversky = (1.0 - (tp + 1.0) / (tp + 0.4 * fp + 0.6 * fn + 1.0)).mean()
    boundary_positive = boundary[positive]
    boundary_dice = soft_dice(probs * boundary_positive, boundary_positive, smooth=1.0)
    return 0.45 * weighted_bce + 0.40 * tversky + 0.15 * boundary_dice


@LOSS_TERMS.register("localization")
class LocalizationTerm:
    skipped_value = None

    def __init__(self, config: Any) -> None:
        self.weight = config.lambda_dice
        self.variant = LOCALIZATION_VARIANTS.get(config.loc_loss_mode)

    def __call__(self, context: LossContext, scale: float) -> torch.Tensor | None:
        logits, targets = context.outputs.mask_logits, context.mask_targets
        if targets is None or logits is None:
            return None
        if context.has_mask is None:
            return self.variant(logits, targets.float())
        valid = torch.nonzero(context.has_mask.view(-1).bool(), as_tuple=False).squeeze(-1)
        if valid.numel() == 0:
            return None
        return self.variant(logits[valid], targets[valid].float())
