"""Right-for-the-right-reasons: penalise positive class evidence outside the known mask."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from phdnet.losses.base import LOSS_TERMS, LossContext


@LOSS_TERMS.register("rrr")
class RRRTerm:
    skipped_value = 0.0

    def __init__(self, config: Any) -> None:
        self.weight = config.lambda_rrr

    def __call__(self, context: LossContext, scale: float) -> torch.Tensor | None:
        targets, has_mask = context.mask_targets, context.has_mask
        if context.loc_only or not self.weight > 0 or targets is None or has_mask is None:
            return None
        attribution = context.attribution.get()
        if attribution is None:
            return None
        selected = torch.nonzero(
            (context.labels.view(-1) == 1) & has_mask.view(-1).bool() & (targets.flatten(1).sum(dim=1) > 0),
            as_tuple=False,
        ).squeeze(-1)
        if selected.numel() == 0:
            return None
        mask = F.interpolate(targets[selected].float(), size=attribution.shape[-2:], mode="area")
        dilated = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1).clamp(0.0, 1.0)
        positive = F.relu(attribution[selected].float())
        outside = ((1.0 - dilated) * positive).sum(dim=(1, 2, 3))
        return (outside / (positive.sum(dim=(1, 2, 3)) + 1e-6)).mean()
