"""Weak supervision for fakes without a mask: empty border, and cover the class evidence."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from phdnet.losses.base import LOSS_TERMS, LossContext

_BORDER_PX = 12


def _border_loss(logits: torch.Tensor) -> torch.Tensor:
    h, w = logits.shape[-2:]
    yy = torch.arange(h, device=logits.device).unsqueeze(1)
    xx = torch.arange(w, device=logits.device).unsqueeze(0)
    border = (yy < _BORDER_PX) | (yy >= h - _BORDER_PX) | (xx < _BORDER_PX) | (xx >= w - _BORDER_PX)
    selected = logits[:, 0, border]
    return F.binary_cross_entropy_with_logits(selected, torch.zeros_like(selected))


def _containment_loss(logits: torch.Tensor, attribution: torch.Tensor) -> torch.Tensor:
    positive = F.relu(attribution)
    positive = positive / (positive.amax(dim=(2, 3), keepdim=True) + 1e-6)
    h, w = positive.shape[-2:]
    # Central face region, expressed on a 14x14 grid.
    prior = positive.new_zeros(1, 1, h, w)
    r0, r1 = int(round(2.0 * h / 14.0)), int(round(12.0 * h / 14.0))
    c0, c1 = int(round(3.0 * w / 14.0)), int(round(11.0 * w / 14.0))
    prior[..., r0:r1, c0:c1] = 1.0
    predicted = F.adaptive_avg_pool2d(torch.sigmoid(logits.float()), positive.shape[-2:])
    return F.relu(0.7 * (positive * prior) - predicted).square().mean()


@LOSS_TERMS.register("weak_mask")
class WeakMaskTerm:
    skipped_value = 0.0

    def __init__(self, config: Any) -> None:
        self.weight = config.lambda_weak_mask

    def __call__(self, context: LossContext, scale: float) -> torch.Tensor | None:
        logits, has_mask = context.outputs.mask_logits, context.has_mask
        if not self.weight > 0 or logits is None or has_mask is None:
            return None
        unmasked = torch.nonzero((context.labels.view(-1) == 1) & (~has_mask.view(-1).bool()), as_tuple=False).squeeze(-1)
        if unmasked.numel() == 0:
            return None
        selected = logits[unmasked]
        border = _border_loss(selected)
        attribution = context.attribution.get()
        if attribution is None:
            return border + selected.new_tensor(0.0)
        return border + _containment_loss(selected, attribution[unmasked].detach().float())
