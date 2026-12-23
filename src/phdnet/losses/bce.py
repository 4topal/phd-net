from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from phdnet.losses.base import LOSS_TERMS, LossContext


@LOSS_TERMS.register("bce")
class SmoothedBCE:
    skipped_value = 0.0

    def __init__(self, config: Any) -> None:
        self.weight = 1.0
        self.smoothing = config.label_smoothing

    def __call__(self, context: LossContext, scale: float) -> torch.Tensor | None:
        if context.loc_only:
            return None
        target = context.labels.float().view(-1, 1)
        if self.smoothing > 0.0:
            target = target * (1.0 - self.smoothing) + 0.5 * self.smoothing
        return F.binary_cross_entropy_with_logits(context.outputs.logits, target)
