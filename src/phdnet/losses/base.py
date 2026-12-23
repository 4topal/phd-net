from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch

from phdnet.losses.attribution import AttributionMap
from phdnet.models.output import ModelOutput
from phdnet.registry import Registry


@dataclass
class LossContext:
    """Everything one training step offers to the loss terms."""

    outputs: ModelOutput
    labels: torch.Tensor
    mask_targets: torch.Tensor | None
    has_mask: torch.Tensor | None
    is_sbi: torch.Tensor | None
    loc_only: bool
    attribution: AttributionMap


class LossTerm(Protocol):
    weight: float
    skipped_value: float | None  # what the history records when the term is not evaluated

    def __call__(self, context: LossContext, scale: float) -> torch.Tensor | None:
        """Unweighted loss, or None when the term does not apply to this step."""
        ...


LOSS_TERMS: Registry[type] = Registry("loss term")
