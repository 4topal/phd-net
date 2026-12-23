"""Weighted sum of the loss terms."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch

from phdnet.losses import bce, ccm, localization, rrr, weak_mask  # noqa: F401  (register the terms)
from phdnet.losses.attribution import AttributionMap
from phdnet.losses.base import LOSS_TERMS, LossContext
from phdnet.losses.config import LossConfig
from phdnet.models.output import ModelOutput

# Floating point sums depend on order; this one is the order of the reference criterion.
TERM_ORDER = ("bce", "ccm", "localization", "rrr", "weak_mask")


@dataclass
class LossResult:
    total: torch.Tensor
    parts: dict[str, float | None]  # unweighted values; see LossTerm.skipped_value
    evaluated: frozenset[str]


class CompositeLoss:
    def __init__(self, config: LossConfig) -> None:
        self.config = config
        self.terms = {name: LOSS_TERMS.get(name)(config) for name in TERM_ORDER}

    def __call__(
        self,
        outputs: ModelOutput,
        labels: torch.Tensor,
        *,
        mask_targets: torch.Tensor | None = None,
        has_mask: torch.Tensor | None = None,
        is_sbi: torch.Tensor | None = None,
        loc_only: bool = False,
        classifier: Callable[[torch.Tensor], torch.Tensor] | None = None,
        scales: Mapping[str, float] | None = None,
    ) -> LossResult:
        """``scales`` multiplies single term weights (e.g. a warm-up); unnamed terms use 1.0.

        It does not change which terms are evaluated; that follows the configured weights.
        """
        scales = dict(scales or {})
        unknown = sorted(set(scales) - set(self.terms))
        if unknown:
            raise KeyError(f"scales given for unknown loss terms: {', '.join(unknown)}")
        attribution = AttributionMap(
            outputs, loc_only, classifier, self.config.lambda_rrr, self.config.lambda_weak_mask
        )
        context = LossContext(outputs, labels, mask_targets, has_mask, is_sbi, loc_only, attribution)
        total: torch.Tensor | None = None
        parts: dict[str, float | None] = {}
        evaluated: set[str] = set()
        for name, term in self.terms.items():
            scale = scales.get(name, 1.0)
            value = term(context, scale)
            if value is None:
                parts[name] = term.skipped_value
                continue
            weighted = (term.weight * scale) * value
            total = weighted if total is None else total + weighted
            parts[name] = float(value.detach().item())
            evaluated.add(name)
        if total is None:
            total = outputs.logits.new_tensor(0.0)
        return LossResult(total=total, parts=parts, evaluated=frozenset(evaluated))
