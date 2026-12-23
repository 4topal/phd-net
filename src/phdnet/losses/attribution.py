"""Class-evidence map on the 14x14 features, shared by the RRR and weak-mask terms."""

from __future__ import annotations

from collections.abc import Callable

import torch

from phdnet.models.output import ModelOutput


class AttributionMap:
    """Computes ``a_14`` on first request and at most once per step."""

    def __init__(
        self,
        outputs: ModelOutput,
        loc_only: bool,
        classifier: Callable[[torch.Tensor], torch.Tensor] | None,
        lambda_rrr: float,
        lambda_weak_mask: float,
    ) -> None:
        self.outputs = outputs
        self.loc_only = loc_only
        self.classifier = classifier
        self.lambda_rrr = lambda_rrr
        self.lambda_weak_mask = lambda_weak_mask
        self._done = False
        self._value: torch.Tensor | None = None

    def get(self) -> torch.Tensor | None:
        if not self._done:
            self._value = self._compute()
            self._done = True
        return self._value

    def _compute(self) -> torch.Tensor | None:
        out = self.outputs
        wanted_for_mask = self.lambda_weak_mask > 0 and out.mask_logits is not None
        if out.pooled is None or out.fused_14 is None:
            return None
        if (
            torch.is_grad_enabled()
            and out.pooled.requires_grad
            and ((not self.loc_only and self.lambda_rrr > 0) or wanted_for_mask)
        ):
            weights = torch.autograd.grad(out.logits.sum(), out.pooled, retain_graph=True, create_graph=False)[0]
            return _weighted_sum(weights.detach(), out.fused_14)
        if self.loc_only and wanted_for_mask and self.classifier is not None:
            # Stage 2 freezes everything before the classifier, so differentiate a detached copy.
            with torch.enable_grad():
                pooled = out.pooled.detach().requires_grad_(True)
                weights = torch.autograd.grad(self.classifier(pooled).sum(), pooled, create_graph=False)[0]
            return _weighted_sum(weights.detach(), out.fused_14.detach())
        return None


def _weighted_sum(weights: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    return (weights.unsqueeze(-1).unsqueeze(-1) * features).sum(dim=1, keepdim=True)
