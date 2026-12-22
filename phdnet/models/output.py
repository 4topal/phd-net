from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ModelOutput:
    """Common result of every model; a field is None where a model has no such output."""

    logits: torch.Tensor  # [B, 1]
    embedding: torch.Tensor | None = None
    mask_logits: torch.Tensor | None = None
    her_global: torch.Tensor | None = None
    fused_14: torch.Tensor | None = None
    pooled: torch.Tensor | None = None
