from __future__ import annotations

from pydantic import field_validator

from phdnet.config import StrictModel
from phdnet.losses.localization import LOCALIZATION_VARIANTS


class LossConfig(StrictModel):
    """Weights and hyperparameters; defaults are those of ``PHDNetMultiTaskLoss``."""

    lambda_dice: float = 1.0
    lambda_ccm: float = 0.15
    lambda_rrr: float = 0.02
    lambda_weak_mask: float = 0.02
    label_smoothing: float = 0.05
    ccm_margin: float = 0.15
    ccm_real_margin: float = 0.65
    ccm_temp: float = 0.10
    loc_loss_mode: str = "composite"

    @field_validator("loc_loss_mode")
    @classmethod
    def _known_variant(cls, value: str) -> str:
        if value not in LOCALIZATION_VARIANTS:
            raise ValueError(f"unknown loc_loss_mode '{value}'; available: {', '.join(LOCALIZATION_VARIANTS.names())}")
        return value
