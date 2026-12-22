"""Model descriptions as composition of parts; ``kind`` selects the architecture family."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field, field_validator, model_validator

from phdnet.config import ConfigError, StrictModel, validate_config
from phdnet.models.components.phase import PHASE_ESTIMATORS
from phdnet.registry import Registry


class BackboneConfig(StrictModel):
    name: Literal["edgenext_x_small"] = "edgenext_x_small"
    pretrained: bool = True
    drop_path_rate: float = Field(0.1, ge=0.0, lt=1.0)


class _BandConfig(StrictModel):
    low_max: int = 3
    mid_max: int = 8

    @model_validator(mode="after")
    def _ordered_bands(self):
        if not 0 <= self.low_max < self.mid_max < 14:
            raise ValueError(f"need 0 <= low_max < mid_max < 14, got {self.low_max}, {self.mid_max}")
        return self


class LFGConfig(_BandConfig):
    kind: Literal["lfg"] = "lfg"
    freq_drop_prob: float = Field(0.20, ge=0.0, lt=1.0)
    disable_her: bool = False


class ClassicalConfig(_BandConfig):
    kind: Literal["classical"] = "classical"


FrequencyConfig = Annotated[LFGConfig | ClassicalConfig, Field(discriminator="kind")]


class FusionConfig(StrictModel):
    cross_gating: bool = True


class ContrastiveConfig(StrictModel):
    embed_dim: int = Field(128, gt=0)


class LocalizationConfig(StrictModel):
    edge_guide: bool = True


class ModelConfig(StrictModel):
    """PHD-Net. The defaults are the full model; ``null`` removes a part."""

    kind: Literal["phdnet"] = "phdnet"
    backbone: BackboneConfig = BackboneConfig()
    phase: str | None = "quaternion"
    frequency: FrequencyConfig | None = LFGConfig()
    fusion: FusionConfig | None = FusionConfig()
    contrastive: ContrastiveConfig | None = ContrastiveConfig()
    localization: LocalizationConfig | None = LocalizationConfig()
    dropout: float = Field(0.2, ge=0.0, lt=1.0)

    @field_validator("phase")
    @classmethod
    def _known_phase(cls, value: str | None) -> str | None:
        if value is not None and value not in PHASE_ESTIMATORS:
            raise ValueError(f"unknown phase estimator '{value}'; available: {', '.join(PHASE_ESTIMATORS.names())}")
        return value

    @model_validator(mode="after")
    def _supported_composition(self):
        # Fusion is what consumes the extra inputs; without it only the plain backbone baseline exists.
        if self.fusion is None:
            parts = ("phase", "frequency", "contrastive", "localization")
            present = [name for name in parts if getattr(self, name) is not None]
            if present:
                raise ValueError(f"without fusion (baseline) these must be null: {', '.join(present)}")
        else:
            absent = [name for name in ("contrastive", "localization") if getattr(self, name) is None]
            if absent:
                raise ValueError(f"with fusion these are required: {', '.join(absent)}")
        return self

    def weights_from_file(self) -> ModelConfig:
        """Same architecture without fetching ImageNet weights, for loading a checkpoint."""
        return self.model_copy(update={"backbone": self.backbone.model_copy(update={"pretrained": False})})


class Meso4Config(StrictModel):
    kind: Literal["meso4"] = "meso4"
    image_size: int = Field(224, gt=0, multiple_of=32)
    dropout: float = Field(0.5, ge=0.0, lt=1.0)

    def weights_from_file(self) -> Meso4Config:
        return self


AnyModelConfig = ModelConfig | Meso4Config

MODEL_CONFIGS: Registry[type[StrictModel]] = Registry("model kind")
MODEL_CONFIGS.register("phdnet")(ModelConfig)
MODEL_CONFIGS.register("meso4")(Meso4Config)


def parse_model_config(data: dict[str, Any]) -> AnyModelConfig:
    if "kind" not in data:
        raise ConfigError(f"model config needs a 'kind' key; available: {', '.join(MODEL_CONFIGS.names())}")
    return validate_config(MODEL_CONFIGS.get(data["kind"]), data)
