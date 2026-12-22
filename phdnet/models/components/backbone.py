"""EdgeNeXt feature pyramid (stages 0-2), split so the phase gate can sit after stage 0."""

from __future__ import annotations

import timm
import torch
import torch.nn as nn


def build_backbone(name: str, pretrained: bool, drop_path_rate: float) -> nn.Module:
    """A requested pretrained backbone either loads or raises; random init is never substituted."""
    backbone = timm.create_model(
        name,
        pretrained=pretrained,
        features_only=True,
        out_indices=(0, 1, 2),
        drop_path_rate=drop_path_rate,
    )
    missing = [attr for attr in ("stem_0", "stem_1", "stages_0", "stages_1", "stages_2") if not hasattr(backbone, attr)]
    if missing:
        raise RuntimeError(f"backbone '{name}' lacks the expected stages: {', '.join(missing)}")
    return backbone


def first_stage(backbone: nn.Module, x: torch.Tensor) -> torch.Tensor:
    return backbone.stages_0(backbone.stem_1(backbone.stem_0(x)))


def later_stages(backbone: nn.Module, s_56: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s_28 = backbone.stages_1(s_56)
    return s_28, backbone.stages_2(s_28)
