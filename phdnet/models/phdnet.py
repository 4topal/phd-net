"""PHD-Net assembled from a :class:`ModelConfig`.

Construction order and attribute names are fixed: they determine seeded initialisation and
the checkpoint keys.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from phdnet.models.components.backbone import build_backbone, first_stage, later_stages
from phdnet.models.components.dct import BlockDCT8x8
from phdnet.models.components.frequency import FREQUENCY_PATHS, FrequencyPath
from phdnet.models.components.fusion import DynamicFreqSpatialCalibration, build_bridge_28_to_14
from phdnet.models.components.heads import build_classifier, build_contrastive_head, build_neck
from phdnet.models.components.localization import LocalizationHead
from phdnet.models.components.phase import PHASE_ESTIMATORS, PhaseAttentionGate
from phdnet.models.config import ModelConfig
from phdnet.models.output import ModelOutput


class PHDNetPreprocessor(nn.Module):
    """Parameter-free input transforms (phase map, block DCT)."""

    def __init__(self, phase: str | None) -> None:
        super().__init__()
        self.qpc = None if phase is None else PHASE_ESTIMATORS.get(phase)()
        self.block_dct = BlockDCT8x8(block_size=8)


def _frequency_path(config: ModelConfig) -> FrequencyPath | None:
    if config.fusion is None:
        return None
    kind = "zero" if config.frequency is None else config.frequency.kind
    return FREQUENCY_PATHS.get(kind)(config.frequency)


class PHDNet(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.preprocessor = PHDNetPreprocessor(config.phase)
        for name, values in (("imagenet_mean", (0.485, 0.456, 0.406)), ("imagenet_std", (0.229, 0.224, 0.225))):
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

        backbone = config.backbone
        self.spatial_backbone = build_backbone(backbone.name, backbone.pretrained, backbone.drop_path_rate)
        c_56, c_28, c_14 = self.spatial_backbone.feature_info.channels()

        self.phase_gate = (
            None if config.phase is None else PhaseAttentionGate(spatial_channels=c_56, qpc_channels=3, hidden_channels=32)
        )

        self.freq_branch = None
        self.classical_extractor = None
        self.frequency_path = _frequency_path(config)
        if self.frequency_path is not None:
            self.frequency_path.attach(self)

        self.dfsc_28 = self.dfsc_14 = self.bridge_28_to_14 = None
        if config.fusion is not None:
            gating = config.fusion.cross_gating
            self.dfsc_28 = DynamicFreqSpatialCalibration(spatial_dim=c_28, freq_dim=96, out_dim=160, use_cross_gating=gating)
            self.dfsc_14 = DynamicFreqSpatialCalibration(spatial_dim=c_14, freq_dim=160, out_dim=352, use_cross_gating=gating)
            self.bridge_28_to_14 = build_bridge_28_to_14()

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.shared_neck = build_neck(c_14 if config.fusion is None else 352)
        self.contrastive_head = (
            None if config.contrastive is None else build_contrastive_head(config.contrastive.embed_dim)
        )
        self.classifier = build_classifier(config.dropout)
        self.localization_head = (
            None
            if config.localization is None
            else LocalizationHead(
                in_dim_14=352, skip_dim_28=160, skip_dim_56=c_56, mid_dim=96, use_edge_guide=config.localization.edge_guide
            )
        )

    def classify_from_pooled(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.shared_neck(pooled))

    def forward(
        self,
        rgb: torch.Tensor,
        qpc_map: torch.Tensor | None = None,
        dct_blocks: torch.Tensor | None = None,
        compute_mask: bool = True,
    ) -> ModelOutput:
        # The order below (phase, DCT, backbone, frequency) fixes the RNG stream in training.
        if self.phase_gate is not None and qpc_map is None:
            qpc_map = self.preprocessor.qpc(rgb)
        if qpc_map is not None and qpc_map.shape[1] == 1:
            qpc_map = qpc_map.repeat(1, 3, 1, 1)
        if self.frequency_path is not None and self.frequency_path.needs_dct_blocks and dct_blocks is None:
            dct_blocks = self.preprocessor.block_dct(rgb)

        s_56 = first_stage(self.spatial_backbone, (rgb - self.imagenet_mean) / self.imagenet_std)
        if self.phase_gate is not None:
            qpc_56 = F.adaptive_max_pool2d(qpc_map, (56, 56)) if qpc_map.shape[-2:] != (56, 56) else qpc_map
            s_56, _ = self.phase_gate(s_56, qpc_56)
        s_28, s_14 = later_stages(self.spatial_backbone, s_56)

        fused_28 = None
        if self.frequency_path is None:
            fused_14 = s_14
            her_global = s_14.new_zeros(rgb.shape[0])
        else:
            f_28, f_14, her_global = self.frequency_path(self, rgb, dct_blocks, s_28, s_14)
            fused_28 = self.dfsc_28(s_28, f_28)
            fused_14 = self.dfsc_14(s_14, f_14) + self.bridge_28_to_14(fused_28)

        pooled = self.global_pool(fused_14).flatten(1)
        neck = self.shared_neck(pooled)
        logits = self.classifier(neck)
        projected = neck if self.contrastive_head is None else self.contrastive_head(neck)

        mask_logits = None
        if compute_mask and self.localization_head is not None:
            mask_logits = self.localization_head(
                fused_14,
                fused_28,
                out_hw=rgb.shape[-2:],
                s_56_gated=s_56,
                # A caller-supplied map is ignored when the model has no phase input.
                qpc_map=qpc_map if self.phase_gate is not None else None,
            )
        return ModelOutput(
            logits=logits,
            embedding=F.normalize(projected, p=2, dim=-1),
            mask_logits=mask_logits,
            her_global=her_global,
            fused_14=fused_14,
            pooled=pooled,
        )
