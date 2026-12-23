"""Localization decoder producing the manipulation mask logits."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalizationHead(nn.Module):

    def __init__(
        self,
        in_dim_14: int,
        skip_dim_28: int,
        skip_dim_56: int = 32,
        mid_dim: int = 96,
        use_edge_guide: bool = True,
    ) -> None:
        super().__init__()
        self.use_edge_guide = use_edge_guide
        self.up_14_to_28 = nn.Sequential(
            nn.Conv2d(in_dim_14, mid_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_dim),
            nn.SiLU(inplace=True),
        )
        self.fuse_28 = nn.Sequential(
            nn.Conv2d(mid_dim + skip_dim_28, mid_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1, groups=mid_dim, bias=False),
            nn.BatchNorm2d(mid_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid_dim, mid_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_dim),
            nn.SiLU(inplace=True),
        )
        self.skip_56_proj = nn.Sequential(
            nn.Conv2d(skip_dim_56, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
        )
        self.decode_56 = nn.Sequential(
            nn.Conv2d(mid_dim + 32, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
            nn.Conv2d(48, 48, kernel_size=3, padding=1, groups=48, bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(inplace=True),
        )
        self.decode_112 = nn.Sequential(
            nn.Conv2d(48, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        if use_edge_guide:
            self.edge_guide = nn.Sequential(
                nn.Conv2d(3, 24, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(24),
                nn.Sigmoid(),
            )
        else:
            self.edge_guide = None
        self.final_conv = nn.Conv2d(24, 1, kernel_size=1, bias=True)

    def forward(
        self,
        fused_14: torch.Tensor,
        fused_28: torch.Tensor,
        out_hw: tuple[int, int],
        s_56_gated: torch.Tensor | None = None,
        qpc_map: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = F.interpolate(self.up_14_to_28(fused_14), size=fused_28.shape[-2:], mode="bilinear", align_corners=False)
        x = self.fuse_28(torch.cat([x, fused_28], dim=1))
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        s56 = (
            self.skip_56_proj(s_56_gated)
            if s_56_gated is not None
            else x.new_zeros(x.shape[0], 32, x.shape[2], x.shape[3])
        )
        x = self.decode_56(torch.cat([x, s56], dim=1))
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        feat_112 = self.decode_112(x)
        if self.use_edge_guide and self.edge_guide is not None and qpc_map is not None:
            qpc_112 = F.adaptive_max_pool2d(qpc_map, feat_112.shape[-2:])
            feat_112 = feat_112 * (1.0 + self.edge_guide(qpc_112))
        logits_112 = self.final_conv(feat_112)
        return F.interpolate(logits_112, size=out_hw, mode="bilinear", align_corners=False)
