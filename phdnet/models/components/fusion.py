"""Dynamic frequency-spatial calibration (DFSC) and the 28->14 bridge."""

from __future__ import annotations

import torch
import torch.nn as nn


class DynamicFreqSpatialCalibration(nn.Module):

    def __init__(self, spatial_dim: int, freq_dim: int, out_dim: int, use_cross_gating: bool = True) -> None:
        super().__init__()
        self.use_cross_gating = use_cross_gating
        self.freq_align = nn.Sequential(
            nn.Conv2d(freq_dim, spatial_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(spatial_dim),
            nn.SiLU(inplace=True),
        )
        if use_cross_gating:
            self.s_to_f_gate = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(spatial_dim, spatial_dim // 4, kernel_size=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(spatial_dim // 4, spatial_dim, kernel_size=1),
                nn.Sigmoid(),
            )
            self.f_to_s_gate = nn.Sequential(
                nn.Conv2d(spatial_dim, 1, kernel_size=3, padding=1, bias=True),
                nn.Sigmoid(),
            )
            self.gamma_s = nn.Parameter(torch.zeros(1, spatial_dim, 1, 1))
            self.gamma_f = nn.Parameter(torch.zeros(1, spatial_dim, 1, 1))

        self.out_proj = nn.Sequential(
            nn.Conv2d(spatial_dim, out_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, groups=out_dim, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.SiLU(inplace=True),
        )

    def forward(self, f_spatial: torch.Tensor, f_freq: torch.Tensor) -> torch.Tensor:
        freq_proj = self.freq_align(f_freq)
        if not self.use_cross_gating:
            return self.out_proj(f_spatial + freq_proj)
        h = (
            f_spatial
            + freq_proj
            + self.gamma_s * (f_spatial * (self.f_to_s_gate(freq_proj) - 0.5))
            + self.gamma_f * (freq_proj * (self.s_to_f_gate(f_spatial) - 0.5))
        )
        return self.out_proj(h)


def build_bridge_28_to_14() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(160, 160, kernel_size=3, stride=2, padding=1, groups=160, bias=False),
        nn.BatchNorm2d(160),
        nn.SiLU(inplace=True),
        nn.Conv2d(160, 352, kernel_size=1, bias=False),
        nn.BatchNorm2d(352),
    )
