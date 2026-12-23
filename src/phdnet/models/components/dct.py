"""Block DCT and the harmonic energy ratio computed from its frequency bands."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _create_dct_matrix(block_size: int = 8, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    u = torch.arange(block_size, dtype=dtype).unsqueeze(1)
    x = torch.arange(block_size, dtype=dtype).unsqueeze(0)
    dct = torch.cos(math.pi * (2.0 * x + 1.0) * u / (2.0 * block_size))
    dct[0, :] *= math.sqrt(1.0 / block_size)
    dct[1:, :] *= math.sqrt(2.0 / block_size)
    return dct


def build_dct_band_masks(
    low_max: int = 3,
    mid_max: int = 8,
    include_dc: bool = False,
    block_size: int = 8,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_freq = 2 * (block_size - 1)
    if not (0 <= low_max < mid_max < max_freq):
        raise ValueError(
            f"invalid band limits: need 0 <= low_max ({low_max}) < mid_max ({mid_max}) < {max_freq}"
        )

    u = torch.arange(block_size, device=device).unsqueeze(1)
    v = torch.arange(block_size, device=device).unsqueeze(0)
    freq_idx = u + v

    low_min = 0 if include_dc else 1
    low_mask = ((freq_idx >= low_min) & (freq_idx <= low_max)).to(dtype)
    mid_mask = ((freq_idx > low_max) & (freq_idx <= mid_max)).to(dtype)
    high_mask = (freq_idx > mid_max).to(dtype)
    return low_mask, mid_mask, high_mask


class BlockDCT8x8(nn.Module):

    def __init__(self, block_size: int = 8) -> None:
        super().__init__()
        self.block_size = block_size
        self.register_buffer("dct_mat", _create_dct_matrix(block_size), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bs = self.block_size
        _, _, h, w = x.shape
        pad_h = (bs - (h % bs)) % bs
        pad_w = (bs - (w % bs)) % bs
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        b, c, hp, wp = x.shape
        hb, wb = hp // bs, wp // bs
        blocks = x.view(b, c, hb, bs, wb, bs).permute(0, 1, 2, 4, 3, 5).contiguous()
        dct_mat = self.dct_mat.to(dtype=x.dtype, device=x.device)
        return torch.einsum("ux,bcijxy,vy->bcijuv", dct_mat, blocks, dct_mat)

    def inverse(self, dct_blocks: torch.Tensor) -> torch.Tensor:
        bs = self.block_size
        b, c, hb, wb, _, _ = dct_blocks.shape
        dct_mat = self.dct_mat.to(dtype=dct_blocks.dtype, device=dct_blocks.device)
        spatial_blocks = torch.einsum("ux,bcijuv,vy->bcijxy", dct_mat, dct_blocks, dct_mat)
        return spatial_blocks.permute(0, 1, 2, 4, 3, 5).contiguous().view(b, c, hb * bs, wb * bs)


class HarmonicEnergyRatio(nn.Module):

    def __init__(
        self,
        low_max: int = 3,
        mid_max: int = 8,
        include_dc: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.low_max = low_max
        self.mid_max = mid_max
        self.include_dc = include_dc
        self.eps = eps
        self.block_dct = BlockDCT8x8(block_size=8)

        low_m, mid_m, high_m = build_dct_band_masks(
            low_max=low_max, mid_max=mid_max, include_dc=include_dc, block_size=8
        )
        self.register_buffer("low_mask", low_m, persistent=False)
        self.register_buffer("mid_mask", mid_m, persistent=False)
        self.register_buffer("high_mask", high_m, persistent=False)

    def compute_from_dct_blocks(self, dct_blocks: torch.Tensor) -> dict[str, torch.Tensor]:
        abs_dct = dct_blocks.abs()
        low_m = self.low_mask.to(dtype=abs_dct.dtype, device=abs_dct.device)
        mid_m = self.mid_mask.to(dtype=abs_dct.dtype, device=abs_dct.device)
        high_m = self.high_mask.to(dtype=abs_dct.dtype, device=abs_dct.device)

        low_energy = (abs_dct * low_m).sum(dim=(-2, -1))
        mid_energy = (abs_dct * mid_m).sum(dim=(-2, -1))
        high_energy = (abs_dct * high_m).sum(dim=(-2, -1))

        her_map = torch.log1p(mid_energy) - torch.log1p(low_energy)
        her_global = torch.log1p(mid_energy.sum(dim=(1, 2, 3))) - torch.log1p(low_energy.sum(dim=(1, 2, 3)))
        mean_abs_spectrum = abs_dct.mean(dim=(2, 3))

        return {
            "her_map": her_map,
            "her_global": her_global,
            "low_energy": low_energy,
            "mid_energy": mid_energy,
            "high_energy": high_energy,
            "mean_abs_spectrum": mean_abs_spectrum,
        }

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        dct_blocks = self.block_dct(image)
        out = self.compute_from_dct_blocks(dct_blocks)
        out["dct_blocks"] = dct_blocks
        return out
