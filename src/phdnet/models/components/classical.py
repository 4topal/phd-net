"""Fixed (non-learned) frequency descriptors: FFT azimuthal profile and DCT band statistics."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from phdnet.models.components.dct import HarmonicEnergyRatio


class ClassicalFrequencyExtractor(nn.Module):

    def __init__(
        self,
        n_radial_bins: int = 64,
        low_max: int = 3,
        mid_max: int = 8,
        include_dc: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.n_radial_bins = n_radial_bins
        self.eps = eps
        self.her_calc = HarmonicEnergyRatio(
            low_max=low_max, mid_max=mid_max, include_dc=include_dc, eps=eps
        )
        self._cached_bin_idx: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_radial_bins(self, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = f"{h}x{w}_{device}"
        if key not in self._cached_bin_idx:
            cy, cx = h // 2, w // 2
            yy, xx = torch.meshgrid(
                torch.arange(h, device=device, dtype=torch.float32) - cy,
                torch.arange(w, device=device, dtype=torch.float32) - cx,
                indexing="ij",
            )
            max_r = float(np.hypot(cy, cx))
            norm_r = torch.sqrt(xx.square() + yy.square()) / max(max_r, 1.0)
            bin_idx = torch.clamp((norm_r * self.n_radial_bins).long(), 0, self.n_radial_bins - 1).view(-1)
            counts = torch.bincount(bin_idx, minlength=self.n_radial_bins).float().clamp(min=1.0)
            self._cached_bin_idx[key] = (bin_idx, counts)
        return self._cached_bin_idx[key]

    @torch.no_grad()
    def extract_fft_azimuthal_profile(self, rgb: torch.Tensor) -> torch.Tensor:
        gray = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        b, h, w = gray.shape
        fft2 = torch.fft.fftshift(torch.fft.fft2(gray.float()), dim=(-2, -1))
        log_mag = torch.log1p(fft2.abs()).view(b, -1)

        bin_idx, counts = self._get_radial_bins(h, w, rgb.device)
        profile = torch.zeros(b, self.n_radial_bins, device=rgb.device, dtype=torch.float32)
        profile.scatter_add_(1, bin_idx.unsqueeze(0).expand(b, -1), log_mag)
        profile = profile / counts.unsqueeze(0)

        profile = profile / (profile[:, 0:1] + self.eps)
        return profile

    @torch.no_grad()
    def extract_dct_band_statistics(self, rgb: torch.Tensor) -> torch.Tensor:
        stats = self.her_calc(rgb.float())
        low_l = torch.log1p(stats["low_energy"])
        mid_l = torch.log1p(stats["mid_energy"])
        high_l = torch.log1p(stats["high_energy"])
        her_m = stats["her_map"]
        hfer = stats["high_energy"].sum(dim=(-2, -1)) / (stats["low_energy"].sum(dim=(-2, -1)) + self.eps)

        feats = torch.cat(
            [
                low_l.mean(dim=(-2, -1)),
                low_l.std(dim=(-2, -1)),
                mid_l.mean(dim=(-2, -1)),
                mid_l.std(dim=(-2, -1)),
                high_l.mean(dim=(-2, -1)),
                high_l.std(dim=(-2, -1)),
                her_m.mean(dim=(-2, -1)),
                her_m.std(dim=(-2, -1)),
                hfer,
            ],
            dim=1,
        )
        return feats

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor) -> dict[str, torch.Tensor]:
        fft_prof = self.extract_fft_azimuthal_profile(rgb)
        dct_stat = self.extract_dct_band_statistics(rgb)
        combined = torch.cat([fft_prof, dct_stat], dim=1)
        return {
            "fft_azimuthal_profile": fft_prof,
            "dct_band_stats": dct_stat,
            "combined_features": combined,
        }
