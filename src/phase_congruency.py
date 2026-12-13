from __future__ import annotations

import math
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_log_gabor_bank(
    height: int,
    width: int,
    n_scales: int = 4,
    n_orientations: int = 6,
    min_wavelength: float = 3.0,
    mult: float = 2.1,
    sigma_on_f: float = 0.55,
    d_theta_on_sigma: float = 1.2,
    lp_cutoff: float = 0.45,
    lp_order: int = 15,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    fy = torch.fft.fftfreq(height, device=device, dtype=dtype)
    fx = torch.fft.fftfreq(width, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(fy, fx, indexing="ij")

    radius = torch.sqrt(grid_x.square() + grid_y.square())
    radius_safe = radius.clone()
    radius_safe[0, 0] = 1.0

    theta = torch.atan2(-grid_y, grid_x)

    lowpass = 1.0 / (1.0 + (radius / lp_cutoff).pow(2 * lp_order))

    log_sigma = math.log(sigma_on_f)
    radial_filters = []
    for s in range(n_scales):
        wavelength = min_wavelength * (mult ** s)
        f0 = 1.0 / wavelength
        log_rad = torch.log(radius_safe / f0)
        rad = torch.exp(-(log_rad.square()) / (2.0 * log_sigma * log_sigma)) * lowpass
        rad[0, 0] = 0.0
        radial_filters.append(rad)
    radial_stack = torch.stack(radial_filters, dim=0)

    theta_sigma = math.pi / (n_orientations * d_theta_on_sigma)
    angular_filters = []
    for o in range(n_orientations):
        angle = o * math.pi / n_orientations
        ds = torch.sin(theta) * math.cos(angle) - torch.cos(theta) * math.sin(angle)
        dc = torch.cos(theta) * math.cos(angle) + torch.sin(theta) * math.sin(angle)
        dtheta = torch.atan2(ds, dc).abs()
        ang = 2.0 * torch.exp(-(dtheta.square()) / (2.0 * theta_sigma * theta_sigma))
        angular_filters.append(ang)
    angular_stack = torch.stack(angular_filters, dim=0)

    bank = radial_stack.unsqueeze(1) * angular_stack.unsqueeze(0)
    return bank


def _compute_frequency_spread_weight(
    amp_scale: torch.Tensor,
    cut_off: float = 0.5,
    gain: float = 10.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    scale_dim = -4
    n_scales = amp_scale.shape[scale_dim]
    sum_a = amp_scale.sum(dim=scale_dim)
    max_a = amp_scale.amax(dim=scale_dim)
    width_spread = (sum_a / (max_a + eps) - 1.0) / max(n_scales - 1, 1)
    return 1.0 / (1.0 + torch.exp(gain * (cut_off - width_spread)))


def _kovesi_channel_stats(
    even: torch.Tensor,
    odd: torch.Tensor,
    mult: float = 2.1,
    k_noise: float = 2.0,
    cut_off: float = 0.5,
    gain: float = 10.0,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    is_5d = even.ndim == 5
    if is_5d:
        even = even.unsqueeze(1)
        odd = odd.unsqueeze(1)

    _, _, n_scales, _, _, _ = even.shape
    amp = torch.sqrt(even.square() + odd.square() + eps * eps)

    sum_e = even.sum(dim=2)
    sum_o = odd.sum(dim=2)
    sum_a = amp.sum(dim=2)

    mean_norm = torch.sqrt(sum_e.square() + sum_o.square() + eps * eps)
    mean_e = sum_e / mean_norm
    mean_o = sum_o / mean_norm

    dot = even * mean_e.unsqueeze(2) + odd * mean_o.unsqueeze(2)
    cross = (even * mean_o.unsqueeze(2) - odd * mean_e.unsqueeze(2)).abs()
    energy_per_scale = dot - cross
    energy_orient = energy_per_scale.sum(dim=2)

    amp_s0 = amp[:, :, 0, :, ::2, ::2].flatten(start_dim=3)
    median_s0 = amp_s0.median(dim=-1).values
    tau = median_s0 / math.sqrt(math.log(4.0))
    total_tau = tau * (1.0 - (1.0 / mult) ** n_scales) / (1.0 - (1.0 / mult))
    mean_noise = total_tau * math.sqrt(math.pi / 2.0)
    sigma_noise = total_tau * math.sqrt((4.0 - math.pi) / 2.0)
    threshold = (mean_noise + k_noise * sigma_noise).unsqueeze(-1).unsqueeze(-1)

    energy_thresh = F.relu(energy_orient - threshold)
    weight = _compute_frequency_spread_weight(amp, cut_off=cut_off, gain=gain, eps=eps)

    if is_5d:
        return (
            energy_thresh.squeeze(1),
            weight.squeeze(1),
            sum_a.squeeze(1),
            amp.squeeze(1),
            energy_orient.squeeze(1),
            threshold.squeeze(1),
        )

    return energy_thresh, weight, sum_a, amp, energy_orient, threshold


def _kovesi_pc_from_quadrature(
    even: torch.Tensor,
    odd: torch.Tensor,
    mult: float = 2.1,
    k_noise: float = 2.0,
    cut_off: float = 0.5,
    gain: float = 10.0,
    eps: float = 1e-4,
) -> torch.Tensor:
    energy_thresh, weight, sum_a, _, _, _ = _kovesi_channel_stats(
        even, odd, mult=mult, k_noise=k_noise, cut_off=cut_off, gain=gain, eps=eps
    )
    orient_dim = -3
    weighted_energy = weight * energy_thresh
    pc = weighted_energy.sum(dim=orient_dim, keepdim=True) / (sum_a.sum(dim=orient_dim, keepdim=True) + eps)
    return pc.clamp(0.0, 1.0)


class MonochromePhaseCongruency(nn.Module):

    def __init__(
        self,
        n_scales: int = 4,
        n_orientations: int = 6,
        min_wavelength: float = 3.0,
        mult: float = 2.1,
        sigma_on_f: float = 0.55,
        k_noise: float = 2.0,
        cut_off: float = 0.5,
        gain: float = 10.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.n_scales = n_scales
        self.n_orientations = n_orientations
        self.min_wavelength = min_wavelength
        self.mult = mult
        self.sigma_on_f = sigma_on_f
        self.k_noise = k_noise
        self.cut_off = cut_off
        self.gain = gain
        self.eps = eps
        self._cached_bank: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}

    def _get_bank(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (h, w, str(device), dtype)
        if key not in self._cached_bank:
            self._cached_bank[key] = _build_log_gabor_bank(
                height=h,
                width=w,
                n_scales=self.n_scales,
                n_orientations=self.n_orientations,
                min_wavelength=self.min_wavelength,
                mult=self.mult,
                sigma_on_f=self.sigma_on_f,
                device=device,
                dtype=dtype,
            )
        return self._cached_bank[key]

    @torch.no_grad()
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        orig_dtype = image.dtype
        x = image.float()
        if x.shape[1] == 3:
            x = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        elif x.shape[1] != 1:
            raise ValueError(f"Beklenen kanal sayısı 1 veya 3, alınan: {x.shape[1]}")

        _, _, h, w = x.shape
        bank = self._get_bank(h, w, x.device, x.dtype)
        img_fft = torch.fft.fft2(x)
        resp = torch.fft.ifft2(img_fft.unsqueeze(2) * bank.unsqueeze(0))
        pc = _kovesi_pc_from_quadrature(
            resp.real,
            resp.imag,
            mult=self.mult,
            k_noise=self.k_noise,
            cut_off=self.cut_off,
            gain=self.gain,
            eps=self.eps,
        )
        return pc.to(orig_dtype)


class QuaternionPhaseCongruency(nn.Module):

    def __init__(
        self,
        n_scales: int = 4,
        n_orientations: int = 6,
        min_wavelength: float = 3.0,
        mult: float = 2.1,
        sigma_on_f: float = 0.55,
        k_noise: float = 2.0,
        cut_off: float = 0.5,
        gain: float = 10.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.n_scales = n_scales
        self.n_orientations = n_orientations
        self.min_wavelength = min_wavelength
        self.mult = mult
        self.sigma_on_f = sigma_on_f
        self.k_noise = k_noise
        self.cut_off = cut_off
        self.gain = gain
        self.eps = eps
        self._cached_bank: Dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}

    def _get_bank(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (h, w, str(device), dtype)
        if key not in self._cached_bank:
            self._cached_bank[key] = _build_log_gabor_bank(
                height=h,
                width=w,
                n_scales=self.n_scales,
                n_orientations=self.n_orientations,
                min_wavelength=self.min_wavelength,
                mult=self.mult,
                sigma_on_f=self.sigma_on_f,
                device=device,
                dtype=dtype,
            )
        return self._cached_bank[key]

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError(f"Beklenen girdi boyutu (B, 3, H, W), alınan: {tuple(rgb.shape)}")

        orig_dtype = rgb.dtype
        x = rgb.float()
        b, _, h, w = x.shape
        bank = self._get_bank(h, w, x.device, x.dtype)

        inv_sqrt3 = 1.0 / math.sqrt(3.0)
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        inv_sqrt6 = 1.0 / math.sqrt(6.0)

        l_ch = (x[:, 0] + x[:, 1] + x[:, 2]) * inv_sqrt3
        c1_ch = (x[:, 0] - x[:, 1]) * inv_sqrt2
        c2_ch = (x[:, 0] + x[:, 1] - 2.0 * x[:, 2]) * inv_sqrt6
        lc1c2 = torch.stack([l_ch, c1_ch, c2_ch], dim=1)

        lc1c2_fft = torch.fft.fft2(lc1c2)
        resp = torch.fft.ifft2(
            lc1c2_fft.unsqueeze(2).unsqueeze(3) * bank.unsqueeze(0).unsqueeze(0)
        )
        e_lc1c2 = resp.real
        o_lc1c2 = resp.imag

        (
            energy_thresh,
            _,
            _,
            amp_lc1c2,
            _,
            _,
        ) = _kovesi_channel_stats(
            e_lc1c2,
            o_lc1c2,
            mult=self.mult,
            k_noise=self.k_noise,
            cut_off=self.cut_off,
            gain=self.gain,
            eps=self.eps,
        )

        thresh_l = energy_thresh[:, 0]
        thresh_c1 = energy_thresh[:, 1]
        thresh_c2 = energy_thresh[:, 2]

        amp_q_scale = torch.sqrt(
            amp_lc1c2[:, 0].square() + amp_lc1c2[:, 1].square() + amp_lc1c2[:, 2].square()
        )
        amp_chrom_scale = torch.sqrt(
            amp_lc1c2[:, 1].square() + amp_lc1c2[:, 2].square()
        )

        w_joint_o = _compute_frequency_spread_weight(
            amp_q_scale, cut_off=self.cut_off, gain=self.gain, eps=self.eps
        )
        w_chrom_o = _compute_frequency_spread_weight(
            amp_chrom_scale, cut_off=self.cut_off, gain=self.gain, eps=self.eps
        )

        joint_energy_o = torch.sqrt(
            thresh_l.square() + thresh_c1.square() + thresh_c2.square()
        )
        num_joint = (w_joint_o * joint_energy_o).sum(dim=1, keepdim=True)
        den_joint = amp_q_scale.sum(dim=(1, 2)).unsqueeze(1) + self.eps
        qpc_joint = (num_joint / den_joint).clamp(0.0, 1.0)

        chrom_energy_o = torch.sqrt(thresh_c1.square() + thresh_c2.square())
        num_chrom = (w_chrom_o * chrom_energy_o).sum(dim=1, keepdim=True)
        den_chrom = amp_chrom_scale.sum(dim=(1, 2)).unsqueeze(1) + self.eps
        qpc_chrom = (num_chrom / den_chrom).clamp(0.0, 1.0)

        e_l = e_lc1c2[:, 0]
        e_c1 = e_lc1c2[:, 1]
        e_c2 = e_lc1c2[:, 2]

        e_r = e_l * inv_sqrt3 + e_c1 * inv_sqrt2 + e_c2 * inv_sqrt6
        e_g = e_l * inv_sqrt3 - e_c1 * inv_sqrt2 + e_c2 * inv_sqrt6
        e_b = e_l * inv_sqrt3 - 2.0 * e_c2 * inv_sqrt6
        e_rgb = torch.stack([e_r, e_g, e_b], dim=1)

        o_l = o_lc1c2[:, 0]
        o_c1 = o_lc1c2[:, 1]
        o_c2 = o_lc1c2[:, 2]

        o_r = o_l * inv_sqrt3 + o_c1 * inv_sqrt2 + o_c2 * inv_sqrt6
        o_g = o_l * inv_sqrt3 - o_c1 * inv_sqrt2 + o_c2 * inv_sqrt6
        o_b = o_l * inv_sqrt3 - 2.0 * o_c2 * inv_sqrt6
        o_rgb = torch.stack([o_r, o_g, o_b], dim=1)

        ch_energy = e_rgb.square() + o_rgb.square() + self.eps * self.eps
        ch_amp = torch.sqrt(ch_energy)

        cos2 = (e_rgb.square() - o_rgb.square()) / ch_energy
        sin2 = (2.0 * e_rgb * o_rgb) / ch_energy

        w_c = ch_amp / (ch_amp.sum(dim=1, keepdim=True) + self.eps)
        mean_cos2 = (w_c * cos2).sum(dim=1)
        mean_sin2 = (w_c * sin2).sum(dim=1)

        mean_vec_len = torch.sqrt(mean_cos2.square() + mean_sin2.square() + self.eps * self.eps).clamp(0.0, 1.0)
        axial_dispersion = 1.0 - mean_vec_len

        energy_gate = amp_chrom_scale / (amp_q_scale + 0.05)
        weighted_disp = axial_dispersion * energy_gate * amp_q_scale
        disp_num = weighted_disp.sum(dim=(1, 2))
        disp_den = amp_q_scale.sum(dim=(1, 2)) + self.eps
        delta_phi_chrom = (disp_num / disp_den).unsqueeze(1).clamp(0.0, 1.0)

        out = torch.cat([qpc_joint, qpc_chrom, delta_phi_chrom], dim=1)
        return out.to(orig_dtype)

    @staticmethod
    def summary_map(qpc_tensor: torch.Tensor) -> torch.Tensor:
        combined = 0.50 * qpc_tensor[:, 0:1] + 0.25 * qpc_tensor[:, 1:2] + 0.25 * qpc_tensor[:, 2:3]
        return combined.clamp(0.0, 1.0)


class PhaseAttentionGate(nn.Module):

    def __init__(self, spatial_channels: int, qpc_channels: int = 3, hidden_channels: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(qpc_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, groups=hidden_channels, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, spatial_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, spatial_feat: torch.Tensor, qpc_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if qpc_map.shape[-2:] != spatial_feat.shape[-2:]:
            h_q, w_q = qpc_map.shape[-2:]
            h_s, w_s = spatial_feat.shape[-2:]
            if h_q == 2 * h_s and w_q == 2 * w_s:
                qpc_resized = F.max_pool2d(qpc_map, kernel_size=2, stride=2)
            else:
                qpc_resized = F.adaptive_max_pool2d(qpc_map, (h_s, w_s))
        else:
            qpc_resized = qpc_map

        attn_mask = self.encoder(qpc_resized)
        gated_feat = spatial_feat * (1.0 + self.alpha * attn_mask)
        return gated_feat, attn_mask


def compute_qpc_numpy(rgb_uint8: np.ndarray, device: str = "cpu") -> Tuple[np.ndarray, np.ndarray]:
    tensor = torch.from_numpy(rgb_uint8).permute(2, 0, 1).unsqueeze(0).float().div(255.0).to(device)
    mono_mod = MonochromePhaseCongruency().to(device)
    qpc_mod = QuaternionPhaseCongruency().to(device)
    mono = mono_mod(tensor).squeeze(0).squeeze(0).cpu().numpy()
    qpc = qpc_mod(tensor).squeeze(0).permute(1, 2, 0).cpu().numpy()
    return mono, qpc


if __name__ == "__main__":
    print("=== phase_congruency.py Doğrulama ve Test Modu ===")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {dev}")

    h, w = 224, 224
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, h, device=dev),
        torch.linspace(-1.0, 1.0, w, device=dev),
        indexing="ij",
    )

    step_x = (xx >= 0.0).float()
    r_iso = 0.2 + 0.6 * step_x
    g_iso = 0.8 - 0.6 * step_x
    b_iso = torch.full_like(step_x, 0.5)
    iso_img = torch.stack([r_iso, g_iso, b_iso], dim=0).unsqueeze(0)

    qpc_calc = QuaternionPhaseCongruency().to(dev)
    qpc_iso = qpc_calc(iso_img)

    assert not torch.isnan(qpc_iso).any(), "HATA: İzolüminant sınırda QPC NaN üretti!"
    assert not torch.isinf(qpc_iso).any(), "HATA: İzolüminant sınırda QPC Inf üretti!"
    assert qpc_iso[0, 0].max().item() > 0.05, f"HATA: qpc_joint pozitif olmalı, alınan: {qpc_iso[0, 0].max().item()}"
    assert qpc_iso[0, 1].max().item() > 0.05, f"HATA: qpc_chrom pozitif olmalı, alınan: {qpc_iso[0, 1].max().item()}"
    print(
        f"[OK] Test (a) İzolüminant Sınır: NaN/Inf yok | "
        f"qpc_joint maks={qpc_iso[0, 0].max().item():.4f}, "
        f"qpc_chrom maks={qpc_iso[0, 1].max().item():.4f}"
    )

    step_center = (xx >= 0.0).float()
    opp_r = 0.2 + 0.6 * step_center
    opp_g = 0.8 - 0.6 * step_center
    opp_b = 0.2 + 0.6 * step_center
    img_opp_aligned = torch.stack([opp_r, opp_g, opp_b], dim=0)

    step_r_shifted = (xx >= -0.05).float()
    step_b_shifted = (xx >= 0.05).float()
    shift_r = 0.2 + 0.6 * step_r_shifted
    shift_g = 0.2 + 0.6 * step_center
    shift_b = 0.2 + 0.6 * step_b_shifted
    img_shifted = torch.stack([shift_r, shift_g, shift_b], dim=0)

    test_b_batch = torch.stack([img_opp_aligned, img_shifted], dim=0)
    qpc_test_b = qpc_calc(test_b_batch)

    disp_opp = float(qpc_test_b[0, 2].mean().item())
    disp_shifted = float(qpc_test_b[1, 2].mean().item())
    print(
        f"[OK] Test (b) Eksenel Faz Dispersiyonu: zıt-polariteli hizalı={disp_opp:.5f} < "
        f"kaymalı sınır={disp_shifted:.5f}"
    )
    assert disp_shifted > disp_opp, (
        f"HATA: Kaymalı sınırda dispersiyon ({disp_shifted:.5f}) zıt-polariteli hizalı kenardan "
        f"({disp_opp:.5f}) yüksek olmalıdır!"
    )

    gate = PhaseAttentionGate(spatial_channels=48, qpc_channels=3).to(dev)
    dummy_stem = torch.randn(2, 48, 112, 112, device=dev, requires_grad=True)
    gated_out, attn_mask = gate(dummy_stem, qpc_test_b)

    loss = gated_out.mean()
    loss.backward()

    assert dummy_stem.grad is not None and gate.alpha.grad is not None, "HATA: Gradyan akışı başarısız!"
    assert tuple(gated_out.shape) == (2, 48, 112, 112), f"HATA: Beklenmeyen gated boyutu: {gated_out.shape}"
    assert tuple(attn_mask.shape) == (2, 48, 112, 112), f"HATA: Beklenmeyen attn_mask boyutu: {attn_mask.shape}"
    print(
        f"[OK] Test (c) PhaseAttentionGate: Çıktı boyutu {tuple(gated_out.shape)} | "
        f"stem_grad_norm={dummy_stem.grad.norm().item():.4f}, "
        f"alpha_grad={gate.alpha.grad.item():.4f}"
    )

    mono_pc = MonochromePhaseCongruency().to(dev)
    mono_out = mono_pc(test_b_batch)
    assert not torch.isnan(mono_out).any(), "HATA: Monokrom PC NaN üretti!"
    print(
        f"[OK] Test (d) Monokrom Kovesi PC: Çıktı boyutu {tuple(mono_out.shape)} | "
        f"min={mono_out.min():.4f}, max={mono_out.max():.4f}"
    )

    print("=== Tüm testler başarıyla geçti! ===")
