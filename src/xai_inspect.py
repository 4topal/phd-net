"""PHD-Net Phase 1 XAI Inspection & Causal Attribution Diagnostic Suite.

Inspects what a trained PHD-Net checkpoint looks at when making real/fake decisions
across FF++ (c23/c40), unseen manipulations (FaceShifter, DeepFakeDetection, actors),
and cross-dataset Celeb-DF v2.

Diagnostics implemented:
  1. LayerCAM on `fused_14` (captured at `model.global_pool` input)
  2. PHDA Spatial vs Harmonic Jacobian Energy Ratio & split LayerCAMs (`dfsc_14.fuse[0]`)
  3. Central-face vs outer-border energy ratio, inside-GT-mask energy ratio, Pointing Game
  4. Spatial Pearson correlation between LayerCAM and predicted localization mask
  5. DCT 3-band causal attribution (delta_low, delta_mid, delta_high)
  6. Gaussian-blur (sigma=11) Deletion & Insertion AUC
  7. Adebayo parameter-randomization sanity check
  8. Publication-style 6-column diagnostic panels saved under `<out_dir>/panels/`
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure src/ is importable regardless of working directory
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import DeepfakeFaceDataset, parse_celebdf_test_list
from phasefreq_net import PHDNet

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phdnet.xai_inspect")


# ==============================================================================
# Helpers: Numerics, Correlation, AUC, Randomization
# ==============================================================================

def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(trapz_fn(y, x))


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.reshape(-1).astype(np.float64)
    b_f = b.reshape(-1).astype(np.float64)
    a_c = a_f - a_f.mean()
    b_c = b_f - b_f.mean()
    denom = np.sqrt((a_c * a_c).sum() * (b_c * b_c).sum())
    if denom < 1e-12:
        return 0.0
    return float((a_c * b_c).sum() / denom)


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    try:
        from scipy.stats import spearmanr
        res = spearmanr(a.reshape(-1), b.reshape(-1))
        val = float(res.statistic if hasattr(res, "statistic") else res[0])
        return 0.0 if np.isnan(val) else val
    except Exception:
        # Pure-numpy rank correlation fallback
        a_f = a.reshape(-1).astype(np.float64)
        b_f = b.reshape(-1).astype(np.float64)
        ra = np.argsort(np.argsort(a_f)).astype(np.float64)
        rb = np.argsort(np.argsort(b_f)).astype(np.float64)
        return _pearson_corr(ra, rb)


def _minmax_norm(arr: np.ndarray) -> np.ndarray:
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def _mean_or_none(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    return round(float(np.mean(vals)), 4)


def _std_or_none(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    return round(float(np.std(vals)), 4)


def _reinit_module(module: nn.Module) -> None:
    """Re-initializes parameters of a module for Adebayo sanity check."""
    for m in module.modules():
        if hasattr(m, "reset_parameters") and callable(m.reset_parameters):
            m.reset_parameters()
        else:
            for p in m.parameters(recurse=False):
                if p.dim() >= 2:
                    nn.init.kaiming_normal_(p)
                else:
                    nn.init.zeros_(p)


# ==============================================================================
# Model Loading
# ==============================================================================

def load_phdnet_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> PHDNet:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info("Loading checkpoint: %s", checkpoint_path)
    ckpt = torch.load(str(checkpoint_path), map_location=device)
    if isinstance(ckpt, dict):
        state_dict = ckpt.get("model_state_dict", ckpt)
        ckpt_args = ckpt.get("args", {}) if isinstance(ckpt.get("args", {}), dict) else {}
        drop_path_rate = float(ckpt_args.get("drop_path_rate", 0.1))
        dropout = float(ckpt_args.get("dropout", 0.2))
    else:
        state_dict = ckpt
        drop_path_rate = 0.1
        dropout = 0.2

    model = PHDNet(
        ablation_mode="full",
        use_pretrained_backbone=False,
        drop_path_rate=drop_path_rate,
        dropout=dropout,
    ).to(device)

    incompatible = model.load_state_dict(state_dict, strict=False)
    missing = list(incompatible.missing_keys)
    unexpected = [
        k for k in incompatible.unexpected_keys
        if not k.startswith("spatial_backbone.stages_3.")
    ]
    ignored_stages3 = [
        k for k in incompatible.unexpected_keys
        if k.startswith("spatial_backbone.stages_3.")
    ]
    if ignored_stages3:
        logger.info("Ignored %d legacy spatial_backbone.stages_3.* keys.", len(ignored_stages3))
    if missing or unexpected:
        raise RuntimeError(
            f"Unexpected checkpoint key mismatch: missing={missing}, unexpected={unexpected}"
        )

    model.eval()
    return model


# ==============================================================================
# Stratified Test Sample Selection
# ==============================================================================

def _sample_distinct_videos(
    samples: List[Dict[str, Any]],
    limit: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Selects up to `limit` samples prioritizing distinct `video_id`s."""
    if not samples or limit <= 0:
        return []

    by_vid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for s in samples:
        by_vid[str(s.get("video_id", "unknown"))].append(s)

    vids = sorted(by_vid.keys())
    rng.shuffle(vids)
    for v in vids:
        by_vid[v].sort(key=lambda x: str(x.get("rgb_path", "")))
        rng.shuffle(by_vid[v])

    selected: List[Dict[str, Any]] = []
    round_idx = 0
    while len(selected) < limit:
        added_any = False
        for v in vids:
            if round_idx < len(by_vid[v]):
                selected.append(by_vid[v][round_idx])
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
        round_idx += 1

    return selected


def build_stratified_groups(
    samples_per_group: int,
    seed: int,
) -> Dict[str, DeepfakeFaceDataset]:
    """Builds the 8 stratified test groups deterministically."""
    rng = random.Random(seed)
    data_root = PROJECT_ROOT / "data" / "processed_faces"
    ffpp_manifest = data_root / "manifest_ffpp.json"
    celeb_manifest = data_root / "manifest_celebdf.json"

    if not ffpp_manifest.is_file():
        raise FileNotFoundError(f"FF++ manifest not found: {ffpp_manifest}")

    groups_spec = [
        ("ffpp_df_f2f_c23", ["c23"], ["Deepfakes", "Face2Face"], 1, {"Deepfakes", "Face2Face"}),
        ("ffpp_df_f2f_c40", ["c40"], ["Deepfakes", "Face2Face"], 1, {"Deepfakes", "Face2Face"}),
        ("ffpp_youtube_real", ["c23"], ["youtube"], 0, {"youtube", "real"}),
        ("p2_faceshifter", ["c23"], ["FaceShifter"], 1, {"FaceShifter"}),
        ("p2_dfd_fake", ["c23"], ["DeepFakeDetection"], 1, {"DeepFakeDetection"}),
        ("p2_actors_real", ["c23"], ["actors"], 0, {"actors"}),
    ]

    datasets: Dict[str, DeepfakeFaceDataset] = {}

    for g_name, comps, manips, target_label, allowed_manips in groups_spec:
        ds_full = DeepfakeFaceDataset(
            data_root=data_root,
            manifest_path=ffpp_manifest,
            split="test",
            compressions=comps,
            manipulations=manips,
            is_train=False,
            target_size=224,
        )
        filtered = [
            s for s in ds_full.samples
            if int(s.get("label", -1)) == target_label
            and str(s.get("manipulation", "")) in allowed_manips
            and str(s.get("compression", "")) in set(comps)
        ]
        chosen = _sample_distinct_videos(filtered, samples_per_group, rng)
        datasets[g_name] = DeepfakeFaceDataset(
            samples=chosen,
            data_root=data_root,
            is_train=False,
            target_size=224,
        )
        logger.info("Group %-20s: %d available -> %d selected", g_name, len(filtered), len(chosen))

    # Celeb-DF v2 test list
    test_entries = parse_celebdf_test_list()
    test_vid_ids = {str(e.get("video_id", "")) for e in test_entries}

    if celeb_manifest.is_file():
        celeb_full = DeepfakeFaceDataset(
            manifest_path=celeb_manifest,
            data_root=data_root,
            manipulations=["Celeb-real", "YouTube-real", "Celeb-synthesis", "celebdf_real", "celebdf_synthesis"],
            is_train=False,
            target_size=224,
        )
        celeb_samples = [
            s for s in celeb_full.samples
            if not test_vid_ids or str(s.get("video_id", "")) in test_vid_ids
        ]
    else:
        celeb_samples = test_entries

    celeb_fake = [s for s in celeb_samples if int(s.get("label", -1)) == 1]
    celeb_real = [s for s in celeb_samples if int(s.get("label", -1)) == 0]

    chosen_cf = _sample_distinct_videos(celeb_fake, samples_per_group, rng)
    chosen_cr = _sample_distinct_videos(celeb_real, samples_per_group, rng)

    datasets["p3_celebdf_fake"] = DeepfakeFaceDataset(
        samples=chosen_cf, data_root=data_root, is_train=False, target_size=224
    )
    datasets["p3_celebdf_real"] = DeepfakeFaceDataset(
        samples=chosen_cr, data_root=data_root, is_train=False, target_size=224
    )
    logger.info("Group %-20s: %d available -> %d selected", "p3_celebdf_fake", len(celeb_fake), len(chosen_cf))
    logger.info("Group %-20s: %d available -> %d selected", "p3_celebdf_real", len(celeb_real), len(chosen_cr))

    return datasets


# ==============================================================================
# Core XAI Diagnostics (Single Sample)
# ==============================================================================

def compute_layercam_and_phda(
    model: PHDNet,
    rgb: torch.Tensor,
    compute_mask: bool = True,
) -> Dict[str, Any]:
    """Runs forward + backward on `outputs['logits'].sum()` to extract:
    - LayerCAM on `fused_14` (captured at `model.global_pool` input)
    - PHDA Spatial vs Harmonic Jacobian energy & split LayerCAMs (`dfsc_14`)
    - Predicted prob, mask_logits, qpc_map, her_global
    """
    captured: Dict[str, torch.Tensor] = {}
    has_legacy_fuse = hasattr(model.dfsc_14, "fuse")

    def pool_hook(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
        feat = inputs[0]
        feat.retain_grad()
        captured["fused_14"] = feat

    def dfsc_hook(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
        cat_feat = inputs[0]
        cat_feat.retain_grad()
        captured["dfsc_cat"] = cat_feat

    def dfsc_spatial_hook(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
        f_spatial = inputs[0]
        f_spatial.retain_grad()
        captured["f_spatial"] = f_spatial

    def dfsc_freq_hook(_mod: nn.Module, _inputs: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        freq_proj = out
        freq_proj.retain_grad()
        captured["freq_proj"] = freq_proj

    hooks = [model.global_pool.register_forward_hook(pool_hook)]
    if has_legacy_fuse:
        hooks.append(model.dfsc_14.fuse[0].register_forward_hook(dfsc_hook))
    else:
        hooks.append(model.dfsc_14.register_forward_hook(dfsc_spatial_hook))
        hooks.append(model.dfsc_14.freq_align.register_forward_hook(dfsc_freq_hook))

    try:
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            qpc_map, dct_blocks = model.preprocessor(rgb)

        out = model(rgb, qpc_map=qpc_map, dct_blocks=dct_blocks, compute_mask=compute_mask)
        logits = out["logits"]
        logits.sum().backward()

        prob = float(torch.sigmoid(logits).item())
        her_global = out["her_global"].detach().cpu().numpy().reshape(-1)

        # 1. LayerCAM on fused_14
        feat_14 = captured["fused_14"]
        grad_14 = feat_14.grad
        cam_14_raw = F.relu((F.relu(grad_14) * feat_14.detach()).sum(dim=1, keepdim=True))
        cam_224_raw = F.interpolate(
            cam_14_raw, size=(224, 224), mode="bilinear", align_corners=False
        )[0, 0].detach().cpu().numpy()
        cam_224_norm = _minmax_norm(cam_224_raw)

        # 2. PHDA Spatial vs Harmonic Jacobian Energy Ratio
        if has_legacy_fuse:
            dfsc_act = captured["dfsc_cat"].detach()
            dfsc_grad = captured["dfsc_cat"].grad
            a_s, a_f = dfsc_act[:, :100], dfsc_act[:, 100:]
            g_s, g_f = dfsc_grad[:, :100], dfsc_grad[:, 100:]
        else:
            a_s = captured["f_spatial"].detach()
            g_s = captured["f_spatial"].grad
            a_f = captured["freq_proj"].detach()
            g_f = captured["freq_proj"].grad

        e_spat = float((g_s * a_s).abs().sum().item())
        e_freq = float((g_f * a_f).abs().sum().item())
        spatial_share = e_spat / (e_spat + e_freq + 1e-8)
        freq_share = 1.0 - spatial_share

        a_spat_14 = F.relu((F.relu(g_s) * a_s).sum(dim=1, keepdim=True))
        a_freq_14 = F.relu((F.relu(g_f) * a_f).sum(dim=1, keepdim=True))
        a_spat_224 = _minmax_norm(
            F.interpolate(a_spat_14, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
            .detach().cpu().numpy()
        )
        a_freq_224 = _minmax_norm(
            F.interpolate(a_freq_14, size=(224, 224), mode="bilinear", align_corners=False)[0, 0]
            .detach().cpu().numpy()
        )

        pred_mask_prob = None
        if out.get("mask_logits") is not None:
            pred_mask_prob = torch.sigmoid(out["mask_logits"])[0, 0].detach().cpu().numpy()

        qpc_np = qpc_map[0].detach().cpu().numpy()  # (3, 224, 224)

        return {
            "prob": prob,
            "cam_224_raw": cam_224_raw,
            "cam_224_norm": cam_224_norm,
            "spatial_share": spatial_share,
            "freq_share": freq_share,
            "a_spat_224": a_spat_224,
            "a_freq_224": a_freq_224,
            "pred_mask_prob": pred_mask_prob,
            "qpc_delta_phi_chrom": qpc_np[2],
            "her_global": her_global,
            "qpc_map": qpc_map,
            "dct_blocks": dct_blocks,
        }
    finally:
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)


@torch.no_grad()
def compute_dct_band_causality(
    model: PHDNet,
    rgb: torch.Tensor,
    qpc_map: torch.Tensor,
    dct_blocks: torch.Tensor,
    p_orig: float,
) -> Dict[str, float]:
    """Zeros out low, mid, and high DCT bands one at a time and measures probability drop."""
    her_calc = model.freq_branch.her_calc
    bands = {
        "low": her_calc.low_mask,
        "mid": her_calc.mid_mask,
        "high": her_calc.high_mask,
    }
    res: Dict[str, float] = {}
    for b_name, b_mask in bands.items():
        keep = (1.0 - b_mask).to(dtype=dct_blocks.dtype, device=dct_blocks.device).view(1, 1, 1, 1, 8, 8)
        dct_masked = dct_blocks * keep
        p_masked = float(
            torch.sigmoid(
                model(rgb, qpc_map=qpc_map, dct_blocks=dct_masked, compute_mask=False)["logits"]
            ).item()
        )
        res[f"delta_{b_name}"] = p_orig - p_masked
        res[f"abs_delta_{b_name}"] = abs(p_orig - p_masked)
    return res


@torch.no_grad()
def compute_deletion_insertion_auc(
    model: PHDNet,
    rgb: torch.Tensor,
    cam_224_norm: np.ndarray,
) -> Tuple[float, float]:
    """Computes neutral mean-pixel Deletion and Insertion AUC over 11 steps (0%..100%)."""
    rgb_baseline = rgb.mean(dim=(2, 3), keepdim=True).expand_as(rgb)

    order = torch.from_numpy(np.argsort(-cam_224_norm.reshape(-1))).to(rgb.device)
    total_px = order.numel()
    fracs = np.linspace(0.0, 1.0, 11)

    del_batch = []
    ins_batch = []
    rgb_flat = rgb.view(1, 3, -1)
    base_flat = rgb_baseline.reshape(1, 3, -1)

    for frac in fracs:
        k = int(round(float(frac) * total_px))
        idx = order[:k]

        d_img = rgb_flat.clone()
        if k > 0:
            d_img[:, :, idx] = base_flat[:, :, idx]
        del_batch.append(d_img.view(1, 3, 224, 224))

        i_img = base_flat.clone()
        if k > 0:
            i_img[:, :, idx] = rgb_flat[:, :, idx]
        ins_batch.append(i_img.view(1, 3, 224, 224))

    del_probs = torch.sigmoid(
        model(torch.cat(del_batch, dim=0), compute_mask=False)["logits"]
    ).view(-1).cpu().numpy()
    ins_probs = torch.sigmoid(
        model(torch.cat(ins_batch, dim=0), compute_mask=False)["logits"]
    ).view(-1).cpu().numpy()

    return _trapezoid(del_probs, fracs), _trapezoid(ins_probs, fracs)


def compute_adebayo_sanity_check(
    model: PHDNet,
    dataset: DeepfakeFaceDataset,
    orig_cams: List[np.ndarray],
    device: torch.device,
    max_samples: int = 16,
) -> Dict[str, Any]:
    """Parameter randomization check on classifier, shared_neck, and dfsc_14."""
    n = min(max_samples, len(dataset), len(orig_cams))
    if n == 0:
        return {"n_samples": 0, "mean_pearson": None, "mean_spearman": None}

    rand_model = copy.deepcopy(model).to(device)
    _reinit_module(rand_model.classifier)
    _reinit_module(rand_model.shared_neck)
    _reinit_module(rand_model.dfsc_14)
    rand_model.eval()

    pearsons: List[float] = []
    spearmans: List[float] = []

    for i in range(n):
        rgb = dataset[i]["rgb"].unsqueeze(0).to(device)
        res_r = compute_layercam_and_phda(rand_model, rgb, compute_mask=False)
        cam_r = res_r["cam_224_norm"]
        cam_o = orig_cams[i]
        pearsons.append(_pearson_corr(cam_o, cam_r))
        spearmans.append(_spearman_corr(cam_o, cam_r))

    del rand_model
    return {
        "n_samples": n,
        "mean_pearson": _mean_or_none(pearsons),
        "std_pearson": _std_or_none(pearsons),
        "mean_spearman": _mean_or_none(spearmans),
        "std_spearman": _std_or_none(spearmans),
    }


# ==============================================================================
# Visualization Panels
# ==============================================================================

def _render_panel(
    rows: List[Dict[str, Any]],
    title: str,
    out_path: Path,
) -> None:
    if not rows:
        logger.warning("Skipping empty panel: %s", out_path.name)
        return

    n_rows = len(rows)
    n_cols = 6
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(22, 3.6 * n_rows), dpi=180)
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_headers = [
        "RGB (Pred & GT)",
        "GT Mask",
        "Pred Mask Overlay",
        "LayerCAM (Decision Focus)",
        "PHDA (Spatial vs Freq)",
        "QPC (delta_phi_chrom) + HER",
    ]

    for r_idx, row in enumerate(rows):
        rgb = row["rgb_np"]  # (224, 224, 3) float [0, 1]
        gt_mask = row["gt_mask"]  # (224, 224) or None
        has_mask = row["has_mask"]
        pred_mask = row["pred_mask"]  # (224, 224)
        cam = row["cam_norm"]  # (224, 224)
        a_spat = row["a_spat"]  # (224, 224)
        a_freq = row["a_freq"]  # (224, 224)
        qpc_dphi = row["qpc_dphi"]  # (224, 224)
        her_mean = float(np.mean(row["her_global"]))

        # Col 0: RGB
        ax = axes[r_idx, 0]
        ax.imshow(rgb)
        gt_str = "Fake" if row["label"] == 1 else "Real"
        ax.set_title(
            f"{row['tag']}\nGT: {gt_str} | P(fake)={row['prob']:.3f}",
            fontsize=8.5,
            fontweight="bold",
        )

        # Col 1: GT Mask
        ax = axes[r_idx, 1]
        if has_mask and gt_mask is not None:
            ax.imshow(gt_mask, cmap="gray", vmin=0.0, vmax=1.0)
            ax.set_title("GT Forensic Mask", fontsize=8.5)
        else:
            ax.imshow(np.zeros((224, 224), dtype=np.float32), cmap="gray", vmin=0.0, vmax=1.0)
            ax.text(
                112, 112, "No GT Mask",
                color="white", ha="center", va="center", fontsize=9, fontweight="bold"
            )
            ax.set_title("GT Mask (N/A)", fontsize=8.5)

        # Col 2: Pred Mask Overlay
        ax = axes[r_idx, 2]
        ax.imshow(rgb)
        im_pm = ax.imshow(pred_mask, cmap="inferno", alpha=0.55, vmin=0.0, vmax=1.0)
        ax.set_title(f"Pred Mask (mean={pred_mask.mean():.2f})", fontsize=8.5)
        fig.colorbar(im_pm, ax=ax, fraction=0.046, pad=0.03)

        # Col 3: LayerCAM
        ax = axes[r_idx, 3]
        ax.imshow(rgb)
        im_cam = ax.imshow(cam, cmap="turbo", alpha=0.55, vmin=0.0, vmax=1.0)
        ax.set_title(f"LayerCAM (border={row['border_frac']:.2f})", fontsize=8.5)
        fig.colorbar(im_cam, ax=ax, fraction=0.046, pad=0.03)

        # Col 4: PHDA Spatial (Red) vs Freq (Cyan/Blue) composite over grayscale
        ax = axes[r_idx, 4]
        gray = np.dot(rgb[..., :3], [0.299, 0.587, 0.114])[..., None]
        comp = np.clip(0.35 * gray, 0.0, 1.0).repeat(3, axis=-1)
        comp[..., 0] = np.clip(comp[..., 0] + 0.85 * a_spat, 0.0, 1.0)
        comp[..., 1] = np.clip(comp[..., 1] + 0.55 * a_freq, 0.0, 1.0)
        comp[..., 2] = np.clip(comp[..., 2] + 0.90 * a_freq, 0.0, 1.0)
        ax.imshow(comp)
        ax.set_title(
            f"PHDA S={row['spatial_share']*100:.1f}% | F={row['freq_share']*100:.1f}%",
            fontsize=8.5,
        )

        # Col 5: QPC delta_phi_chrom + HER
        ax = axes[r_idx, 5]
        qpc_norm = _minmax_norm(qpc_dphi)
        im_qpc = ax.imshow(qpc_norm, cmap="inferno", vmin=0.0, vmax=1.0)
        ax.set_title(f"QPC dPhi_c | HER={her_mean:.3f}", fontsize=8.5)
        fig.colorbar(im_qpc, ax=ax, fraction=0.046, pad=0.03)

        for c_idx in range(n_cols):
            axes[r_idx, c_idx].set_xticks([])
            axes[r_idx, c_idx].set_yticks([])
            if r_idx == 0:
                axes[r_idx, c_idx].set_xlabel(col_headers[c_idx], fontsize=9.5, fontweight="bold")
                axes[r_idx, c_idx].xaxis.set_label_position("top")

    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight", dpi=180)
    plt.close(fig)
    logger.info("Saved panel: %s", out_path)


# ==============================================================================
# Main Pipeline
# ==============================================================================

def run_xai_inspection(args: argparse.Namespace) -> Dict[str, Any]:
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    logger.info("Using device: %s", device)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    panels_dir = out_dir / "panels"
    out_dir.mkdir(parents=True, exist_ok=True)
    panels_dir.mkdir(parents=True, exist_ok=True)

    model = load_phdnet_checkpoint(Path(args.checkpoint), device)
    datasets = build_stratified_groups(args.samples_per_group, args.seed)

    # Central face box [int(0.18*224):int(0.86*224), int(0.22*224):int(0.78*224)]
    y0, y1 = int(0.18 * 224), int(0.86 * 224)
    x0, x1 = int(0.22 * 224), int(0.78 * 224)

    group_reports: Dict[str, Any] = {}
    sample_records: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    ffpp_c23_cams: List[np.ndarray] = []

    for g_name, ds in datasets.items():
        logger.info("Inspecting group '%s' (%d samples)...", g_name, len(ds))
        probs: List[float] = []
        spatial_shares: List[float] = []
        freq_shares: List[float] = []
        central_fracs: List[float] = []
        border_fracs: List[float] = []
        inside_gt_fracs: List[float] = []
        pointing_exact: List[float] = []
        pointing_dilated: List[float] = []
        mask_cam_pearsons: List[float] = []
        d_low: List[float] = []
        d_mid: List[float] = []
        d_high: List[float] = []
        ad_low: List[float] = []
        ad_mid: List[float] = []
        ad_high: List[float] = []
        del_aucs: List[float] = []
        ins_aucs: List[float] = []

        is_fake_group = any(tok in g_name for tok in ("f2f", "faceshifter", "dfd_fake", "celebdf_fake"))

        for idx in range(len(ds)):
            item = ds[idx]
            rgb = item["rgb"].unsqueeze(0).to(device)
            label = int(item["label"])
            has_mask = bool(item["has_mask"])
            gt_mask_np = item["mask"][0].numpy()  # (224, 224)

            diag = compute_layercam_and_phda(model, rgb, compute_mask=True)
            prob = diag["prob"]
            cam_raw = diag["cam_224_raw"]
            cam_norm = diag["cam_224_norm"]
            pred_mask = diag["pred_mask_prob"]

            if g_name == "ffpp_df_f2f_c23" and len(ffpp_c23_cams) < 16:
                ffpp_c23_cams.append(cam_norm)

            probs.append(prob)
            spatial_shares.append(diag["spatial_share"])
            freq_shares.append(diag["freq_share"])

            total_mass = float(cam_raw.sum()) + 1e-8
            c_frac = float(cam_raw[y0:y1, x0:x1].sum()) / total_mass
            b_frac = 1.0 - c_frac
            central_fracs.append(c_frac)
            border_fracs.append(b_frac)

            if has_mask and gt_mask_np.sum() > 0:
                inside_frac = float((cam_raw * gt_mask_np).sum()) / total_mass
                inside_gt_fracs.append(inside_frac)

                py, px = np.unravel_index(int(np.argmax(cam_norm)), cam_norm.shape)
                pointing_exact.append(1.0 if gt_mask_np[py, px] > 0.5 else 0.0)
                dil_mask = cv2.dilate((gt_mask_np > 0.5).astype(np.uint8), np.ones((7, 7), np.uint8))
                pointing_dilated.append(1.0 if dil_mask[py, px] > 0 else 0.0)

            if pred_mask is not None:
                mask_cam_pearsons.append(_pearson_corr(cam_norm, pred_mask))

            dct_res = compute_dct_band_causality(
                model, rgb, diag["qpc_map"], diag["dct_blocks"], prob
            )
            d_low.append(dct_res["delta_low"])
            d_mid.append(dct_res["delta_mid"])
            d_high.append(dct_res["delta_high"])
            ad_low.append(dct_res["abs_delta_low"])
            ad_mid.append(dct_res["abs_delta_mid"])
            ad_high.append(dct_res["abs_delta_high"])

            if is_fake_group and len(del_aucs) < 16:
                d_auc, i_auc = compute_deletion_insertion_auc(model, rgb, cam_norm)
                del_aucs.append(d_auc)
                ins_aucs.append(i_auc)

            sample_records[g_name].append({
                "idx": idx,
                "video_id": str(item["video_id"]),
                "manipulation": str(item["manipulation"]),
                "compression": str(item["compression"]),
                "label": label,
                "has_mask": has_mask,
                "prob": prob,
                "spatial_share": diag["spatial_share"],
                "freq_share": diag["freq_share"],
                "border_frac": b_frac,
                "rgb_np": item["rgb"].permute(1, 2, 0).numpy(),
                "gt_mask": gt_mask_np if has_mask else None,
                "pred_mask": pred_mask,
                "cam_norm": cam_norm,
                "a_spat": diag["a_spat_224"],
                "a_freq": diag["a_freq_224"],
                "qpc_dphi": diag["qpc_delta_phi_chrom"],
                "her_global": diag["her_global"],
            })

        group_reports[g_name] = {
            "n_samples": len(ds),
            "mean_prob": _mean_or_none(probs),
            "std_prob": _std_or_none(probs),
            "spatial_share": _mean_or_none(spatial_shares),
            "freq_share": _mean_or_none(freq_shares),
            "central_face_frac": _mean_or_none(central_fracs),
            "border_energy_frac": _mean_or_none(border_fracs),
            "inside_gt_mask_frac": _mean_or_none(inside_gt_fracs),
            "pointing_acc_exact": _mean_or_none(pointing_exact),
            "pointing_acc_dilated_3px": _mean_or_none(pointing_dilated),
            "mask_cam_pearson": _mean_or_none(mask_cam_pearsons),
            "delta_low": _mean_or_none(d_low),
            "delta_mid": _mean_or_none(d_mid),
            "delta_high": _mean_or_none(d_high),
            "abs_delta_low": _mean_or_none(ad_low),
            "abs_delta_mid": _mean_or_none(ad_mid),
            "abs_delta_high": _mean_or_none(ad_high),
            "del_auc": _mean_or_none(del_aucs),
            "ins_auc": _mean_or_none(ins_aucs),
        }

    # Adebayo Sanity Check on ffpp_df_f2f_c23
    logger.info("Running Adebayo parameter-randomization sanity check...")
    adebayo = compute_adebayo_sanity_check(
        model, datasets["ffpp_df_f2f_c23"], ffpp_c23_cams, device=device, max_samples=16
    )

    # Render 3 publication-style diagnostic panels
    panel_meta: Dict[str, List[str]] = {}
    if getattr(args, "title_prefix", None):
        title_prefix = str(args.title_prefix)
    else:
        ckpt_lower = str(Path(args.checkpoint)).lower()
        if "phase3" in ckpt_lower:
            title_prefix = "Phase 3 XAI"
        elif "phase2b" in ckpt_lower:
            title_prefix = "Phase 2B XAI"
        elif "phase2" in ckpt_lower:
            title_prefix = "Phase 2 XAI"
        elif "phase1" in ckpt_lower:
            title_prefix = "Phase 1 XAI"
        else:
            title_prefix = "PHD-Net XAI"

    # Panel 1: 2 c23 + 2 c40
    p1_rows: List[Dict[str, Any]] = []
    for g in ("ffpp_df_f2f_c23", "ffpp_df_f2f_c40"):
        recs = sorted(sample_records[g], key=lambda r: r["prob"], reverse=True)
        if recs:
            chosen = [recs[0], recs[len(recs) // 2]] if len(recs) >= 2 else [recs[0]]
            for c in chosen:
                c["tag"] = f"{c['manipulation']} ({c['compression']}) | {c['video_id']}"
                p1_rows.append(c)
    _render_panel(p1_rows, f"{title_prefix}: FF++ Seen Manipulations (c23 vs c40)", panels_dir / "panel_ffpp_df_f2f.png")
    panel_meta["panel_ffpp_df_f2f"] = [r["tag"] for r in p1_rows]

    # Panel 2: 1 high-prob FaceShifter, 1 low-prob/missed FaceShifter (<0.20), 1 DFD fake, 1 actors real (highest FP)
    p2_rows: List[Dict[str, Any]] = []
    fs_recs = sorted(sample_records["p2_faceshifter"], key=lambda r: r["prob"], reverse=True)
    if fs_recs:
        high_fs = dict(fs_recs[0])
        high_fs["tag"] = f"FaceShifter High | {high_fs['video_id']}"
        p2_rows.append(high_fs)
        low_cands = [r for r in reversed(fs_recs) if r["prob"] < 0.20]
        low_fs = dict(low_cands[0] if low_cands else fs_recs[-1])
        low_fs["tag"] = f"FaceShifter Low/Miss | {low_fs['video_id']}"
        p2_rows.append(low_fs)

    dfd_recs = sorted(sample_records["p2_dfd_fake"], key=lambda r: r["prob"], reverse=True)
    if dfd_recs:
        dfd_s = dict(dfd_recs[0])
        dfd_s["tag"] = f"DFD Fake | {dfd_s['video_id']}"
        p2_rows.append(dfd_s)

    act_recs = sorted(sample_records["p2_actors_real"], key=lambda r: r["prob"], reverse=True)
    if act_recs:
        act_s = dict(act_recs[0])
        act_s["tag"] = f"Actors Real (Max P) | {act_s['video_id']}"
        p2_rows.append(act_s)

    _render_panel(
        p2_rows,
        f"{title_prefix}: Unseen Manipulations (FaceShifter, DFD, Actors Real)",
        panels_dir / "panel_p2_faceshifter_dfd.png",
    )
    panel_meta["panel_p2_faceshifter_dfd"] = [r["tag"] for r in p2_rows]

    # Panel 3: 2 Celeb-DF fake, 2 Celeb-DF real
    p3_rows: List[Dict[str, Any]] = []
    cf_recs = sorted(sample_records["p3_celebdf_fake"], key=lambda r: r["prob"], reverse=True)
    if cf_recs:
        c1 = dict(cf_recs[0])
        c1["tag"] = f"CelebDF Fake High | {c1['video_id']}"
        p3_rows.append(c1)
        if len(cf_recs) >= 2:
            c2 = dict(cf_recs[-1])
            c2["tag"] = f"CelebDF Fake Low | {c2['video_id']}"
            p3_rows.append(c2)

    cr_recs = sorted(sample_records["p3_celebdf_real"], key=lambda r: r["prob"], reverse=True)
    if cr_recs:
        r1 = dict(cr_recs[0])
        r1["tag"] = f"CelebDF Real (Max P) | {r1['video_id']}"
        p3_rows.append(r1)
        if len(cr_recs) >= 2:
            r2 = dict(cr_recs[-1])
            r2["tag"] = f"CelebDF Real (Min P) | {r2['video_id']}"
            p3_rows.append(r2)

    _render_panel(
        p3_rows,
        f"{title_prefix}: Cross-Dataset Celeb-DF v2 (Fake & Real)",
        panels_dir / "panel_p3_celebdf.png",
    )
    panel_meta["panel_p3_celebdf"] = [r["tag"] for r in p3_rows]

    report: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "seed": args.seed,
        "samples_per_group": args.samples_per_group,
        "groups": group_reports,
        "adebayo_sanity_check": adebayo,
        "panels": panel_meta,
    }

    report_path = out_dir / "xai_diagnostic_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved XAI diagnostic report to: %s", report_path)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PHD-Net Phase 1 XAI Inspection & Attribution")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/phase1/checkpoints/best_phdnet_full.pt",
        help="Path to trained PHD-Net checkpoint.",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default="outputs/phase1/xai",
        help="Output directory for JSON report and visualization panels.",
    )
    parser.add_argument(
        "--samples_per_group",
        type=int,
        default=32,
        help="Maximum number of samples per stratified test group.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run on (default: auto cuda/cpu).",
    )
    parser.add_argument(
        "--title_prefix",
        type=str,
        default=None,
        help="Panel title prefix (default: auto-derived from checkpoint path).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_xai_inspection(parse_args())
