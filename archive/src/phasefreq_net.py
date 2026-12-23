from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
    from timm.models import register_model

    if hasattr(timm, "list_models") and "edgenext_xs" not in timm.list_models("*edgenext*"):
        def edgenext_xs(pretrained: bool = False, **kwargs: Any) -> Any:
            return timm.create_model("edgenext_x_small", pretrained=pretrained, **kwargs)
        register_model(edgenext_xs)
except Exception:
    import timm

try:
    from frequency_extractor import ClassicalFrequencyExtractor
    from learnable_freq_gate import BlockDCT8x8, LearnableFreqGate
    from phase_congruency import MonochromePhaseCongruency, PhaseAttentionGate, QuaternionPhaseCongruency
except ImportError:
    from src.frequency_extractor import ClassicalFrequencyExtractor
    from src.learnable_freq_gate import BlockDCT8x8, LearnableFreqGate
    from src.phase_congruency import MonochromePhaseCongruency, PhaseAttentionGate, QuaternionPhaseCongruency

logger = logging.getLogger("phdnet")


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
        out_hw: Tuple[int, int],
        s_56_gated: Optional[torch.Tensor] = None,
        qpc_map: Optional[torch.Tensor] = None,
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


class PHDNetPreprocessor(nn.Module):

    def __init__(self, use_monochrome_pc: bool = False) -> None:
        super().__init__()
        self.use_monochrome_pc = use_monochrome_pc
        self.qpc = MonochromePhaseCongruency() if use_monochrome_pc else QuaternionPhaseCongruency()
        self.block_dct = BlockDCT8x8(block_size=8)

    @torch.no_grad()
    def forward(self, rgb: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        qpc_map = self.qpc(rgb)
        if qpc_map.shape[1] == 1:
            qpc_map = qpc_map.repeat(1, 3, 1, 1)
        dct_blocks = self.block_dct(rgb)
        return qpc_map, dct_blocks


class PHDNet(nn.Module):

    def __init__(
        self,
        embed_dim: int = 128,
        low_max: int = 3,
        mid_max: int = 8,
        ablation_mode: str = "full",
        use_pretrained_backbone: bool = True,
        drop_path_rate: float = 0.1,
        dropout: float = 0.2,
        freq_drop_prob: float = 0.20,
        disable_her: bool = False,
        disable_edge_guide: bool = False,
    ) -> None:
        super().__init__()
        valid_modes = {"full", "no_qpc", "no_lfg", "no_dfsc", "classical_freq", "no_ccm", "monochrome_pc", "baseline"}
        if ablation_mode not in valid_modes:
            raise ValueError(f"Geçersiz ablation_mode: {ablation_mode}. Desteklenenler: {valid_modes}")
        self.ablation_mode = ablation_mode
        # baseline: plain EdgeNeXt-XS (stages 0-2) + global pool + neck + classifier.
        # No QPC, LFG/HER, DFSC, CCM head or localization head. Every other mode builds
        # its modules in exactly the same order as before, so seeded initialisation is unchanged.
        is_baseline = ablation_mode == "baseline"
        self.preprocessor = PHDNetPreprocessor(use_monochrome_pc=(ablation_mode == "monochrome_pc"))

        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

        model_name = "edgenext_xs"
        if hasattr(timm, "is_model") and not timm.is_model(model_name) and timm.is_model("edgenext_x_small"):
            model_name = "edgenext_x_small"

        self.spatial_backbone = None
        # True only when ImageNet weights were actually loaded; train_v3 refuses to train
        # when pretrained weights were requested but this stays False.
        self.backbone_pretrained = False
        if use_pretrained_backbone:
            try:
                self.spatial_backbone = timm.create_model(
                    model_name,
                    pretrained=True,
                    features_only=True,
                    out_indices=(0, 1, 2),
                    drop_path_rate=drop_path_rate,
                )
                self.backbone_pretrained = True
            except Exception as e:
                logger.warning(
                    "Önceden eğitilmiş %s ağırlıkları çevrimdışı veya yüklenemedi (%s). "
                    "Rastgele ağırlıklarla (pretrained=False) devam ediliyor.",
                    model_name, e
                )
                self.spatial_backbone = None

        if self.spatial_backbone is None:
            self.spatial_backbone = timm.create_model(
                model_name,
                pretrained=False,
                features_only=True,
                out_indices=(0, 1, 2),
                drop_path_rate=drop_path_rate,
            )

        feature_channels = self.spatial_backbone.feature_info.channels()
        c_56 = feature_channels[0]
        c_28 = feature_channels[1]
        c_14 = feature_channels[2]

        if self.ablation_mode not in ("no_qpc", "baseline"):
            self.phase_gate = PhaseAttentionGate(spatial_channels=c_56, qpc_channels=3, hidden_channels=32)
        else:
            self.phase_gate = None

        if is_baseline:
            self.freq_branch = None
            self.classical_extractor = None
        elif self.ablation_mode == "classical_freq":
            self.freq_branch = None
            self.classical_extractor = ClassicalFrequencyExtractor(low_max=low_max, mid_max=mid_max)
            self.classical_proj_28 = nn.Sequential(
                nn.Linear(91, 96, bias=False),
                nn.BatchNorm1d(96),
                nn.SiLU(inplace=True),
            )
            self.classical_proj_14 = nn.Sequential(
                nn.Linear(91, 160, bias=False),
                nn.BatchNorm1d(160),
                nn.SiLU(inplace=True),
            )
        elif self.ablation_mode == "no_lfg":
            self.freq_branch = None
            self.classical_extractor = None
        else:
            self.freq_branch = LearnableFreqGate(
                in_channels=3,
                out_channels_28=96,
                out_channels_14=160,
                low_max=low_max,
                mid_max=mid_max,
                freq_drop_prob=freq_drop_prob,
                disable_her=disable_her,
            )
            self.classical_extractor = None

        if is_baseline:
            self.dfsc_28 = None
            self.dfsc_14 = None
            self.bridge_28_to_14 = None
        else:
            use_cg = self.ablation_mode != "no_dfsc"
            self.dfsc_28 = DynamicFreqSpatialCalibration(spatial_dim=c_28, freq_dim=96, out_dim=160, use_cross_gating=use_cg)
            self.dfsc_14 = DynamicFreqSpatialCalibration(spatial_dim=c_14, freq_dim=160, out_dim=352, use_cross_gating=use_cg)

            self.bridge_28_to_14 = nn.Sequential(
                nn.Conv2d(160, 160, kernel_size=3, stride=2, padding=1, groups=160, bias=False),
                nn.BatchNorm2d(160),
                nn.SiLU(inplace=True),
                nn.Conv2d(160, 352, kernel_size=1, bias=False),
                nn.BatchNorm2d(352),
            )

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.shared_neck = nn.Sequential(
            nn.Linear(c_14 if is_baseline else 352, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
        )
        if is_baseline:
            self.contrastive_head = None
        else:
            self.contrastive_head = nn.Sequential(
                nn.Linear(256, 256, bias=False),
                nn.BatchNorm1d(256),
                nn.SiLU(inplace=True),
                nn.Linear(256, embed_dim, bias=True),
            )
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 1),
        )

        if is_baseline:
            self.localization_head = None
        else:
            self.localization_head = LocalizationHead(
                in_dim_14=352,
                skip_dim_28=160,
                skip_dim_56=c_56,
                mid_dim=96,
                use_edge_guide=(not disable_edge_guide),
            )

    def classify_from_pooled(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.shared_neck(pooled))

    def forward(
        self,
        rgb: torch.Tensor,
        qpc_map: Optional[torch.Tensor] = None,
        dct_blocks: Optional[torch.Tensor] = None,
        compute_mask: bool = True,
    ) -> Dict[str, Any]:
        if self.ablation_mode not in ("no_qpc", "baseline") and qpc_map is None:
            qpc_map = self.preprocessor.qpc(rgb)
        if qpc_map is not None and qpc_map.shape[1] == 1:
            qpc_map = qpc_map.repeat(1, 3, 1, 1)

        if self.ablation_mode not in ("no_lfg", "classical_freq", "baseline") and dct_blocks is None:
            dct_blocks = self.preprocessor.block_dct(rgb)

        rgb_norm = (rgb - self.imagenet_mean) / self.imagenet_std

        if hasattr(self.spatial_backbone, "stem_0") and hasattr(self.spatial_backbone, "stages_0"):
            s_56 = self.spatial_backbone.stem_1(self.spatial_backbone.stem_0(rgb_norm))
            s_56 = self.spatial_backbone.stages_0(s_56)

            if self.ablation_mode == "no_qpc" or self.phase_gate is None:
                s_56_gated = s_56
            else:
                qpc_56 = (
                    F.adaptive_max_pool2d(qpc_map, (56, 56))
                    if qpc_map.shape[-2:] != (56, 56)
                    else qpc_map
                )
                s_56_gated, _ = self.phase_gate(s_56, qpc_56)

            s_28 = self.spatial_backbone.stages_1(s_56_gated)
            s_14 = self.spatial_backbone.stages_2(s_28)
        else:
            feats = self.spatial_backbone(rgb_norm)
            s_56, s_28, s_14 = feats[0], feats[1], feats[2]
            if self.ablation_mode != "no_qpc" and self.phase_gate is not None:
                qpc_56 = (
                    F.adaptive_max_pool2d(qpc_map, (56, 56))
                    if qpc_map.shape[-2:] != (56, 56)
                    else qpc_map
                )
                s_56_gated, _ = self.phase_gate(s_56, qpc_56)
            else:
                s_56_gated = s_56

        b = rgb.shape[0]
        if self.ablation_mode == "baseline":
            pooled = self.global_pool(s_14).flatten(1)
            neck = self.shared_neck(pooled)
            logits = self.classifier(neck)
            return {
                "logits": logits,
                "embedding": F.normalize(neck, p=2, dim=-1),
                "mask_logits": None,
                "her_global": s_14.new_zeros(b),
                "fused_14": s_14,
                "pooled": pooled,
            }

        if self.ablation_mode == "no_lfg":
            f_28 = s_28.new_zeros(b, 96, s_28.shape[2], s_28.shape[3])
            f_14 = s_14.new_zeros(b, 160, s_14.shape[2], s_14.shape[3])
            her_stats = {"her_global": s_28.new_zeros(b)}
        elif self.ablation_mode == "classical_freq":
            class_feats = self.classical_extractor(rgb)["combined_features"]
            f_28_vec = self.classical_proj_28(class_feats)
            f_28 = f_28_vec.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, s_28.shape[2], s_28.shape[3]).contiguous()
            f_14_vec = self.classical_proj_14(class_feats)
            f_14 = f_14_vec.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, s_14.shape[2], s_14.shape[3]).contiguous()
            her_stats = {"her_global": s_28.new_zeros(b)}
        else:
            f_28, f_14, her_stats = self.freq_branch(dct_blocks=dct_blocks)

        fused_28 = self.dfsc_28(s_28, f_28)
        fused_14 = self.dfsc_14(s_14, f_14) + self.bridge_28_to_14(fused_28)

        pooled = self.global_pool(fused_14).flatten(1)
        neck = self.shared_neck(pooled)
        logits = self.classifier(neck)
        z_ccm = F.normalize(self.contrastive_head(neck), p=2, dim=-1)

        if compute_mask:
            mask_logits = self.localization_head(
                fused_14,
                fused_28,
                out_hw=rgb.shape[-2:],
                s_56_gated=s_56_gated,
                qpc_map=(qpc_map if self.ablation_mode != "no_qpc" else None),
            )
        else:
            mask_logits = None

        return {
            "logits": logits,
            "embedding": z_ccm,
            "mask_logits": mask_logits,
            "her_global": her_stats["her_global"],
            "fused_14": fused_14,
            "pooled": pooled,
        }


class DiceLoss(nn.Module):

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, mask_logits: torch.Tensor, mask_targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(mask_logits).flatten(1)
        targets = mask_targets.float().flatten(1)
        intersection = (probs * targets).sum(dim=1)
        denom = probs.sum(dim=1) + targets.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


def _soft_dice_probs(probs: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    probs_f = probs.flatten(1)
    targets_f = targets.float().flatten(1)
    intersection = (probs_f * targets_f).sum(dim=1)
    denom = probs_f.sum(dim=1) + targets_f.sum(dim=1)
    dice = (2.0 * intersection + smooth) / (denom + smooth)
    return (1.0 - dice).mean()


class CrossManipulationContrastiveLoss(nn.Module):

    def __init__(
        self,
        margin: float = 0.15,
        real_margin: float = 0.65,
        temperature: float = 0.10,
    ) -> None:
        super().__init__()
        self.margin = margin
        self.real_margin = real_margin
        self.temperature = temperature

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        is_sbi: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z = F.normalize(embeddings, p=2, dim=-1)
        y = labels.view(-1)
        real_idx = torch.nonzero(y == 0, as_tuple=False).squeeze(-1)
        fake_idx = torch.nonzero(y == 1, as_tuple=False).squeeze(-1)

        loss_real = z.new_tensor(0.0)
        if real_idx.numel() >= 2:
            z_real = z[real_idx]
            sim_real = z_real @ z_real.t()
            n_r = z_real.shape[0]
            off_diag = ~torch.eye(n_r, dtype=torch.bool, device=z.device)
            loss_real = F.relu(self.real_margin - sim_real[off_diag]).square().mean()

        loss_sep = z.new_tensor(0.0)
        if real_idx.numel() >= 1 and fake_idx.numel() >= 1:
            sim_rf = z[real_idx] @ z[fake_idx].t()
            hinge_sep = F.relu(sim_rf - self.margin).square().mean()
            diff_scaled = torch.clamp((sim_rf - self.margin) / self.temperature, max=50.0)
            hard_neg = self.temperature * torch.log1p(torch.exp(diff_scaled).mean())
            loss_sep = hinge_sep + 0.5 * hard_neg

        loss_bridge = z.new_tensor(0.0)
        if is_sbi is not None:
            sbi_mask = is_sbi.bool().view(-1)
            df_idx = torch.nonzero((y == 1) & (~sbi_mask), as_tuple=False).squeeze(-1)
            sbi_idx = torch.nonzero((y == 1) & sbi_mask, as_tuple=False).squeeze(-1)
            if df_idx.numel() >= 1 and sbi_idx.numel() >= 1:
                sim_ds = z[df_idx] @ z[sbi_idx].t()
                loss_bridge = 0.25 * F.relu(0.35 - sim_ds).square().mean()

        return loss_real + loss_sep + loss_bridge


class PHDNetMultiTaskLoss(nn.Module):

    def __init__(
        self,
        lambda_dice: float = 1.0,
        lambda_ccm: float = 0.15,
        ccm_margin: float = 0.15,
        ccm_real_margin: float = 0.65,
        ccm_temp: float = 0.10,
        label_smoothing: float = 0.05,
        lambda_rrr: float = 0.02,
        lambda_weak_mask: float = 0.02,
        loc_loss_mode: str = "composite",
    ) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.ccm = CrossManipulationContrastiveLoss(
            margin=ccm_margin, real_margin=ccm_real_margin, temperature=ccm_temp
        )
        self.lambda_dice = lambda_dice
        self.lambda_ccm = lambda_ccm
        self.label_smoothing = label_smoothing
        self.lambda_rrr = lambda_rrr
        self.lambda_weak_mask = lambda_weak_mask
        self.loc_loss_mode = loc_loss_mode

    def forward(
        self,
        outputs: Dict[str, Any],
        labels: torch.Tensor,
        mask_targets: Optional[torch.Tensor] = None,
        has_mask: Optional[torch.Tensor] = None,
        is_sbi: Optional[torch.Tensor] = None,
        loc_only: bool = False,
        classifier: Optional[Any] = None,
    ) -> Dict[str, Any]:
        bce_val = 0.0
        ccm_val = 0.0
        rrr_val = 0.0
        weak_val = 0.0
        total: Optional[torch.Tensor] = None

        if not loc_only:
            y_float = labels.float().view(-1, 1)
            if self.label_smoothing > 0.0:
                eps = self.label_smoothing
                y_target = y_float * (1.0 - eps) + 0.5 * eps
            else:
                y_target = y_float

            l_bce = self.bce(outputs["logits"], y_target)
            l_ccm = self.ccm(outputs["embedding"], labels.view(-1), is_sbi=is_sbi)
            total = l_bce + self.lambda_ccm * l_ccm
            bce_val = float(l_bce.detach().item())
            ccm_val = float(l_ccm.detach().item())

        mask_logits = outputs.get("mask_logits")
        dice_eval = False
        dice_val: Optional[float] = None

        a_14: Optional[torch.Tensor] = None
        if (
            torch.is_grad_enabled()
            and outputs.get("pooled") is not None
            and outputs["pooled"].requires_grad
            and outputs.get("fused_14") is not None
            and ((not loc_only and self.lambda_rrr > 0) or (self.lambda_weak_mask > 0 and mask_logits is not None))
        ):
            w_eff = torch.autograd.grad(
                outputs["logits"].sum(),
                outputs["pooled"],
                retain_graph=True,
                create_graph=False,
            )[0].detach()
            a_14 = (w_eff.unsqueeze(-1).unsqueeze(-1) * outputs["fused_14"]).sum(dim=1, keepdim=True)
        elif (
            loc_only
            and self.lambda_weak_mask > 0
            and mask_logits is not None
            and classifier is not None
            and outputs.get("pooled") is not None
            and outputs.get("fused_14") is not None
        ):
            with torch.enable_grad():
                pooled_req = outputs["pooled"].detach().requires_grad_(True)
                logits_tmp = classifier(pooled_req)
                w_eff = torch.autograd.grad(logits_tmp.sum(), pooled_req, create_graph=False)[0].detach()
            a_14 = (w_eff.unsqueeze(-1).unsqueeze(-1) * outputs["fused_14"].detach()).sum(dim=1, keepdim=True)

        if mask_targets is not None and mask_logits is not None:
            if has_mask is not None:
                valid_idx = torch.nonzero(has_mask.view(-1).bool(), as_tuple=False).squeeze(-1)
                m_logits = mask_logits[valid_idx] if valid_idx.numel() > 0 else None
                m_targets = mask_targets[valid_idx].float() if valid_idx.numel() > 0 else None
            else:
                m_logits = mask_logits
                m_targets = mask_targets.float()

            if m_logits is not None and m_targets is not None:
                pos_mask = m_targets.flatten(1).sum(dim=1) > 0
                if self.loc_loss_mode == "bce_dice":
                    l_bce_m = F.binary_cross_entropy_with_logits(m_logits, m_targets)
                    if pos_mask.any():
                        l_dice_m = self.dice(m_logits[pos_mask], m_targets[pos_mask])
                        l_loc = 0.50 * l_bce_m + 0.50 * l_dice_m
                    else:
                        l_loc = l_bce_m
                else:
                    b_gt = (F.max_pool2d(m_targets, 5, 1, 2) + F.max_pool2d(-m_targets, 5, 1, 2)).clamp(0.0, 1.0)
                    w_pix = 1.0 + 1.0 * m_targets + 3.0 * b_gt
                    l_wbce = (w_pix * F.binary_cross_entropy_with_logits(m_logits, m_targets, reduction="none")).mean()
                    if pos_mask.any():
                        probs_pos = torch.sigmoid(m_logits[pos_mask])
                        targets_pos = m_targets[pos_mask]
                        probs_f = probs_pos.flatten(1)
                        targets_f = targets_pos.flatten(1)
                        tp = (probs_f * targets_f).sum(dim=1)
                        fp = (probs_f * (1.0 - targets_f)).sum(dim=1)
                        fn = ((1.0 - probs_f) * targets_f).sum(dim=1)
                        l_tversky = (1.0 - (tp + 1.0) / (tp + 0.4 * fp + 0.6 * fn + 1.0)).mean()
                        b_gt_pos = b_gt[pos_mask]
                        l_bdice = _soft_dice_probs(probs_pos * b_gt_pos, b_gt_pos, smooth=1.0)
                        l_loc = 0.45 * l_wbce + 0.40 * l_tversky + 0.15 * l_bdice
                    else:
                        l_loc = l_wbce
                total = (total + self.lambda_dice * l_loc) if total is not None else (self.lambda_dice * l_loc)
                dice_val = float(l_loc.detach().item())
                dice_eval = True

        if not loc_only and self.lambda_rrr > 0 and a_14 is not None and mask_targets is not None and has_mask is not None:
            rrr_idx = torch.nonzero(
                (labels.view(-1) == 1) & has_mask.view(-1).bool() & (mask_targets.flatten(1).sum(dim=1) > 0),
                as_tuple=False,
            ).squeeze(-1)
            if rrr_idx.numel() > 0:
                m_14 = F.interpolate(mask_targets[rrr_idx].float(), size=a_14.shape[-2:], mode="area")
                m_14_dil = F.max_pool2d(m_14, kernel_size=3, stride=1, padding=1).clamp(0.0, 1.0)
                pos_act = F.relu(a_14[rrr_idx].float())
                l_rrr = (((1.0 - m_14_dil) * pos_act).sum(dim=(1, 2, 3)) / (pos_act.sum(dim=(1, 2, 3)) + 1e-6)).mean()
                total = total + self.lambda_rrr * l_rrr
                rrr_val = float(l_rrr.detach().item())

        if self.lambda_weak_mask > 0 and mask_logits is not None and has_mask is not None:
            unm_idx = torch.nonzero((labels.view(-1) == 1) & (~has_mask.view(-1).bool()), as_tuple=False).squeeze(-1)
            if unm_idx.numel() > 0:
                unm_logits = mask_logits[unm_idx]
                h_m, w_m = unm_logits.shape[-2:]
                yy = torch.arange(h_m, device=unm_logits.device).unsqueeze(1)
                xx = torch.arange(w_m, device=unm_logits.device).unsqueeze(0)
                border_mask = (yy < 12) | (yy >= h_m - 12) | (xx < 12) | (xx >= w_m - 12)
                border_logits = unm_logits[:, 0, border_mask]
                l_border = F.binary_cross_entropy_with_logits(border_logits, torch.zeros_like(border_logits))
                if a_14 is not None:
                    a_pos = F.relu(a_14[unm_idx].detach().float())
                    a_pos = a_pos / (a_pos.amax(dim=(2, 3), keepdim=True) + 1e-6)
                    ah, aw = a_pos.shape[-2:]
                    face_prior = a_pos.new_zeros(1, 1, ah, aw)
                    r0, r1 = int(round(2.0 * ah / 14.0)), int(round(12.0 * ah / 14.0))
                    c0, c1 = int(round(3.0 * aw / 14.0)), int(round(11.0 * aw / 14.0))
                    face_prior[..., r0:r1, c0:c1] = 1.0
                    a_pos = a_pos * face_prior
                    m_14_pred = F.adaptive_avg_pool2d(torch.sigmoid(unm_logits.float()), a_pos.shape[-2:])
                    l_contain = F.relu(0.7 * a_pos - m_14_pred).square().mean()
                else:
                    l_contain = unm_logits.new_tensor(0.0)
                l_weak = l_border + l_contain
                total = (total + self.lambda_weak_mask * l_weak) if total is not None else (self.lambda_weak_mask * l_weak)
                weak_val = float(l_weak.detach().item())

        if total is None:
            total = outputs["logits"].new_tensor(0.0)

        return {
            "total_loss": total,
            "bce_loss": bce_val,
            "ccm_loss": ccm_val,
            "dice_loss": dice_val,
            "dice_evaluated": dice_eval,
            "rrr_loss": rrr_val,
            "weak_mask_loss": weak_val,
        }


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


if __name__ == "__main__":
    print("=== phasefreq_net.py (PHD-Net) Model Doğrulama ===")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {dev}")

    net_test = PHDNet(use_pretrained_backbone=False).to(dev)
    criterion = PHDNetMultiTaskLoss(lambda_dice=1.0, lambda_ccm=0.5, label_smoothing=0.05)
    sample_rgb = torch.rand(4, 3, 224, 224, device=dev)
    sample_labels = torch.tensor([0, 0, 1, 1], device=dev)

    out_dict_nomask = net_test(sample_rgb, compute_mask=False)
    assert out_dict_nomask["mask_logits"] is None, "compute_mask=False iken mask_logits None olmalıdır!"

    out_dict = net_test(sample_rgb, compute_mask=True)
    loss_dict = criterion(out_dict, sample_labels, mask_targets=None)
    loss_dict["total_loss"].backward()

    assert net_test.dfsc_28.out_proj[0].weight.grad is not None, "dfsc_28 gradyan almadı!"
    grad_norm_dfsc28 = float(net_test.dfsc_28.out_proj[0].weight.grad.abs().sum().item())
    assert grad_norm_dfsc28 > 0.0, "dfsc_28 gradyan normu 0!"
    print(
        f"[OK] İleri/Geri yayılım: logits={tuple(out_dict['logits'].shape)}, "
        f"embedding={tuple(out_dict['embedding'].shape)}, mask_logits={tuple(out_dict['mask_logits'].shape)}"
    )
    print(
        f"[OK] Kayıplar (maskesiz mod): BCE={loss_dict['bce_loss']:.4f}, "
        f"L_CCM={loss_dict['ccm_loss']:.4f}, Dice/Loc={loss_dict['dice_loss']} (dice_evaluated={loss_dict['dice_evaluated']})"
    )
    print(f"[OK] dfsc_28 gradyan normu: {grad_norm_dfsc28:.6f} > 0")

    net_test.zero_grad()
    sample_masks = torch.zeros(4, 1, 224, 224, device=dev)
    sample_masks[0, :, 50:150, 50:150] = 1.0
    sample_masks[2, :, 60:160, 60:160] = 1.0
    has_mask_test = torch.tensor([True, False, True, False], device=dev)

    out_masked = net_test(sample_rgb, compute_mask=True)
    loss_masked = criterion(out_masked, sample_labels, mask_targets=sample_masks, has_mask=has_mask_test)
    loss_masked["total_loss"].backward()
    assert loss_masked["dice_evaluated"] is True, "has_mask True örnekler varken dice_evaluated True olmalı!"
    assert loss_masked["dice_loss"] is not None and loss_masked["dice_loss"] > 0, "Kısmi maske kaybı hesaplanmalı!"
    print(
        f"[OK] Kısmi Maske Denetimi: BCE={loss_masked['bce_loss']:.4f}, "
        f"CCM={loss_masked['ccm_loss']:.4f}, Loc={loss_masked['dice_loss']:.4f} "
        f"(dice_evaluated={loss_masked['dice_evaluated']})"
    )

    has_mask_all_false = torch.tensor([False, False, False, False], device=dev)
    out_all_false = net_test(sample_rgb, compute_mask=True)
    loss_all_false = criterion(out_all_false, sample_labels, mask_targets=sample_masks, has_mask=has_mask_all_false)
    assert loss_all_false["dice_evaluated"] is False, "has_mask tümü False iken dice_evaluated False olmalı!"
    assert loss_all_false["dice_loss"] is None, "has_mask tümü False iken dice_loss None olmalı!"
    print("[OK] Kısmi Maske Tümü False Doğrulandı (Dice devre dışı bırakıldı).")

    print("\n--- Ablasyon Modları Doğrulaması ---")
    ablation_modes = ["full", "no_qpc", "no_lfg", "no_dfsc", "classical_freq", "no_ccm"]
    for mode in ablation_modes:
        abl_net = PHDNet(ablation_mode=mode, use_pretrained_backbone=False).to(dev)
        abl_out = abl_net(sample_rgb[:2])
        actual_ccm = 0.0 if mode == "no_ccm" else 0.5
        abl_crit = PHDNetMultiTaskLoss(lambda_dice=1.0, lambda_ccm=actual_ccm, label_smoothing=0.05)
        abl_loss = abl_crit(abl_out, sample_labels[:2])
        abl_loss["total_loss"].backward()
        tot_p, _ = count_parameters(abl_net)
        print(f"[OK] Mod: '{mode:14s}' | Param={tot_p:,} | logits={tuple(abl_out['logits'].shape)} | Kayıp={abl_loss['total_loss'].item():.4f}")
        del abl_net

    total_params, trainable_params = count_parameters(net_test)
    print(f"\n--- Parametre Sayımı ---")
    print(f"Toplam Parametre Sayısı: {total_params:,} ({total_params / 1e6:.3f}M) | Eğitilebilir: {trainable_params:,}")
    assert total_params > 0, "count_parameters toplam parametre sayısını 0'dan büyük döndürmeli!"
    assert trainable_params > 0, "count_parameters eğitilebilir parametre sayısını 0'dan büyük döndürmeli!"

    del net_test, sample_rgb, sample_masks, out_dict, out_masked, out_all_false
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print("[OK] phasefreq_net.py doğrulaması tamamlandı.")
