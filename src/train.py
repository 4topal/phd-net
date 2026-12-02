"""PHD-Net ve Meso-4 Eğitim Hattı (Training Pipeline).

Özellikler:
- Modeller: `PHDNet` (`--ablation full|no_qpc|no_lfg|no_dfsc|no_ccm|classical_freq`) ve `Meso4` baseline
- Pretrained EdgeNeXt-XS (`edgenext_xs`) uzamsal omurga için diferansiyel öğrenme oranı (0.25x backbone, 1.0x diğerleri)
- Karma Hassasiyet Eğitimi (AMP): CUDA üzerinde `bfloat16` (donanım destekliyorsa) veya `float16`
- Optimizasyon: `AdamW`, doğrusal ısınma (2 epoch) + Kosinüs Azalma (`CosineAnnealingLR`)
- Gradyan Kırpma (`max_norm=2.0`)
- Kare ve Video Düzeyi Doğrulama Metrikleri: AUC-ROC, EER, AP, F1, Accuracy
- Doğrulamada tam adli lokalizasyon maskesi denetimi ile train_loss ve val_loss ölçek eşitlemesi
- Sıkıştırma ayrıştırmalı video kümeleme (`{video_id}_{comp}`)
- Video-AUC skoruna dayalı erken durdurma (`--early_stop_patience`, varsayılan: 5 epoch)
- Hızlı Duman Testi (`--smoke_test`): `SyntheticSmokeDataset` ile 2 epoch hızlı çalıştırma
- En iyi model kontrol noktası (`best_<model>_<ablation>.pt`), en son model (`latest_<model>_<ablation>.pt`)
  ve kesintiden devam etme (`--resume auto`) desteği
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import logging
import math
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score, roc_curve
except ImportError:
    # sklearn yoksa temel metrik fonksiyonları yedeklenir
    def roc_curve(y_true: np.ndarray, y_score: np.ndarray, pos_label: int = 1) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        thresholds = np.sort(np.unique(y_score))[::-1]
        tpr, fpr = [0.0], [0.0]
        n_pos = np.sum(y_true == pos_label)
        n_neg = np.sum(y_true != pos_label)
        if n_pos == 0 or n_neg == 0:
            return np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([1.0, 0.0])
        for t in thresholds:
            preds = (y_score >= t).astype(int)
            tp = np.sum((preds == 1) & (y_true == pos_label))
            fp = np.sum((preds == 1) & (y_true != pos_label))
            tpr.append(tp / n_pos)
            fpr.append(fp / n_neg)
        return np.array(fpr), np.array(tpr), np.array([thresholds[0] + 1.0] + list(thresholds))

    def roc_auc_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        return float(np.trapz(tpr, fpr))

    def average_precision_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
        return roc_auc_score(y_true, y_score)

    def f1_score(y_true: np.ndarray, y_pred: np.ndarray, zero_division: int = 0) -> float:
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        denom = 2 * tp + fp + fn
        return float(2 * tp / denom) if denom > 0 else float(zero_division)

    def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(np.mean(y_true == y_pred))

# Proje içi içe aktarmalar
try:
    from dataset import (
        BalancedBatchSampler,
        DeepfakeFaceDataset,
        SyntheticSmokeDataset,
        build_or_load_ffpp_splits,
    )
    from mesonet import Meso4
    from phasefreq_net import PHDNet, PHDNetMultiTaskLoss
    from project_paths import PROJECT_ROOT, get_ffpp_root
except ImportError:
    from src.dataset import (
        BalancedBatchSampler,
        DeepfakeFaceDataset,
        SyntheticSmokeDataset,
        build_or_load_ffpp_splits,
    )
    from src.mesonet import Meso4
    from src.phasefreq_net import PHDNet, PHDNetMultiTaskLoss
    from src.project_paths import PROJECT_ROOT, get_ffpp_root

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phdnet.train")


# ==============================================================================
# Metrik ve EER Hesaplama Yardımcıları
# ==============================================================================

def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Parçalı doğrusal ROC kesişim enterpolasyonu ile Eşit Hata Oranı (EER) hesaplar."""
    try:
        fpr, tpr, _ = roc_curve(y_true, y_scores, pos_label=1)
        fnr = 1.0 - tpr
        if len(fpr) < 2 or np.all(np.isnan(fpr)) or np.all(np.isnan(fnr)):
            return 0.5
        diff = fpr - fnr
        exact = np.where(diff == 0.0)[0]
        if len(exact) > 0:
            return float(np.clip(fpr[int(exact[0])], 0.0, 1.0))
        crossings = np.where((diff[:-1] <= 0.0) & (diff[1:] >= 0.0))[0]
        if len(crossings) > 0:
            i = int(crossings[0])
            d0, d1 = float(diff[i]), float(diff[i + 1])
            t = -d0 / (d1 - d0) if d1 != d0 else 0.5
            eer = float(fpr[i] + t * (fpr[i + 1] - fpr[i]))
            return float(np.clip(eer, 0.0, 1.0))
        idx = int(np.nanargmin(np.abs(diff)))
        eer = float((fpr[idx] + fnr[idx]) / 2.0)
        return float(np.clip(eer, 0.0, 1.0))
    except Exception:
        return 0.5


def find_optimal_threshold(y_true: np.ndarray, y_probs: np.ndarray, method: str = "youden") -> float:
    """ROC eğrisi üzerinden optimal sınıflandırma eşiğini hesaplar (Youden's J veya EER)."""
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_probs = np.asarray(y_probs, dtype=float).reshape(-1)
    if len(np.unique(y_true)) < 2:
        return 0.5
    try:
        fpr, tpr, thresholds = roc_curve(y_true, y_probs, pos_label=1)
        if method == "youden":
            j_scores = tpr - fpr
            best_idx = int(np.argmax(j_scores))
        elif method == "eer":
            fnr = 1.0 - tpr
            best_idx = int(np.nanargmin(np.abs(fpr - fnr)))
        else:
            best_idx = int(np.argmax(tpr - fpr))
        return float(np.clip(thresholds[best_idx], 0.05, 0.95))
    except Exception:
        return 0.5


def compute_classification_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: Optional[float] = None,
) -> Dict[str, float]:
    """İkili sınıflandırma metriklerini (hem sabit 0.5 hem de optimal eşik ile) güvenli şekilde hesaplar."""
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_probs = np.asarray(y_probs, dtype=float).reshape(-1)

    # Tek sınıf durumu kontrolü (ör. küçük test kümeleri)
    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        acc = float(accuracy_score(y_true, (y_probs >= 0.5).astype(int)))
        return {
            "auc": 0.5,
            "eer": 0.5,
            "ap": 0.5,
            "f1": 0.0,
            "accuracy": acc,
            "optimal_threshold": 0.5,
            "opt_f1": 0.0,
            "opt_accuracy": acc,
        }

    try:
        auc = float(roc_auc_score(y_true, y_probs))
    except Exception:
        auc = 0.5

    try:
        ap = float(average_precision_score(y_true, y_probs))
    except Exception:
        ap = 0.5

    eer = compute_eer(y_true, y_probs)

    # 1. Varsayılan (0.5) Eşik Değerleri
    fixed_thresh = 0.5 if threshold is None else threshold
    preds = (y_probs >= fixed_thresh).astype(int)
    f1 = float(f1_score(y_true, preds, zero_division=0))
    acc = float(accuracy_score(y_true, preds))

    # 2. Optimal Eşik (Youden's J İstatistiği: max(TPR - FPR))
    opt_thresh = find_optimal_threshold(y_true, y_probs, method="youden")
    opt_preds = (y_probs >= opt_thresh).astype(int)
    opt_f1 = float(f1_score(y_true, opt_preds, zero_division=0))
    opt_acc = float(accuracy_score(y_true, opt_preds))

    return {
        "auc": round(auc, 4),
        "eer": round(eer, 4),
        "ap": round(ap, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "optimal_threshold": round(opt_thresh, 4),
        "opt_f1": round(opt_f1, 4),
        "opt_accuracy": round(opt_acc, 4),
    }


def aggregate_video_metrics(
    video_ids: Sequence[str],
    y_true: Sequence[int],
    y_probs: Sequence[float],
    threshold: Optional[float] = None,
) -> Dict[str, float]:
    """Kare tahminlerini `video_id` (veya `video_id_comp`) bazında ortalayarak video düzeyi metrikleri hesaplar."""
    v_probs_dict: Dict[str, List[float]] = defaultdict(list)
    v_labels_dict: Dict[str, int] = {}

    for vid, label, prob in zip(video_ids, y_true, y_probs):
        v_probs_dict[vid].append(float(prob))
        v_labels_dict[vid] = int(label)

    v_ids = sorted(v_probs_dict.keys())
    v_mean_probs = np.array([float(np.mean(v_probs_dict[v])) for v in v_ids], dtype=float)
    v_true_labels = np.array([v_labels_dict[v] for v in v_ids], dtype=int)

    return compute_classification_metrics(v_true_labels, v_mean_probs, threshold=threshold)


# ==============================================================================
# Üstel Hareketli Ortalama (ModelEMA)
# ==============================================================================

class ModelEMA:
    """Üstel Hareketli Ortalama (Exponential Moving Average — EMA) model ağırlık izleyicisi."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.ema: nn.Module = deepcopy(model).eval()
        for param in self.ema.parameters():
            param.requires_grad_(False)
        self.decay: float = float(decay)
        self.updates: int = 0

    @torch.no_grad()
    def update(self, model: nn.Module, only_trainable: bool = False) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))

        model_params = dict(model.named_parameters())
        for name, ema_param in self.ema.named_parameters():
            src = model_params.get(name)
            if src is None:
                continue
            if only_trainable and not src.requires_grad:
                continue
            if ema_param.dtype.is_floating_point:
                ema_param.mul_(d).add_(src.detach().to(dtype=ema_param.dtype), alpha=1.0 - d)
            else:
                ema_param.copy_(src.detach())

        model_buffers = dict(model.named_buffers())
        for name, ema_buf in self.ema.named_buffers():
            if only_trainable and not name.startswith("localization_head."):
                continue
            src = model_buffers.get(name)
            if src is None:
                continue
            ema_buf.copy_(src.detach())

    def state_dict(self) -> Dict[str, Any]:
        return {
            "ema_state_dict": self.ema.state_dict(),
            "decay": self.decay,
            "updates": self.updates,
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        if "ema_state_dict" in state_dict:
            self.ema.load_state_dict(state_dict["ema_state_dict"], strict=False)
            self.decay = float(state_dict.get("decay", self.decay))
            self.updates = int(state_dict.get("updates", 0))
        else:
            self.ema.load_state_dict(state_dict, strict=False)


# ==============================================================================
# Öğrenme Oranı Zamanlayıcısı (Warmup + Cosine Annealing)
# ==============================================================================

def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    total_epochs: int,
    steps_per_epoch: int,
    last_step: int = -1,
    eta_min_ratio: float = 1e-6 / 3e-4,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Adım bazlı doğrusal ısınma + kosinüs azalma öğrenme oranı zamanlayıcısı."""
    warmup_steps = max(1, warmup_epochs * steps_per_epoch)
    total_steps = max(warmup_steps + 1, total_epochs * steps_per_epoch)
    eta_min_ratio = max(0.0, min(1.0, float(eta_min_ratio)))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = min(1.0, float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return eta_min_ratio + (1.0 - eta_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch=last_step)


# ==============================================================================
# Model Fabrikası
# ==============================================================================

def is_no_decay(param_name: str, param: torch.Tensor) -> bool:
    """Weight decay uygulanmayacak parametreleri (norm, bias, gate, scale vb.) belirler."""
    lname = param_name.lower()
    return (
        param.ndim <= 1
        or param_name.endswith(".bias")
        or any(
            tok in lname
            for tok in ("bn", "norm", "alpha", "gamma", "qpc_norm", "freq_gate_logits", "band_scales")
        )
    )


def create_model_and_loss(
    model_name: str,
    ablation_mode: str = "full",
    lambda_dice: float = 1.0,
    lambda_ccm: float = 0.15,
    device: torch.device = torch.device("cpu"),
    use_pretrained_backbone: bool = True,
    label_smoothing: float = 0.05,
    drop_path_rate: float = 0.1,
    dropout: float = 0.2,
    ccm_real_margin: float = 0.65,
    lambda_rrr: float = 0.02,
    lambda_weak_mask: float = 0.02,
) -> Tuple[nn.Module, nn.Module]:
    """Model ve kayıp fonksiyonunu parametrelere göre örneklendirir."""
    if model_name.lower() == "phdnet":
        model = PHDNet(
            ablation_mode=ablation_mode,
            use_pretrained_backbone=use_pretrained_backbone,
            drop_path_rate=drop_path_rate,
            dropout=dropout,
        ).to(device)
        actual_ccm = 0.0 if ablation_mode == "no_ccm" else lambda_ccm
        criterion = PHDNetMultiTaskLoss(
            lambda_dice=lambda_dice,
            lambda_ccm=actual_ccm,
            ccm_real_margin=ccm_real_margin,
            lambda_rrr=lambda_rrr,
            lambda_weak_mask=lambda_weak_mask,
            label_smoothing=label_smoothing,
        ).to(device)
    elif model_name.lower() == "meso4":
        model = Meso4(image_size=224).to(device)
        criterion = nn.BCEWithLogitsLoss().to(device)
    else:
        raise ValueError(f"Desteklenmeyen model: {model_name}. Seçenekler: 'phdnet', 'meso4'")

    return model, criterion


# ==============================================================================
# Tek Epoch Eğitim Fonksiyonu
# ==============================================================================

def train_one_epoch(
    model: nn.Module,
    criterion: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LambdaLR],
    scaler: Optional[torch.cuda.amp.GradScaler],
    device: torch.device,
    is_phdnet: bool,
    use_amp: bool,
    amp_dtype: torch.dtype,
    max_grad_norm: float = 2.0,
    ema: Optional[ModelEMA] = None,
) -> Dict[str, float]:
    """Bir tam eğitim epoch'u çalıştırır."""
    model.train()
    running_loss = 0.0
    running_bce = 0.0
    running_ccm = 0.0
    running_dice = 0.0
    running_rrr = 0.0
    running_weak = 0.0
    total_steps = 0

    for batch in dataloader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        has_mask = batch["has_mask"].to(device, non_blocking=True)
        is_sbi_raw = batch.get("is_sbi")
        is_sbi = is_sbi_raw.to(device, non_blocking=True) if is_sbi_raw is not None else None

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if is_phdnet:
                outputs = model(rgb, compute_mask=True)
                loss_dict = criterion(outputs, labels, mask_targets=mask, has_mask=has_mask, is_sbi=is_sbi)
                loss = loss_dict["total_loss"]
                bce_val = loss_dict["bce_loss"]
                ccm_val = loss_dict["ccm_loss"]
                dice_val = loss_dict["dice_loss"] or 0.0
                rrr_val = float(loss_dict.get("rrr_loss", 0.0))
                weak_val = float(loss_dict.get("weak_mask_loss", 0.0))
            else:
                logits = model(rgb)
                loss = criterion(logits, labels.float().view(-1, 1))
                bce_val = float(loss.detach().item())
                ccm_val = 0.0
                dice_val = 0.0
                rrr_val = 0.0
                weak_val = 0.0

        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()

        if ema is not None:
            ema.update(model)

        if scheduler is not None:
            scheduler.step()

        running_loss += float(loss.detach().item())
        running_bce += bce_val
        running_ccm += ccm_val
        running_dice += dice_val
        running_rrr += rrr_val
        running_weak += weak_val
        total_steps += 1

        if total_steps % 200 == 0:
            logger.info(
                "  -> Adım [%d/%d] | Anlık Kayıp: Toplam=%.4f, BCE=%.4f, CCM=%.4f, Dice=%.4f, RRR=%.4f, Weak=%.4f",
                total_steps, len(dataloader), float(loss.detach().item()),
                bce_val, ccm_val, dice_val, rrr_val, weak_val,
            )

    steps = max(1, total_steps)
    return {
        "loss": round(running_loss / steps, 4),
        "bce": round(running_bce / steps, 4),
        "ccm": round(running_ccm / steps, 4),
        "dice": round(running_dice / steps, 4),
        "rrr": round(running_rrr / steps, 4),
        "weak": round(running_weak / steps, 4),
    }


# ==============================================================================
# Doğrulama Döngüsü Fonksiyonu
# ==============================================================================

@torch.no_grad()
def evaluate_validation(
    eval_model: nn.Module,
    criterion: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    is_phdnet: bool,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    """Doğrulama kümesi üzerinde kare ve video düzeyinde metrikleri hesaplar.

    Kayıp Ölçeği Eşitlemesi:
      `eval_model(rgb, compute_mask=True)` ve `criterion(outputs, labels, mask_targets=mask, has_mask=has_mask)`
      ile `val_loss` tam olarak `train_loss` ile aynı ölçek ve bileşenlerle hesaplanır.
    Sıkıştırma Ayrıştırması:
      `video_id` ile `compression` bilgisi birleştirilerek (`f"{vid}_{comp}"`) c23 ve c40
      videolarının metriklerinin birbirine karışması önlenir.
    """
    eval_model.eval()
    all_probs: List[float] = []
    all_labels: List[int] = []
    all_video_ids: List[str] = []
    all_z_ccm: List[torch.Tensor] = []
    all_y_ccm: List[torch.Tensor] = []
    running_loss = 0.0
    running_bce = 0.0
    running_ccm = 0.0
    running_dice = 0.0
    pixel_dice_sum = 0.0
    pixel_iou_sum = 0.0
    pixel_mask_count = 0
    total_steps = 0

    for batch in dataloader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        has_mask = batch["has_mask"].to(device, non_blocking=True)
        v_ids = batch["video_id"]
        comps = batch.get("compression")

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            if is_phdnet:
                outputs = eval_model(rgb, compute_mask=True)
                loss_dict = criterion(outputs, labels, mask_targets=mask, has_mask=has_mask)
                loss = loss_dict["total_loss"]
                bce_val = float(loss_dict["bce_loss"])
                ccm_val = float(loss_dict["ccm_loss"])
                dice_val = float(loss_dict["dice_loss"] or 0.0)
                logits = outputs["logits"]
                if "embedding" in outputs and outputs["embedding"] is not None:
                    all_z_ccm.append(outputs["embedding"].detach().cpu())
                    all_y_ccm.append(labels.detach().cpu())
                mask_logits = outputs.get("mask_logits")
                if mask_logits is not None:
                    has_mask_bool = has_mask.bool().view(-1)
                    pos_mask = has_mask_bool & (mask.flatten(1).sum(dim=1) > 0)
                    if pos_mask.any():
                        preds = (torch.sigmoid(mask_logits[pos_mask].float()) >= 0.5).float().flatten(1)
                        targets = (mask[pos_mask].float() >= 0.5).float().flatten(1)
                        inter = (preds * targets).sum(dim=1)
                        union = (preds + targets - preds * targets).sum(dim=1)
                        denom_dice = preds.sum(dim=1) + targets.sum(dim=1)
                        batch_dice = (2.0 * inter + 1e-6) / (denom_dice + 1e-6)
                        batch_iou = (inter + 1e-6) / (union + 1e-6)
                        pixel_dice_sum += float(batch_dice.sum().item())
                        pixel_iou_sum += float(batch_iou.sum().item())
                        pixel_mask_count += int(pos_mask.sum().item())
            else:
                logits = eval_model(rgb)
                loss = criterion(logits, labels.float().view(-1, 1))
                bce_val = float(loss.detach().item())
                ccm_val = 0.0
                dice_val = 0.0

        probs = torch.sigmoid(logits.float()).view(-1).cpu().numpy()
        lbls = labels.view(-1).cpu().numpy()

        all_probs.extend(probs.tolist())
        all_labels.extend(lbls.tolist())

        if comps is not None:
            grouped_ids = [f"{v}_{c}" for v, c in zip(v_ids, comps)]
        else:
            grouped_ids = list(v_ids)
        all_video_ids.extend(grouped_ids)

        running_loss += float(loss.detach().item())
        running_bce += bce_val
        running_ccm += ccm_val
        running_dice += dice_val
        total_steps += 1

    steps = max(1, total_steps)
    mean_bce = running_bce / steps
    mean_dice = running_dice / steps
    val_ccm_val = running_ccm / steps
    val_loss_val = running_loss / steps

    if is_phdnet and len(all_z_ccm) > 0:
        z_all = torch.cat(all_z_ccm, dim=0)
        y_all = torch.cat(all_y_ccm, dim=0).view(-1)
        real_idx = torch.nonzero(y_all == 0, as_tuple=False).squeeze(-1)
        fake_idx = torch.nonzero(y_all == 1, as_tuple=False).squeeze(-1)
        if real_idx.numel() > 0 and fake_idx.numel() > 0:
            gen = torch.Generator().manual_seed(42)
            n_real = min(512, int(real_idx.numel()))
            n_fake = min(512, int(fake_idx.numel()))
            sel_real = real_idx[torch.randperm(int(real_idx.numel()), generator=gen)[:n_real]]
            sel_fake = fake_idx[torch.randperm(int(fake_idx.numel()), generator=gen)[:n_fake]]
            sel_idx = torch.cat([sel_real, sel_fake], dim=0)
            z_bal = z_all[sel_idx].to(device)
            y_bal = y_all[sel_idx].to(device)
            val_ccm_val = float(criterion.ccm(z_bal, y_bal).detach().item())
            val_loss_val = mean_bce + float(criterion.lambda_ccm) * val_ccm_val + float(criterion.lambda_dice) * mean_dice

    val_stats = {
        "val_loss": round(val_loss_val, 4),
        "val_bce": round(mean_bce, 4),
        "val_ccm": round(val_ccm_val, 4),
        "val_dice": round(mean_dice, 4),
        "val_pixel_dice": round(pixel_dice_sum / pixel_mask_count, 4) if pixel_mask_count > 0 else 0.0,
        "val_pixel_iou": round(pixel_iou_sum / pixel_mask_count, 4) if pixel_mask_count > 0 else 0.0,
    }
    frame_metrics = compute_classification_metrics(np.array(all_labels), np.array(all_probs))
    video_metrics = aggregate_video_metrics(all_video_ids, all_labels, all_probs)

    return frame_metrics, video_metrics, val_stats


# ==============================================================================
# Stage 2: Dondurulmuş Omurga ile LocalizationHead İnce Ayarı
# ==============================================================================

def run_stage2_loc_finetune(
    model: nn.Module,
    criterion: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    scaler: Optional[torch.cuda.amp.GradScaler],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    args: argparse.Namespace,
    stage2_epochs: int,
    ckpt_dir: Path,
    source_ckpt_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], float, Optional[str]]:
    """Stage 2: Backbone ve sınıflandırıcıyı dondurup yalnızca localization_head'i ince ayar yapar."""
    if source_ckpt_path is not None and source_ckpt_path.is_file():
        logger.info("Stage 2 için kontrol noktası yükleniyor: %s", source_ckpt_path)
        ckpt_data = torch.load(source_ckpt_path, map_location=device)
        incompatible = model.load_state_dict(ckpt_data["model_state_dict"], strict=False)
        if incompatible.missing_keys:
            logger.warning("Stage 2 checkpoint eksik anahtarlar: %s", incompatible.missing_keys)

    for name, param in model.named_parameters():
        param.requires_grad = ("localization_head" in name)

    def set_stage2_train_mode(m: nn.Module) -> None:
        m.eval()
        if hasattr(m, "localization_head") and m.localization_head is not None:
            m.localization_head.train()

    decay_params: List[torch.Tensor] = []
    no_decay_params: List[torch.Tensor] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay_params if is_no_decay(name, param) else decay_params).append(param)

    candidate_groups = [
        {"params": decay_params, "lr": args.stage2_lr, "weight_decay": args.weight_decay, "name": "loc_decay"},
        {"params": no_decay_params, "lr": args.stage2_lr, "weight_decay": 0.0, "name": "loc_no_decay"},
    ]
    param_groups = [g for g in candidate_groups if len(g["params"]) > 0]
    if not param_groups:
        logger.warning("Stage 2 için eğitilebilir localization_head parametresi bulunamadı, atlanıyor.")
        return [], -1.0, None

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    logger.info(
        "Stage 2 Localization Fine-Tuning başlıyor: epochs=%d, lr=%.2e, decay=%d, no_decay=%d",
        stage2_epochs, args.stage2_lr,
        sum(p.numel() for p in decay_params),
        sum(p.numel() for p in no_decay_params),
    )

    optimizer = torch.optim.AdamW(param_groups)
    steps_per_epoch = max(1, len(train_loader))
    eta_min_ratio = min(1.0, max(0.0, args.eta_min / max(1e-12, args.stage2_lr)))
    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        warmup_epochs=1 if stage2_epochs > 1 else 0,
        total_epochs=stage2_epochs,
        steps_per_epoch=steps_per_epoch,
        last_step=-1,
        eta_min_ratio=eta_min_ratio,
    )
    stage2_ema: Optional[ModelEMA] = None if args.no_ema else ModelEMA(model, decay=0.995)

    best_staged_ckpt_path = ckpt_dir / f"best_staged_{args.model}_{args.ablation}.pt"
    best_staged_pix_dice = -1.0
    stage2_history: List[Dict[str, Any]] = []

    for s2_epoch in range(1, stage2_epochs + 1):
        t0 = time.perf_counter()
        set_stage2_train_mode(model)
        running_loss = 0.0
        running_dice = 0.0
        running_rrr = 0.0
        running_weak = 0.0
        total_steps = 0

        for batch in train_loader:
            rgb = batch["rgb"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            has_mask = batch["has_mask"].to(device, non_blocking=True)
            is_sbi_raw = batch.get("is_sbi")
            is_sbi = is_sbi_raw.to(device, non_blocking=True) if is_sbi_raw is not None else None

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                outputs = model(rgb, compute_mask=True)
                loss_dict = criterion(
                    outputs, labels, mask_targets=mask, has_mask=has_mask,
                    is_sbi=is_sbi,
                    classifier=getattr(model, "classify_from_pooled", getattr(model, "classifier", None)),
                    loc_only=True,
                )
                loss = loss_dict["total_loss"]
                dice_val = float(loss_dict.get("dice_loss") or 0.0)
                rrr_val = float(loss_dict.get("rrr_loss", 0.0))
                weak_val = float(loss_dict.get("weak_mask_loss", 0.0))

            if loss.requires_grad:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=2.0)
                    optimizer.step()

                if stage2_ema is not None:
                    stage2_ema.update(model, only_trainable=True)

            scheduler.step()
            running_loss += float(loss.detach().item())
            running_dice += dice_val
            running_rrr += rrr_val
            running_weak += weak_val
            total_steps += 1

        if device.type == "cuda":
            torch.cuda.empty_cache()

        eval_model = stage2_ema.ema if stage2_ema is not None else model
        val_frame, val_video, val_stats = evaluate_validation(
            eval_model=eval_model,
            criterion=criterion,
            dataloader=val_loader,
            device=device,
            is_phdnet=True,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )

        if device.type == "cuda":
            torch.cuda.empty_cache()

        steps = max(1, total_steps)
        dt = time.perf_counter() - t0
        pix_dice = val_stats["val_pixel_dice"]
        pix_iou = val_stats["val_pixel_iou"]
        vid_auc = val_video["auc"]

        logger.info(
            "Epoch [S2 %d/%d] (%.1fs) | TrainLoc=%.4f (Dice=%.4f, RRR=%.4f, Weak=%.4f) | "
            "Val PixDice=%.4f, Val PixIoU=%.4f | Val Video-AUC=%.4f (zero drift check)",
            s2_epoch, stage2_epochs, dt,
            running_loss / steps, running_dice / steps, running_rrr / steps, running_weak / steps,
            pix_dice, pix_iou, vid_auc,
        )

        stage2_history.append({
            "stage2_epoch": s2_epoch,
            "train_loss": round(running_loss / steps, 4),
            "train_dice": round(running_dice / steps, 4),
            "train_rrr": round(running_rrr / steps, 4),
            "train_weak": round(running_weak / steps, 4),
            "val_pixel_dice": pix_dice,
            "val_pixel_iou": pix_iou,
            "val_video_auc": vid_auc,
            "frame_metrics": val_frame,
            "video_metrics": val_video,
            "duration_sec": round(dt, 2),
        })

        if pix_dice > best_staged_pix_dice:
            best_staged_pix_dice = pix_dice
            best_state = stage2_ema.ema.state_dict() if stage2_ema is not None else model.state_dict()
            torch.save({
                "stage2_epoch": s2_epoch,
                "model_name": args.model,
                "ablation_mode": args.ablation,
                "model_state_dict": best_state,
                "best_staged_pixel_dice": best_staged_pix_dice,
                "best_video_auc": vid_auc,
                "frame_metrics": val_frame,
                "video_metrics": val_video,
                "args": vars(args),
            }, best_staged_ckpt_path)
            logger.info("  --> Yeni en iyi Stage 2 modeli kaydedildi! PixDice=%.4f -> %s",
                        best_staged_pix_dice, best_staged_ckpt_path)

    return stage2_history, best_staged_pix_dice, str(best_staged_ckpt_path)


# ==============================================================================
# Ana Eğitim Fonksiyonu
# ==============================================================================

def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    """Argümanlara göre tam eğitim döngüsünü koşturur."""
    # 1. Determinizm
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # 2. Cihaz ve AMP Yapılandırması
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = args.amp and (device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        try:
            cuda_idx = device.index if device.index is not None else 0
            torch.cuda.set_per_process_memory_fraction(0.92, device=cuda_idx)
        except Exception as ex:
            logger.warning("CUDA bellek sınırı ayarlanamadı: %s", ex)
        logger.info("cuDNN benchmark etkinleştirildi ve CUDA VRAM sınırı %%92 olarak ayarlandı.")

    if use_amp and torch.cuda.is_available() and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        scaler = None  # bfloat16 ölçekleyici gerektirmez
        logger.info("AMP etkin: bfloat16 hassasiyeti seçildi (RTX 5080 uyumlu).")
    elif use_amp:
        amp_dtype = torch.float16
        scaler = torch.cuda.amp.GradScaler(enabled=True)
        logger.info("AMP etkin: float16 hassasiyeti ve GradScaler seçildi.")
    else:
        amp_dtype = torch.float32
        scaler = None
        logger.info("AMP devre dışı: float32 kullanılıyor.")

    # 3. Dizinler
    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    # 4. Veri Seti Oluşturma
    if args.smoke_test:
        logger.info("DUMAN TESTİ (Smoke Test): Sentetik veri kümeleri oluşturuluyor...")
        train_ds = SyntheticSmokeDataset(num_samples=128, target_size=224, seed=args.seed)
        val_ds = SyntheticSmokeDataset(num_samples=64, target_size=224, seed=args.seed + 1)
        batch_size = min(args.batch_size, 32)
        val_batch_size = min(batch_size * 2, 64)
        epochs = min(args.epochs, 2)
        num_workers = 0
    else:
        manifest_path = args.manifest_path
        if manifest_path is None and args.data_root is None:
            default_manifest = PROJECT_ROOT / "data" / "processed_faces" / "manifest_ffpp.json"
            if default_manifest.is_file():
                manifest_path = str(default_manifest)
                logger.info("Varsayılan manifest bulundu ve kullanılıyor: %s", manifest_path)

        logger.info("Gerçek veri yükleniyor (data_root=%s, manifest_path=%s)...", args.data_root, manifest_path)
        splits = build_or_load_ffpp_splits()
        train_ds = DeepfakeFaceDataset(
            data_root=args.data_root,
            manifest_path=manifest_path,
            split="train",
            compressions=args.compressions,
            manipulations=["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"],
            is_train=True,
            target_size=224,
        )
        val_ds = DeepfakeFaceDataset(
            data_root=args.data_root,
            manifest_path=manifest_path,
            split="val",
            compressions=args.compressions,
            manipulations=["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"],
            is_train=False,
            target_size=224,
        )
        batch_size = args.batch_size
        val_batch_size = min(batch_size, 128)
        epochs = args.epochs
        num_workers = args.num_workers

    loader_kwargs: Dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = args.prefetch_factor

    # Dengeleyici Örnekleyici (BalancedBatchSampler)
    try:
        train_sampler = BalancedBatchSampler(train_ds, batch_size=batch_size, seed=args.seed)
        train_loader = DataLoader(
            train_ds,
            batch_sampler=train_sampler,
            **loader_kwargs,
        )
    except Exception as e:
        logger.warning("BalancedBatchSampler oluşturulamadı (%s), standart DataLoader kullanılıyor.", e)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            **loader_kwargs,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=val_batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    logger.info("Eğitim örnek sayısı: %d | Doğrulama örnek sayısı: %d | Batch boyutu: Train=%d, Val=%d | Workers=%d",
                len(train_ds), len(val_ds), batch_size, val_batch_size, num_workers)

    # 5. Model ve Kayıp
    is_phdnet = (args.model.lower() == "phdnet")
    model, criterion = create_model_and_loss(
        model_name=args.model,
        ablation_mode=args.ablation,
        lambda_dice=args.lambda_dice,
        lambda_ccm=args.lambda_ccm,
        device=device,
        use_pretrained_backbone=not getattr(args, "scratch_backbone", False),
        label_smoothing=args.label_smoothing,
        drop_path_rate=args.drop_path_rate,
        dropout=args.dropout,
        ccm_real_margin=args.ccm_real_margin,
        lambda_rrr=args.lambda_rrr,
        lambda_weak_mask=args.lambda_weak_mask,
    )

    # 6. Optimizer (Diferansiyel Öğrenme Oranı & 4-Grup Weight Decay Ayrımı) ve EMA
    if is_phdnet:
        backbone_decay: List[torch.Tensor] = []
        backbone_no_decay: List[torch.Tensor] = []
        other_decay: List[torch.Tensor] = []
        other_no_decay: List[torch.Tensor] = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            no_decay = is_no_decay(name, param)
            if "spatial_backbone" in name:
                (backbone_no_decay if no_decay else backbone_decay).append(param)
            else:
                (other_no_decay if no_decay else other_decay).append(param)

        backbone_lr = args.backbone_lr_mult * args.lr
        candidate_groups = [
            {"params": backbone_decay, "lr": backbone_lr, "weight_decay": args.weight_decay, "name": "backbone_decay"},
            {"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0, "name": "backbone_no_decay"},
            {"params": other_decay, "lr": args.lr, "weight_decay": args.weight_decay, "name": "other_decay"},
            {"params": other_no_decay, "lr": args.lr, "weight_decay": 0.0, "name": "other_no_decay"},
        ]
        param_groups = [g for g in candidate_groups if len(g["params"]) > 0]
        logger.info(
            "Diferansiyel LR & Weight Decay Ayrımı | "
            "backbone_decay=%d, backbone_no_decay=%d (lr=%.2e) | "
            "other_decay=%d, other_no_decay=%d (lr=%.2e)",
            sum(p.numel() for p in backbone_decay),
            sum(p.numel() for p in backbone_no_decay),
            backbone_lr,
            sum(p.numel() for p in other_decay),
            sum(p.numel() for p in other_no_decay),
            args.lr,
        )
        optimizer = torch.optim.AdamW(param_groups)
    else:
        decay_params: List[torch.Tensor] = []
        no_decay_params: List[torch.Tensor] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            (no_decay_params if is_no_decay(name, param) else decay_params).append(param)
        candidate_groups = [
            {"params": decay_params, "lr": args.lr, "weight_decay": args.weight_decay, "name": "other_decay"},
            {"params": no_decay_params, "lr": args.lr, "weight_decay": 0.0, "name": "other_no_decay"},
        ]
        param_groups = [g for g in candidate_groups if len(g["params"]) > 0]
        optimizer = torch.optim.AdamW(param_groups)

    ema: Optional[ModelEMA] = None if args.no_ema else ModelEMA(model, decay=args.ema_decay)
    if ema is not None:
        logger.info("ModelEMA etkinleştirildi (decay=%.4f).", args.ema_decay)
    else:
        logger.info("ModelEMA devre dışı (--no_ema).")

    best_ckpt_path = ckpt_dir / f"best_{args.model}_{args.ablation}.pt"
    best_cls_ckpt_path = ckpt_dir / f"best_cls_{args.model}_{args.ablation}.pt"
    best_loc_ckpt_path = ckpt_dir / f"best_loc_{args.model}_{args.ablation}.pt"
    latest_ckpt_path = ckpt_dir / f"latest_{args.model}_{args.ablation}.pt"
    history_path = log_dir / f"train_history_{args.model}_{args.ablation}.json"

    start_epoch = 1
    best_forensic_score = -1.0
    best_vid_auc = -1.0
    best_pix_dice = -1.0
    history: List[Dict[str, Any]] = []
    patience_counter = 0

    # Resume kontrolü
    resume_target = None
    if getattr(args, "resume", None):
        if args.resume == "auto":
            if latest_ckpt_path.is_file():
                resume_target = latest_ckpt_path
            elif best_ckpt_path.is_file():
                resume_target = best_ckpt_path
        else:
            cand = Path(args.resume)
            if cand.is_file():
                resume_target = cand
            elif (ckpt_dir / args.resume).is_file():
                resume_target = ckpt_dir / args.resume

    if resume_target is not None and resume_target.is_file():
        logger.info("Kontrol noktası yükleniyor (resume): %s", resume_target)
        ckpt_data = torch.load(resume_target, map_location=device)
        incompatible = model.load_state_dict(ckpt_data["model_state_dict"], strict=False)
        legacy_stages3 = [
            k for k in incompatible.unexpected_keys
            if k.startswith("spatial_backbone.stages_3.")
        ]
        unexpected_non_legacy = [
            k for k in incompatible.unexpected_keys
            if not k.startswith("spatial_backbone.stages_3.")
        ]
        if legacy_stages3:
            logger.info("Eski checkpoint'ten %d adet `spatial_backbone.stages_3.*` anahtarı yoksayıldı.", len(legacy_stages3))
        if incompatible.missing_keys or unexpected_non_legacy:
            logger.warning(
                "Checkpoint yükleme uyumsuzluğu | missing=%s | unexpected=%s",
                incompatible.missing_keys, unexpected_non_legacy,
            )

        if ema is not None:
            if "ema_state_dict" in ckpt_data and ckpt_data["ema_state_dict"] is not None:
                ema.load_state_dict(ckpt_data["ema_state_dict"])
                logger.info("EMA durumu kontrol noktasından yüklendi (updates=%d).", ema.updates)
            else:
                ema = ModelEMA(model, decay=args.ema_decay)
                logger.info("Checkpoint'te EMA bulunamadı; yüklenen model ağırlıklarından yeni EMA başlatıldı.")

        if "optimizer_state_dict" in ckpt_data and optimizer is not None:
            try:
                optimizer.load_state_dict(ckpt_data["optimizer_state_dict"])
            except Exception as e:
                logger.warning("Optimizer durumu yüklenemedi (%s), sıfırdan devam ediliyor.", e)

        start_epoch = ckpt_data.get("epoch", 0) + 1
        best_forensic_score = float(ckpt_data.get("best_forensic_score", -1.0))
        best_vid_auc = float(ckpt_data.get("best_video_auc", -1.0))
        best_pix_dice = float(ckpt_data.get("best_pixel_dice", -1.0))
        patience_counter = int(ckpt_data.get("patience_counter", 0))
        logger.info("--> Kaldığı yer: Epoch %d | En İyi Forensic: %.4f | Video-AUC: %.4f | PixDice: %.4f | Sabır: %d",
                    start_epoch, best_forensic_score, best_vid_auc, best_pix_dice, patience_counter)

        if history_path.is_file():
            try:
                with open(history_path, "r", encoding="utf-8") as f:
                    old_hist_data = json.load(f)
                if isinstance(old_hist_data, dict) and "history" in old_hist_data:
                    history = [h for h in old_hist_data["history"] if h.get("epoch", 0) < start_epoch]
                    if best_forensic_score <= 0 and "best_forensic_score" in old_hist_data:
                        best_forensic_score = float(old_hist_data["best_forensic_score"])
                    if best_vid_auc <= 0 and "best_video_auc" in old_hist_data:
                        best_vid_auc = float(old_hist_data["best_video_auc"])
                    if best_pix_dice <= 0 and "best_pixel_dice" in old_hist_data:
                        best_pix_dice = float(old_hist_data["best_pixel_dice"])
            except Exception as ex:
                logger.warning("Geçmiş log dosyası okunamadı: %s", ex)

    steps_per_epoch = max(1, len(train_loader))
    start_step = (start_epoch - 1) * steps_per_epoch
    eta_min_ratio = max(0.0, min(1.0, args.eta_min / max(args.lr, 1e-12)))
    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        warmup_epochs=min(2, epochs),
        total_epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        last_step=start_step - 1 if start_step > 0 else -1,
        eta_min_ratio=eta_min_ratio,
    )

    # 7. Eğitim Döngüsü
    logger.info("Eğitim başlıyor: %s (ablasyon=%s, başlangıç_epoch=%d, toplam_epoch=%d, lr=%.1e, sabır=%d)",
                args.model, args.ablation, start_epoch, epochs, args.lr, args.early_stop_patience)

    t_start = time.perf_counter()

    skip_stage1 = bool(getattr(args, "freeze_backbone_for_loc", False) and resume_target is not None and resume_target.is_file())
    if skip_stage1:
        logger.info("--freeze_backbone_for_loc ve --resume aktif: Stage 1 atlanıyor, doğrudan Stage 2 çalıştırılıyor.")

    for epoch in ([] if skip_stage1 else range(start_epoch, epochs + 1)):
        t0 = time.perf_counter()
        if is_phdnet and args.ablation != "no_ccm":
            if args.ccm_warmup_epochs > 0:
                criterion.lambda_ccm = args.lambda_ccm * min(1.0, epoch / max(1, args.ccm_warmup_epochs))
            else:
                criterion.lambda_ccm = args.lambda_ccm

        train_res = train_one_epoch(
            model=model,
            criterion=criterion,
            dataloader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            is_phdnet=is_phdnet,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            ema=ema,
        )

        if device.type == "cuda":
            torch.cuda.empty_cache()

        eval_model = ema.ema if ema is not None else model
        val_frame, val_video, val_stats = evaluate_validation(
            eval_model=eval_model,
            criterion=criterion,
            dataloader=val_loader,
            device=device,
            is_phdnet=is_phdnet,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
        )

        if device.type == "cuda":
            torch.cuda.empty_cache()

        current_lr = float(optimizer.param_groups[-1]["lr"])
        dt = time.perf_counter() - t0

        opt_th = val_video.get("optimal_threshold", 0.5)
        opt_f1 = val_video.get("opt_f1", val_video["f1"])
        opt_acc = val_video.get("opt_accuracy", val_video["accuracy"])
        pix_dice = val_stats["val_pixel_dice"]
        forensic_score = round(0.75 * val_video["auc"] + 0.25 * (pix_dice if pix_dice is not None else 0.0), 4)

        logger.info(
            "Epoch [%d/%d] (%.1fs) | Train=%.4f (BCE=%.4f, CCM=%.4f, Dice=%.4f, RRR=%.4f, Weak=%.4f) | "
            "Val=%.4f (BCE=%.4f, CCM=%.4f, Dice=%.4f | PixDice=%.4f, PixIoU=%.4f) | "
            "Kare AUC=%.4f | Video AUC=%.4f, EER=%.4f | Forensic=%.4f | "
            "F1(0.5)=%.4f | Opt-F1(τ=%.2f)=%.4f, Opt-Acc=%.4f | LR=%.2e",
            epoch, epochs, dt,
            train_res["loss"], train_res["bce"], train_res["ccm"], train_res["dice"],
            train_res["rrr"], train_res["weak"],
            val_stats["val_loss"], val_stats["val_bce"], val_stats["val_ccm"], val_stats["val_dice"],
            pix_dice, val_stats["val_pixel_iou"],
            val_frame["auc"],
            val_video["auc"], val_video["eer"], forensic_score,
            val_video["f1"], opt_th, opt_f1, opt_acc,
            current_lr,
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_res["loss"],
            "train_bce": train_res["bce"],
            "train_ccm": train_res["ccm"],
            "train_dice": train_res["dice"],
            "train_rrr": train_res["rrr"],
            "train_weak": train_res["weak"],
            "val_loss": val_stats["val_loss"],
            "val_bce": val_stats["val_bce"],
            "val_ccm": val_stats["val_ccm"],
            "val_dice": val_stats["val_dice"],
            "val_pixel_dice": pix_dice,
            "val_pixel_iou": val_stats["val_pixel_iou"],
            "forensic_score": forensic_score,
            "frame_metrics": val_frame,
            "video_metrics": val_video,
            "lr": current_lr,
            "duration_sec": round(dt, 2),
        }
        history.append(epoch_record)

        # Bağımsız en iyi sınıflandırma ve lokalizasyon kontrol noktaları + bileşik Forensic kontrol noktası
        vid_auc = val_video["auc"]
        best_model_state = ema.ema.state_dict() if ema is not None else model.state_dict()
        ckpt_base_payload = {
            "epoch": epoch,
            "model_name": args.model,
            "ablation_mode": args.ablation,
            "model_state_dict": best_model_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "forensic_score": forensic_score,
            "frame_metrics": val_frame,
            "video_metrics": val_video,
            "args": vars(args),
        }

        if vid_auc > best_vid_auc:
            best_vid_auc = vid_auc
            torch.save({
                **ckpt_base_payload,
                "best_forensic_score": max(best_forensic_score, forensic_score),
                "best_video_auc": best_vid_auc,
                "best_pixel_dice": max(best_pix_dice, pix_dice if pix_dice is not None else -1.0),
            }, best_cls_ckpt_path)
            logger.info("  --> Yeni en iyi Video-AUC kaydedildi: %.4f -> %s", best_vid_auc, best_cls_ckpt_path)

        if pix_dice is not None and pix_dice > best_pix_dice:
            best_pix_dice = pix_dice
            torch.save({
                **ckpt_base_payload,
                "best_forensic_score": max(best_forensic_score, forensic_score),
                "best_video_auc": best_vid_auc,
                "best_pixel_dice": best_pix_dice,
            }, best_loc_ckpt_path)
            logger.info("  --> Yeni en iyi Pixel-Dice kaydedildi: %.4f -> %s", best_pix_dice, best_loc_ckpt_path)

        early_stop_triggered = False
        if forensic_score > best_forensic_score:
            best_forensic_score = forensic_score
            patience_counter = 0
            torch.save({
                **ckpt_base_payload,
                "best_forensic_score": best_forensic_score,
                "best_video_auc": best_vid_auc,
                "best_pixel_dice": best_pix_dice,
            }, best_ckpt_path)
            logger.info("  --> Yeni en iyi bileşik model kaydedildi! Forensic=%.4f (AUC=%.4f, PixDice=%.4f) -> %s",
                        best_forensic_score, vid_auc, pix_dice if pix_dice is not None else 0.0, best_ckpt_path)
        else:
            patience_counter += 1
            if args.early_stop_patience > 0:
                logger.info(
                    "  --> Forensic skor gelişmedi (sabır: %d/%d, en iyi: %.4f, min_epochs: %d).",
                    patience_counter, args.early_stop_patience, best_forensic_score, args.min_epochs
                )
                if epoch >= args.min_epochs and patience_counter >= args.early_stop_patience:
                    early_stop_triggered = True

        # En son kontrol noktası (latest checkpoint) kaydı
        latest_payload: Dict[str, Any] = {
            "epoch": epoch,
            "model_name": args.model,
            "ablation_mode": args.ablation,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "patience_counter": patience_counter,
            "forensic_score": forensic_score,
            "best_forensic_score": best_forensic_score,
            "best_video_auc": best_vid_auc,
            "best_pixel_dice": best_pix_dice,
            "frame_metrics": val_frame,
            "video_metrics": val_video,
            "args": vars(args),
        }
        if ema is not None:
            latest_payload["ema_state_dict"] = ema.state_dict()
        torch.save(latest_payload, latest_ckpt_path)

        # Geçmiş JSON kaydı (erken durdurma break öncesinde yazılır, son epoch asla kaybolmaz)
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump({
                "model": args.model,
                "ablation": args.ablation,
                "best_forensic_score": best_forensic_score,
                "best_video_auc": best_vid_auc,
                "best_pixel_dice": best_pix_dice,
                "history": history,
            }, f, indent=2)

        if early_stop_triggered:
            logger.info(
                "Erken durdurma (Early Stopping) tetiklendi: Forensic skor %d epoch boyunca gelişmedi.",
                patience_counter
            )
            break

        # Süre / Saat Sınırı Kontrolü (Graceful Stop)
        should_stop = False
        if getattr(args, "max_duration_minutes", None) is not None:
            elapsed_min = (time.perf_counter() - t_start) / 60.0
            if elapsed_min >= args.max_duration_minutes:
                logger.info("Zaman limiti aşıldı (%.1f / %.1f dk). Eğitim güvenli şekilde durduruluyor.",
                            elapsed_min, args.max_duration_minutes)
                should_stop = True

        if getattr(args, "stop_at_local_time", None):
            try:
                import datetime
                now = datetime.datetime.now()
                target_parts = args.stop_at_local_time.strip().split(":")
                target_h, target_m = int(target_parts[0]), int(target_parts[1])
                target_dt = now.replace(hour=target_h, minute=target_m, second=0, microsecond=0)
                if now >= target_dt:
                    logger.info("Hedef durdurma saatine (%s) ulaşıldı. Eğitim güvenli şekilde durduruluyor.",
                                args.stop_at_local_time)
                    should_stop = True
            except Exception as ex:
                logger.warning("stop_at_local_time kontrol hatası: %s", ex)

        if should_stop:
            logger.info("Eğitim kullanıcı tarafından belirlenen zaman sınırında tamamlandı.")
            break

    stage2_epochs = min(args.stage2_loc_epochs, 1) if args.smoke_test else args.stage2_loc_epochs
    stage2_history: List[Dict[str, Any]] = []
    best_staged_pix_dice = -1.0
    best_staged_ckpt: Optional[str] = None

    if is_phdnet and stage2_epochs > 0:
        if skip_stage1:
            s2_source = None
        elif best_cls_ckpt_path.is_file():
            s2_source = best_cls_ckpt_path
        elif best_ckpt_path.is_file():
            s2_source = best_ckpt_path
        else:
            s2_source = None

        stage2_history, best_staged_pix_dice, best_staged_ckpt = run_stage2_loc_finetune(
            model=model,
            criterion=criterion,
            train_loader=train_loader,
            val_loader=val_loader,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            amp_dtype=amp_dtype,
            args=args,
            stage2_epochs=stage2_epochs,
            ckpt_dir=ckpt_dir,
            source_ckpt_path=s2_source,
        )

        with open(history_path, "w", encoding="utf-8") as f:
            json.dump({
                "model": args.model,
                "ablation": args.ablation,
                "best_forensic_score": best_forensic_score,
                "best_video_auc": best_vid_auc,
                "best_pixel_dice": best_pix_dice,
                "best_staged_pixel_dice": best_staged_pix_dice,
                "history": history,
                "stage2_loc_history": stage2_history,
            }, f, indent=2)

    total_time = time.perf_counter() - t_start
    logger.info("Eğitim tamamlandı! Toplam süre: %.1f sn | En iyi Video-AUC: %.4f | En iyi Staged PixDice: %.4f",
                total_time, best_vid_auc, best_staged_pix_dice)

    return {
        "best_video_auc": best_vid_auc,
        "best_checkpoint": str(best_ckpt_path),
        "best_staged_checkpoint": best_staged_ckpt,
        "best_staged_pixel_dice": best_staged_pix_dice,
        "history_file": str(history_path),
        "total_time_sec": total_time,
    }


# ==============================================================================
# CLI ve Giriş Noktası
# ==============================================================================

def parse_args(raw_args: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PHD-Net / Meso-4 Eğitim Betiği")
    parser.add_argument("--model", type=str, default="phdnet", choices=["phdnet", "meso4"],
                        help="Eğitilecek model mimarisi")
    parser.add_argument("--ablation", type=str, default="full",
                        choices=["full", "no_qpc", "no_lfg", "no_dfsc", "no_ccm", "classical_freq"],
                        help="Ablasyon varyantı")
    parser.add_argument("--data_root", type=str, default=None,
                        help="Kırpılmış yüz veri kümesi kök dizini (varsayılan: data/processed_faces)")
    parser.add_argument("--manifest_path", type=str, default=None,
                        help="Önceden üretilmiş manifest.json yolu")
    parser.add_argument("--compressions", nargs="+", default=["c23", "c40"],
                        help="Eğitime dahil edilecek sıkıştırma seviyeleri (c23 c40)")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Toplam eğitim epoch sayısı")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Mini-batch boyutu")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Başlangıç öğrenme oranı (AdamW)")
    parser.add_argument("--backbone_lr_mult", type=float, default=0.25,
                        help="Pretrained uzamsal omurga için LR çarpanı")
    parser.add_argument("--eta_min", type=float, default=1e-6,
                        help="Kosinüs azalma için minimum öğrenme oranı")
    parser.add_argument("--weight_decay", type=float, default=1e-2,
                        help="Ağırlık azalma katsayısı")
    parser.add_argument("--drop_path_rate", type=float, default=0.1,
                        help="EdgeNeXt omurgası için DropPath oranı")
    parser.add_argument("--dropout", type=float, default=0.2,
                        help="Sınıflandırıcı başlık dropout oranı")
    parser.add_argument("--label_smoothing", type=float, default=0.05,
                        help="BCE sınıflandırma kaybı için label smoothing")
    parser.add_argument("--ema_decay", type=float, default=0.999,
                        help="ModelEMA azalma katsayısı")
    parser.add_argument("--no_ema", action="store_true", default=False,
                        help="ModelEMA kullanımını kapat")
    parser.add_argument("--lambda_dice", type=float, default=1.0,
                        help="Dice lokalizasyon kaybı ağırlığı")
    parser.add_argument("--lambda_ccm", type=float, default=0.15,
                        help="Kontrastif kayıp (L_CCM) ağırlığı")
    parser.add_argument("--ccm_warmup_epochs", type=int, default=3,
                        help="CCM kaybı ağırlığı için doğrusal ısınma epoch sayısı")
    parser.add_argument("--ccm_real_margin", type=float, default=0.65,
                        help="CCM gerçek-merkez ayrım marjı")
    parser.add_argument("--lambda_rrr", type=float, default=0.02,
                        help="RRR (Right for the Right Reasons) kaybı ağırlığı")
    parser.add_argument("--lambda_weak_mask", type=float, default=0.02,
                        help="Zayıf maske (border + containment) kaybı ağırlığı")
    parser.add_argument("--stage2_loc_epochs", type=int, default=6,
                        help="Stage 2 dondurulmuş omurga lokalizasyon ince ayar epoch sayısı (0 devre dışı bırakır)")
    parser.add_argument("--stage2_lr", type=float, default=3e-4,
                        help="Stage 2 localization_head öğrenme oranı")
    parser.add_argument("--freeze_backbone_for_loc", action="store_true", default=False,
                        help="--resume ile birlikte kullanıldığında Stage 1'i atlayıp doğrudan Stage 2 çalıştırır")
    parser.add_argument("--min_epochs", type=int, default=12,
                        help="Erken durdurmanın devreye girebileceği minimum epoch sayısı")
    parser.add_argument("--early_stop_patience", type=int, default=8,
                        help="Video-AUC skoruna dayalı erken durdurma sabrı (epoch sayısı)")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader çalışan iş parçacığı sayısı")
    parser.add_argument("--prefetch_factor", type=int, default=2,
                        help="Her worker için önceden yüklenecek batch sayısı")
    parser.add_argument("--amp", action="store_true", default=True,
                        help="CUDA üzerinde Otomatik Karma Hassasiyet (AMP) kullan")
    parser.add_argument("--no_amp", action="store_false", dest="amp",
                        help="AMP kullanımını kapat")
    parser.add_argument("--smoke_test", action="store_true",
                        help="Hızlı 2 epoch sentetik duman testi çalıştır")
    parser.add_argument("--scratch_backbone", action="store_true", default=False,
                        help="Pretrained edgenext_xs yerine rastgele ilklendirilmiş omurga kullan")
    parser.add_argument("--checkpoint_dir", type=str, default=str(PROJECT_ROOT / "outputs" / "checkpoints"),
                        help="Model kontrol noktalarının kaydedileceği dizin")
    parser.add_argument("--log_dir", type=str, default=str(PROJECT_ROOT / "outputs" / "logs"),
                        help="Eğitim geçmişinin kaydedileceği log dizini")
    parser.add_argument("--device", type=str, default=None,
                        help="Cihaz (cuda, cpu vb.)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Rastgelelik tohumu")
    parser.add_argument("--resume", type=str, default=None, nargs="?", const="auto",
                        help="Önceki kontrol noktasından eğitime devam et ('auto' veya dosya yolu)")
    parser.add_argument("--max_duration_minutes", type=float, default=None,
                        help="Maksimum eğitim süresi (dakika). Süre dolduğunda epoch bitiminde güvenli durur.")
    parser.add_argument("--stop_at_local_time", type=str, default=None,
                        help="Eğitimin durdurulacağı yerel saat (ör. '13:15' veya '13:30').")

    return parser.parse_args(raw_args)


if __name__ == "__main__":
    cli_args = parse_args()
    run_training(cli_args)
