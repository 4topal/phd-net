"""PHD-Net ve Meso-4 Çoklu-Protokol Değerlendirme Hattı (Evaluation Pipeline).

Protokoller:
1. Protokol 1 — Within-Dataset (FF++ Test Ayrımı):
   - FF++ 140 test videosu (veya türetilmiş çiftleri) üzerinde:
     * `c23` sıkıştırma seviyesinde Kare ve Video AUC, EER, AP, F1, Accuracy
     * `c40` sıkıştırma seviyesinde Kare ve Video AUC, EER, AP, F1, Accuracy
     * Birleşik (`c23 + c40`) Kare ve Video metrikleri
     * Resmi maskeli alt kümelerde (`Deepfakes`, `Face2Face`) Piksel Düzeyi Dice ve IoU
2. Protokol 2 — Cross-Manipulation (Görülmemiş Manipülasyonlar):
   - Eğitimde yer almayan `FaceShifter` ve `DeepFakeDetection` (`c23` ve `c40`) üzerinde
     sıfır-atış (zero-shot) Kare ve Video AUC, EER, AP, F1
3. Protokol 3 — Cross-Dataset (Celeb-DF v2):
   - Resmi 518 test videosu (`List_of_testing_videos.txt`) üzerinde sıfır-atış
     Kare ve Video AUC, EER, AP, F1
4. Çıkarım Gecikmesi ve Hız Analizi:
   - `compute_mask=False` (hızlı tespit) ve `compute_mask=True` (adli yerelleştirme)
     modlarında medyan gecikme (ms) ve FPS ölçümü.

Tüm sonuçlar konsola özetlenir ve `outputs/logs/evaluation_report.json` dosyasına kaydedilir.
"""

from __future__ import annotations

import argparse
import inspect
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
from torch.utils.data import DataLoader, Dataset

# sklearn / metrik yardımcıları
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from train import (
    compute_eer,
    create_model_and_loss,
    find_optimal_threshold,
)

# Veri seti ve yollar
from dataset import (
    DeepfakeFaceDataset,
    SyntheticSmokeDataset,
    build_or_load_ffpp_splits,
    check_celebdf_official_status,
    parse_celebdf_test_list,
)
from mesonet import Meso4
from phasefreq_net import PHDNet
from project_paths import PROJECT_ROOT, get_celebdf_root, get_ffpp_root

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phdnet.evaluate")


# ==============================================================================
# Piksel Düzeyi Dice ve IoU Hesaplayıcı
# ==============================================================================

def compute_pixel_metrics(
    pred_masks: torch.Tensor,
    target_masks: torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Piksel düzeyinde adli yerelleştirme Dice ve IoU skorlarını hesaplar."""
    if pred_masks.numel() == 0 or target_masks.numel() == 0:
        return {"dice": 0.0, "iou": 0.0}

    probs = torch.sigmoid(pred_masks)
    binary_pred = (probs >= threshold).float()
    targets = target_masks.float()

    intersection = (binary_pred * targets).sum(dim=(-2, -1))
    pred_sum = binary_pred.sum(dim=(-2, -1))
    target_sum = targets.sum(dim=(-2, -1))

    dice_per_sample = (2.0 * intersection + 1e-6) / (pred_sum + target_sum + 1e-6)
    union_per_sample = pred_sum + target_sum - intersection
    iou_per_sample = (intersection + 1e-6) / (union_per_sample + 1e-6)

    return {
        "dice": round(float(dice_per_sample.mean().item()), 4),
        "iou": round(float(iou_per_sample.mean().item()), 4),
    }


def compute_calibrated_classification_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    val_threshold: float = 0.5,
) -> Dict[str, float]:
    """Test etiketlerine dokunmadan sabit (0.50) ve val-kalibreli eşiklerle metrikleri hesaplar."""
    y_t = np.asarray(y_true, dtype=int).reshape(-1)
    y_p = np.asarray(y_probs, dtype=float).reshape(-1)

    pred_05 = (y_p >= 0.5).astype(int)
    pred_val = (y_p >= float(val_threshold)).astype(int)
    f1_05 = float(f1_score(y_t, pred_05, zero_division=0))
    acc_05 = float(accuracy_score(y_t, pred_05))
    f1_val = float(f1_score(y_t, pred_val, zero_division=0))
    acc_val = float(accuracy_score(y_t, pred_val))

    if len(np.unique(y_t)) < 2:
        auc, eer, ap = 0.5, 0.5, 0.5
    else:
        try:
            auc = float(roc_auc_score(y_t, y_p))
        except Exception:
            auc = 0.5
        eer = float(compute_eer(y_t, y_p))
        try:
            ap = float(average_precision_score(y_t, y_p))
        except Exception:
            ap = 0.5

    return {
        "auc": round(auc, 4),
        "eer": round(eer, 4),
        "ap": round(ap, 4),
        "f1_at_0.50": round(f1_05, 4),
        "acc_at_0.50": round(acc_05, 4),
        "val_calibrated_threshold": round(float(val_threshold), 4),
        "f1_at_val_thresh": round(f1_val, 4),
        "acc_at_val_thresh": round(acc_val, 4),
    }


def aggregate_calibrated_video_metrics(
    video_ids: Sequence[str],
    y_true: Sequence[int],
    y_probs: Sequence[float],
    val_threshold: float = 0.5,
) -> Dict[str, float]:
    """Video düzeyinde ortalama olasılıkları hesaplayıp val-kalibreli metrikleri döndürür."""
    v_probs_dict: Dict[str, List[float]] = defaultdict(list)
    v_labels_dict: Dict[str, int] = {}
    for vid, lbl, prob in zip(video_ids, y_true, y_probs):
        v_probs_dict[vid].append(float(prob))
        v_labels_dict[vid] = int(lbl)

    v_ids = sorted(v_probs_dict.keys())
    v_mean_probs = np.array([float(np.mean(v_probs_dict[v])) for v in v_ids], dtype=float)
    v_true_labels = np.array([v_labels_dict[v] for v in v_ids], dtype=int)
    return compute_calibrated_classification_metrics(
        v_true_labels, v_mean_probs, val_threshold=val_threshold
    )


# ==============================================================================
# Veri Kümesi Üzerinde İleri Çıkarım Döngüsü
# ==============================================================================

@torch.no_grad()
def run_dataset_inference(
    model: nn.Module,
    dataset: Dataset,
    batch_size: int = 64,
    num_workers: int = 4,
    device: torch.device = torch.device("cpu"),
    is_phdnet: bool = True,
    collect_masks: bool = False,
    prefetch_factor: Optional[int] = 2,
) -> Dict[str, Any]:
    """Verilen veri seti üzerinde model tahminlerini toplar."""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        prefetch_factor=(prefetch_factor if num_workers > 0 else None),
    )

    all_probs: List[float] = []
    all_labels: List[int] = []
    all_vids: List[str] = []
    all_manips: List[str] = []
    all_comps: List[str] = []

    pred_masks_list: List[torch.Tensor] = []
    target_masks_list: List[torch.Tensor] = []
    real_mask_prob_sum = 0.0
    real_mask_fp_px = 0
    real_mask_total_px = 0
    n_real_frames = 0

    model.eval()

    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        labels = batch["label"].cpu().numpy()
        vids = batch["video_id"]
        manips = batch["manipulation"]
        comps = batch["compression"]

        if is_phdnet:
            out = model(rgb, compute_mask=collect_masks)
            logits = out["logits"]
            if collect_masks and out.get("mask_logits") is not None:
                has_m = batch["has_mask"].bool()
                non_empty_gt = batch["mask"].flatten(1).sum(dim=1) > 0
                fake_masked_idx = torch.nonzero(
                    (batch["label"] == 1) & has_m & non_empty_gt, as_tuple=False
                ).squeeze(-1)
                if fake_masked_idx.numel() > 0:
                    pred_masks_list.append(out["mask_logits"][fake_masked_idx].detach().cpu())
                    target_masks_list.append(batch["mask"][fake_masked_idx].cpu())

                real_idx = torch.nonzero(batch["label"] == 0, as_tuple=False).squeeze(-1)
                if real_idx.numel() > 0:
                    real_probs = torch.sigmoid(out["mask_logits"][real_idx].detach().float())
                    real_mask_prob_sum += float(real_probs.sum().item())
                    real_mask_fp_px += int((real_probs > 0.5).sum().item())
                    real_mask_total_px += int(real_probs.numel())
                    n_real_frames += int(real_idx.numel())
        else:
            logits = model(rgb)

        probs = torch.sigmoid(logits.float()).view(-1).cpu().numpy()

        all_probs.extend(probs.tolist())
        all_labels.extend(labels.tolist())
        all_vids.extend(list(vids))
        all_manips.extend(list(manips))
        all_comps.extend(list(comps))

    res: Dict[str, Any] = {
        "probs": np.array(all_probs, dtype=float),
        "labels": np.array(all_labels, dtype=int),
        "video_ids": all_vids,
        "manipulations": all_manips,
        "compressions": all_comps,
    }

    real_mean_p = round(real_mask_prob_sum / real_mask_total_px, 4) if real_mask_total_px > 0 else None
    real_fp_rate = round(real_mask_fp_px / real_mask_total_px, 4) if real_mask_total_px > 0 else None

    if collect_masks and pred_masks_list:
        p_masks = torch.cat(pred_masks_list, dim=0)
        t_masks = torch.cat(target_masks_list, dim=0)
        pix_m = compute_pixel_metrics(p_masks, t_masks)
        res["pixel_metrics"] = {
            "dice": pix_m["dice"],
            "iou": pix_m["iou"],
            "real_mask_mean_prob": real_mean_p,
            "real_mask_fp_pixel_rate": real_fp_rate,
            "n_fake_masked_frames": int(p_masks.shape[0]),
            "n_real_frames": n_real_frames,
        }
    else:
        res["pixel_metrics"] = {
            "dice": None,
            "iou": None,
            "real_mask_mean_prob": real_mean_p,
            "real_mask_fp_pixel_rate": real_fp_rate,
            "n_fake_masked_frames": 0,
            "n_real_frames": n_real_frames,
        }

    return res


# ==============================================================================
# Çıkarım Gecikmesi ve Hız Benchmark'ı
# ==============================================================================

def benchmark_inference_latency(
    model: nn.Module,
    is_phdnet: bool,
    device: torch.device,
    image_size: int = 224,
    warmup: int = 50,
    runs: int = 200,
) -> Dict[str, Any]:
    """compute_mask=False ve compute_mask=True için çıkarım gecikmelerini ölçer."""
    dummy_input = torch.rand(1, 3, image_size, image_size, device=device)
    model.eval()

    def measure_fn(forward_fn) -> Dict[str, float]:
        with torch.no_grad():
            for _ in range(warmup):
                forward_fn()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                start_events = [torch.cuda.Event(enable_timing=True) for _ in range(runs)]
                end_events = [torch.cuda.Event(enable_timing=True) for _ in range(runs)]

                for i in range(runs):
                    start_events[i].record()
                    forward_fn()
                    end_events[i].record()

                torch.cuda.synchronize(device)
                times_ms = np.array(
                    [s.elapsed_time(e) for s, e in zip(start_events, end_events)],
                    dtype=np.float64,
                )
            else:
                latencies = []
                for _ in range(runs):
                    t0 = time.perf_counter()
                    forward_fn()
                    latencies.append((time.perf_counter() - t0) * 1000.0)
                times_ms = np.array(latencies, dtype=np.float64)

        median_ms = float(np.median(times_ms))
        mean_ms = float(np.mean(times_ms))
        p95_ms = float(np.percentile(times_ms, 95))
        fps = round(1000.0 / median_ms, 1) if median_ms > 0 else 0.0
        return {
            "median_ms": round(median_ms, 2),
            "mean_ms": round(mean_ms, 2),
            "p95_ms": round(p95_ms, 2),
            "fps": fps,
        }

    results: Dict[str, Any] = {}
    if is_phdnet:
        results["fast_detection_no_mask"] = measure_fn(lambda: model(dummy_input, compute_mask=False))
        results["forensic_localization_with_mask"] = measure_fn(lambda: model(dummy_input, compute_mask=True))
    else:
        results["baseline_meso4"] = measure_fn(lambda: model(dummy_input))

    return results


# ==============================================================================
# Ampirik Video-Level ROC Verisi Hesaplayıcı
# ==============================================================================

def compute_video_roc(
    video_ids: Sequence[str],
    y_true: Sequence[int],
    y_probs: Sequence[float],
) -> Dict[str, Any]:
    """Video bazında ortalanmış tahminler üzerinden ampirik ROC eğrisi (fpr, tpr, thresholds, auc, eer) hesaplar."""
    v_probs_dict: Dict[str, List[float]] = defaultdict(list)
    v_labels_dict: Dict[str, int] = {}

    for vid, label, prob in zip(video_ids, y_true, y_probs):
        v_probs_dict[vid].append(float(prob))
        v_labels_dict[vid] = int(label)

    v_ids = sorted(v_probs_dict.keys())
    v_mean_probs = np.array([float(np.mean(v_probs_dict[v])) for v in v_ids], dtype=float)
    v_true_labels = np.array([v_labels_dict[v] for v in v_ids], dtype=int)

    unique_classes = np.unique(v_true_labels)
    if len(unique_classes) >= 2:
        fpr, tpr, thresholds = roc_curve(v_true_labels, v_mean_probs, pos_label=1)
        try:
            auc = float(roc_auc_score(v_true_labels, v_mean_probs))
        except Exception:
            auc = 0.5
        eer = compute_eer(v_true_labels, v_mean_probs)
    else:
        fpr = np.array([0.0, 1.0], dtype=np.float64)
        tpr = np.array([0.0, 1.0], dtype=np.float64)
        thresholds = np.array([1.0, 0.0], dtype=np.float64)
        auc = 0.5
        eer = 0.5

    return {
        "fpr": np.asarray(fpr, dtype=np.float64),
        "tpr": np.asarray(tpr, dtype=np.float64),
        "thresholds": np.asarray(thresholds, dtype=np.float64),
        "auc": float(auc),
        "eer": float(eer),
    }


# ==============================================================================
# Doğrulama Seti Üzerinden Eşik Kalibrasyonu (Test Sızıntısını Önler)
# ==============================================================================

def calibrate_val_thresholds(
    model: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
    is_phdnet: bool,
) -> Dict[str, Any]:
    """FF++ val split (veya smoke_test sentetik val) üzerinden sabit kare ve video eşiklerini kalibre eder."""
    logger.info(">>> Doğrulama (Val) Spliti Üzerinde Eşik Kalibrasyonu Yapılıyor...")
    if args.smoke_test:
        val_ds = SyntheticSmokeDataset(num_samples=64, target_size=224, seed=404)
    else:
        manifest_p = args.manifest_path
        if manifest_p is None:
            default_manifest = PROJECT_ROOT / "data" / "processed_faces" / "manifest_ffpp.json"
            if default_manifest.is_file():
                manifest_p = str(default_manifest)
        val_ds = DeepfakeFaceDataset(
            data_root=args.data_root,
            manifest_path=manifest_p,
            split="val",
            compressions=["c23", "c40"],
            manipulations=["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"],
            is_train=False,
            target_size=224,
        )

    inf = run_dataset_inference(
        model=model,
        dataset=val_ds,
        batch_size=args.batch_size,
        num_workers=0 if args.smoke_test else args.num_workers,
        device=device,
        is_phdnet=is_phdnet,
        collect_masks=False,
        prefetch_factor=getattr(args, "prefetch_factor", 2),
    )

    val_frame_thresh = float(find_optimal_threshold(inf["labels"], inf["probs"]))
    vids_comb = [f"{v}_{c}" for v, c in zip(inf["video_ids"], inf["compressions"])]
    v_probs_dict: Dict[str, List[float]] = defaultdict(list)
    v_labels_dict: Dict[str, int] = {}
    for vid, lbl, prob in zip(vids_comb, inf["labels"], inf["probs"]):
        v_probs_dict[vid].append(float(prob))
        v_labels_dict[vid] = int(lbl)

    v_ids = sorted(v_probs_dict.keys())
    v_mean_probs = np.array([float(np.mean(v_probs_dict[v])) for v in v_ids], dtype=float)
    v_true_labels = np.array([v_labels_dict[v] for v in v_ids], dtype=int)
    val_video_thresh = float(find_optimal_threshold(v_true_labels, v_mean_probs))

    res = {
        "val_frame_thresh": round(val_frame_thresh, 4),
        "val_video_thresh": round(val_video_thresh, 4),
        "val_samples": int(len(inf["labels"])),
        "val_videos": int(len(v_ids)),
    }
    logger.info(
        "Val eşik kalibrasyonu: frame_thresh=%.4f | video_thresh=%.4f (%d kare, %d video)",
        res["val_frame_thresh"],
        res["val_video_thresh"],
        res["val_samples"],
        res["val_videos"],
    )
    return res


# ==============================================================================
# Protokol 1: Within-Dataset (FF++ Test Seti) Değerlendirmesi
# ==============================================================================

def evaluate_protocol1_ffpp(
    model: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
    is_phdnet: bool,
    val_thresholds: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Protokol 1: FF++ Test spliti üzerinde c23, c40 ve birleşik değerlendirme."""
    logger.info(">>> PROTOKOL 1: Within-Dataset (FF++ Test Ayrımı) Değerlendiriliyor...")

    if args.smoke_test:
        test_ds = SyntheticSmokeDataset(num_samples=96, target_size=224, seed=101)
    else:
        manifest_p = args.manifest_path
        if manifest_p is None:
            default_manifest = PROJECT_ROOT / "data" / "processed_faces" / "manifest_ffpp.json"
            if default_manifest.is_file():
                manifest_p = str(default_manifest)

        test_ds = DeepfakeFaceDataset(
            data_root=args.data_root,
            manifest_path=manifest_p,
            split="test",
            compressions=["c23", "c40"],
            manipulations=["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"],
            is_train=False,
            target_size=224,
        )

    inf = run_dataset_inference(
        model=model,
        dataset=test_ds,
        batch_size=args.batch_size,
        num_workers=0 if args.smoke_test else args.num_workers,
        device=device,
        is_phdnet=is_phdnet,
        collect_masks=is_phdnet,
        prefetch_factor=getattr(args, "prefetch_factor", 2),
    )

    probs = inf["probs"]
    labels = inf["labels"]
    vids = inf["video_ids"]
    comps = np.array(inf["compressions"])
    manips = np.array(inf["manipulations"])

    # 1. Genel Birleşik (c23 + c40)
    # c23 ve c40 kopyalarının ayrı skorlanması için f"{v}_{c}" kullan
    f_thresh = float(val_thresholds["val_frame_thresh"])
    v_thresh = float(val_thresholds["val_video_thresh"])

    vids_comb = [f"{v}_{c}" for v, c in zip(vids, comps)]
    comb_frame = compute_calibrated_classification_metrics(labels, probs, val_threshold=f_thresh)
    comb_video = aggregate_calibrated_video_metrics(vids_comb, labels, probs, val_threshold=v_thresh)
    comb_video_roc = compute_video_roc(vids_comb, labels, probs)

    # 2. c23 Ayrımı (Sadece c23 kareleri; c40 gerçek kareler dahil EDİLMEZ!)
    idx_c23 = (comps == "c23")
    if np.sum(idx_c23) > 0:
        c23_vids = [vids[i] for i, b in enumerate(idx_c23) if b]
        c23_frame = compute_calibrated_classification_metrics(labels[idx_c23], probs[idx_c23], val_threshold=f_thresh)
        c23_video = aggregate_calibrated_video_metrics(c23_vids, labels[idx_c23], probs[idx_c23], val_threshold=v_thresh)
        c23_video_roc = compute_video_roc(c23_vids, labels[idx_c23], probs[idx_c23])
    else:
        c23_frame, c23_video = comb_frame, comb_video
        c23_video_roc = comb_video_roc

    # 3. c40 Ayrımı (Sadece c40 kareleri; c23 gerçek kareler dahil EDİLMEZ!)
    idx_c40 = (comps == "c40")
    if np.sum(idx_c40) > 0:
        c40_vids = [vids[i] for i, b in enumerate(idx_c40) if b]
        c40_frame = compute_calibrated_classification_metrics(labels[idx_c40], probs[idx_c40], val_threshold=f_thresh)
        c40_video = aggregate_calibrated_video_metrics(c40_vids, labels[idx_c40], probs[idx_c40], val_threshold=v_thresh)
        c40_video_roc = compute_video_roc(c40_vids, labels[idx_c40], probs[idx_c40])
    else:
        c40_frame, c40_video = comb_frame, comb_video
        c40_video_roc = comb_video_roc

    metrics = {
        "samples_evaluated": len(labels),
        "combined_c23_c40": {
            "frame_metrics": comb_frame,
            "video_metrics": comb_video,
            "pixel_localization": inf["pixel_metrics"],
        },
        "compression_c23": {
            "frame_metrics": c23_frame,
            "video_metrics": c23_video,
        },
        "compression_c40": {
            "frame_metrics": c40_frame,
            "video_metrics": c40_video,
        },
    }
    roc_data = {
        "combined": comb_video_roc,
        "c23": c23_video_roc,
        "c40": c40_video_roc,
    }
    return metrics, roc_data


# ==============================================================================
# Protokol 2: Cross-Manipulation (Görülmemiş FF++ Manipülasyonları)
# ==============================================================================

def evaluate_protocol2_cross_manipulation(
    model: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
    is_phdnet: bool,
    val_thresholds: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Protokol 2: FaceShifter ve DeepFakeDetection üzerinde sıfır-atış değerlendirme."""
    logger.info(">>> PROTOKOL 2: Cross-Manipulation (FaceShifter & DFD) Değerlendiriliyor...")

    f_thresh = float(val_thresholds["val_frame_thresh"])
    v_thresh = float(val_thresholds["val_video_thresh"])
    results: Dict[str, Any] = {}
    roc_dict: Dict[str, Any] = {}

    for unseen_manip in ["FaceShifter", "DeepFakeDetection"]:
        if args.smoke_test:
            ds = SyntheticSmokeDataset(num_samples=48, target_size=224, seed=202)
        else:
            manifest_p = args.manifest_path
            if manifest_p is None:
                default_manifest = PROJECT_ROOT / "data" / "processed_faces" / "manifest_ffpp.json"
                if default_manifest.is_file():
                    manifest_p = str(default_manifest)

            ds = DeepfakeFaceDataset(
                data_root=args.data_root,
                manifest_path=manifest_p,
                split="test",
                compressions=["c23", "c40"],
                manipulations=[unseen_manip],
                is_train=False,
                target_size=224,
            )

        collect_masks = bool(is_phdnet and unseen_manip == "DeepFakeDetection")
        inf = run_dataset_inference(
            model=model,
            dataset=ds,
            batch_size=args.batch_size,
            num_workers=0 if args.smoke_test else args.num_workers,
            device=device,
            is_phdnet=is_phdnet,
            collect_masks=collect_masks,
            prefetch_factor=getattr(args, "prefetch_factor", 2),
        )

        labels = inf["labels"]
        probs = inf["probs"]
        vids = inf["video_ids"]
        comps = np.array(inf["compressions"])

        vids_comp = [f"{v}_{c}" for v, c in zip(vids, comps)]
        frame_m = compute_calibrated_classification_metrics(labels, probs, val_threshold=f_thresh)
        video_m = aggregate_calibrated_video_metrics(vids_comp, labels, probs, val_threshold=v_thresh)
        video_roc = compute_video_roc(vids_comp, labels, probs)

        # Class balance & deterministic <=8 frames/video balanced frame metrics
        n_real_frames = int(np.sum(labels == 0))
        n_fake_frames = int(np.sum(labels == 1))
        real_vids_set = {vc for vc, lbl in zip(vids_comp, labels) if int(lbl) == 0}
        fake_vids_set = {vc for vc, lbl in zip(vids_comp, labels) if int(lbl) == 1}
        total_frames = max(1, n_real_frames + n_fake_frames)

        by_vc: Dict[str, List[int]] = defaultdict(list)
        for i, vc in enumerate(vids_comp):
            by_vc[vc].append(i)
        rng_bal = np.random.RandomState(42)
        bal_indices: List[int] = []
        for vc in sorted(by_vc.keys()):
            idxs = by_vc[vc]
            if len(idxs) > 8:
                chosen = rng_bal.choice(idxs, size=8, replace=False)
                bal_indices.extend(sorted(chosen.tolist()))
            else:
                bal_indices.extend(idxs)
        bal_idx_arr = np.array(bal_indices, dtype=int)
        balanced_frame_m = compute_calibrated_classification_metrics(
            labels[bal_idx_arr], probs[bal_idx_arr], val_threshold=f_thresh
        )

        manip_entry: Dict[str, Any] = {
            "samples": len(labels),
            "class_balance": {
                "n_real_frames": n_real_frames,
                "n_fake_frames": n_fake_frames,
                "n_real_videos": len(real_vids_set),
                "n_fake_videos": len(fake_vids_set),
                "real_frame_ratio": round(float(n_real_frames / total_frames), 4),
            },
            "frame_metrics": frame_m,
            "balanced_frame_metrics": balanced_frame_m,
            "video_metrics": video_m,
        }

        for comp_tag in ("c23", "c40"):
            idx_c = (comps == comp_tag)
            if np.sum(idx_c) > 0:
                c_vids = [vids[i] for i, b in enumerate(idx_c) if b]
                c_frame = compute_calibrated_classification_metrics(labels[idx_c], probs[idx_c], val_threshold=f_thresh)
                c_video = aggregate_calibrated_video_metrics(c_vids, labels[idx_c], probs[idx_c], val_threshold=v_thresh)
                c_roc = compute_video_roc(c_vids, labels[idx_c], probs[idx_c])
            else:
                c_frame, c_video, c_roc = frame_m, video_m, video_roc
            manip_entry[f"compression_{comp_tag}"] = {
                "frame_metrics": c_frame,
                "video_metrics": c_video,
            }
            roc_dict[f"{unseen_manip}_{comp_tag}"] = c_roc

        if collect_masks and inf.get("pixel_metrics", {}).get("dice") is not None:
            manip_entry["pixel_localization"] = inf["pixel_metrics"]

        results[unseen_manip] = manip_entry
        roc_dict[unseen_manip] = video_roc

    return results, roc_dict


# ==============================================================================
# Protokol 3: Cross-Dataset (Celeb-DF v2)
# ==============================================================================

def evaluate_protocol3_celebdf(
    model: nn.Module,
    args: argparse.Namespace,
    device: torch.device,
    is_phdnet: bool,
    val_thresholds: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Protokol 3: Celeb-DF v2 resmi 518 test videosu üzerinde sıfır-atış değerlendirme."""
    logger.info(">>> PROTOKOL 3: Cross-Dataset (Celeb-DF v2) Değerlendiriliyor...")

    f_thresh = float(val_thresholds["val_frame_thresh"])
    v_thresh = float(val_thresholds["val_video_thresh"])

    if args.smoke_test:
        celeb_ds = SyntheticSmokeDataset(num_samples=64, target_size=224, seed=303)
        sample_count = len(celeb_ds)
        celeb_status = {
            "official_518_test_list": False,
            "has_test_list": False,
            "has_youtube_real": False,
            "protocol_status": "smoke_test_synthetic",
        }
    else:
        celeb_status = check_celebdf_official_status(
            celebdf_root=args.celebdf_root,
            test_list_path=args.celebdf_test_list,
        )
        test_entries = parse_celebdf_test_list(
            celebdf_root=args.celebdf_root,
            test_list_path=args.celebdf_test_list,
        )
        sample_count = len(test_entries)
        test_vid_ids = {str(e.get("video_id", "")) for e in test_entries}
        data_root_path = Path(args.data_root) if args.data_root else PROJECT_ROOT / "data" / "processed_faces"
        celeb_manifest = data_root_path / "manifest_celebdf.json"
        full_celeb_ds = DeepfakeFaceDataset(
            manifest_path=celeb_manifest if celeb_manifest.is_file() else None,
            data_root=data_root_path,
            manipulations=["Celeb-real", "YouTube-real", "Celeb-synthesis", "celebdf_real", "celebdf_synthesis"],
            is_train=False,
            target_size=224,
        )
        if len(full_celeb_ds.samples) > 0:
            filtered_samples = [
                s for s in full_celeb_ds.samples
                if not test_vid_ids or str(s.get("video_id", "")) in test_vid_ids
            ]
            if filtered_samples:
                full_celeb_ds.samples = filtered_samples
            celeb_ds = full_celeb_ds
        else:
            celeb_ds = DeepfakeFaceDataset(
                samples=test_entries,
                data_root=args.data_root,
                is_train=False,
                target_size=224,
            )

    inf = run_dataset_inference(
        model=model,
        dataset=celeb_ds,
        batch_size=args.batch_size,
        num_workers=0 if args.smoke_test else args.num_workers,
        device=device,
        is_phdnet=is_phdnet,
        collect_masks=False,
        prefetch_factor=getattr(args, "prefetch_factor", 2),
    )

    frame_m = compute_calibrated_classification_metrics(inf["labels"], inf["probs"], val_threshold=f_thresh)
    video_m = aggregate_calibrated_video_metrics(inf["video_ids"], inf["labels"], inf["probs"], val_threshold=v_thresh)
    video_roc = compute_video_roc(inf["video_ids"], inf["labels"], inf["probs"])

    return {
        "videos_in_test_list": sample_count,
        "samples_evaluated": len(inf["labels"]),
        "official_518_test_list": bool(celeb_status["official_518_test_list"]),
        "protocol_status": str(celeb_status["protocol_status"]),
        "frame_metrics": frame_m,
        "video_metrics": video_m,
    }, video_roc


# ==============================================================================
# Ana Değerlendirme Fonksiyonu
# ==============================================================================

def run_full_evaluation(args: argparse.Namespace) -> Dict[str, Any]:
    """Tüm değerlendirme protokollerini koşturur ve JSON raporunu kaydeder."""
    # 1. Cihaz
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if args.batch_size > 64:
            logger.warning("CUDA değerlendirmesinde batch_size=%d, güvenli GPU VRAM kullanımı için 64 ile sınırlandırıldı.", args.batch_size)
            args.batch_size = 64

    # 1b. Varsayılan FF++ manifestini belirle
    if args.manifest_path is None and not args.smoke_test:
        default_manifest = PROJECT_ROOT / "data" / "processed_faces" / "manifest_ffpp.json"
        if default_manifest.is_file():
            args.manifest_path = str(default_manifest)
            logger.info("Varsayılan FF++ manifesti belirlendi: %s", args.manifest_path)

    # 2. Model ve Kontrol Noktası Yükleme
    model_name = args.model
    ablation_mode = args.ablation

    checkpoint_info: Dict[str, Any] = {}
    if args.checkpoint and Path(args.checkpoint).is_file():
        logger.info("Kontrol noktası yükleniyor: %s", args.checkpoint)
        ckpt_data = torch.load(args.checkpoint, map_location=device)
        ckpt_args: Dict[str, Any] = {}
        if isinstance(ckpt_data, dict):
            model_name = ckpt_data.get("model_name", model_name)
            ablation_mode = ckpt_data.get("ablation_mode", ablation_mode)
            raw_args = ckpt_data.get("args", {})
            if isinstance(raw_args, dict):
                ckpt_args = raw_args
            state_dict = ckpt_data.get("model_state_dict", ckpt_data)
            checkpoint_info = {
                "checkpoint_path": str(args.checkpoint),
                "trained_epoch": ckpt_data.get("epoch"),
                "best_val_video_auc": ckpt_data.get("best_video_auc"),
            }
        else:
            state_dict = ckpt_data

        model_kwargs: Dict[str, Any] = {
            "model_name": model_name,
            "ablation_mode": ablation_mode,
            "device": device,
        }
        sig_params = inspect.signature(create_model_and_loss).parameters
        for param_name in ("drop_path_rate", "dropout"):
            if param_name in ckpt_args and param_name in sig_params:
                model_kwargs[param_name] = ckpt_args[param_name]

        model, _ = create_model_and_loss(**model_kwargs)
        incompatible = model.load_state_dict(state_dict, strict=False)
        unexpected = list(incompatible.unexpected_keys)
        missing = list(incompatible.missing_keys)
        legacy_stages3 = [k for k in unexpected if k.startswith("spatial_backbone.stages_3.")]
        other_unexpected = [k for k in unexpected if not k.startswith("spatial_backbone.stages_3.")]
        if legacy_stages3:
            logger.info(
                "Eski checkpoint'teki kullanılmayan %d adet spatial_backbone.stages_3.* anahtarı yoksayıldı.",
                len(legacy_stages3),
            )
        if missing or other_unexpected:
            logger.warning(
                "Checkpoint yüklenirken anahtar uyumsuzluğu — missing_keys=%s, unexpected_keys=%s",
                missing,
                other_unexpected,
            )
    else:
        logger.info("Kontrol noktası verilmedi veya bulunamadı, model rastgele ağırlıklarla başlatılıyor (smoke_test=%s)", args.smoke_test)
        model, _ = create_model_and_loss(model_name=model_name, ablation_mode=ablation_mode, device=device)

    is_phdnet = (model_name.lower() == "phdnet")
    model.eval()

    # 2b. Doğrulama Spliti Üzerinden Eşik Kalibrasyonu (Test sızıntısız)
    val_thresholds = calibrate_val_thresholds(model, args, device, is_phdnet)

    # 3. Protokol 1: Within-Dataset (FF++)
    proto1, proto1_roc = evaluate_protocol1_ffpp(model, args, device, is_phdnet, val_thresholds)

    # 4. Protokol 2: Cross-Manipulation
    proto2, proto2_roc = evaluate_protocol2_cross_manipulation(model, args, device, is_phdnet, val_thresholds)

    # 5. Protokol 3: Cross-Dataset (Celeb-DF v2)
    proto3, proto3_roc = evaluate_protocol3_celebdf(model, args, device, is_phdnet, val_thresholds)

    # 6. Çıkarım Gecikmesi ve Hız Analizi
    logger.info(">>> Çıkarım Gecikmesi ve Hız Benchmark'ı Yapılıyor...")
    speed_rep = benchmark_inference_latency(model, is_phdnet=is_phdnet, device=device)

    # 7. Tam Raporun Derlenmesi
    full_report: Dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": model_name,
        "ablation": ablation_mode,
        "smoke_test": args.smoke_test,
        "device": str(device),
        "checkpoint_info": checkpoint_info,
        "val_thresholds": val_thresholds,
        "protocol_1_within_dataset_ffpp": proto1,
        "protocol_2_cross_manipulation": proto2,
        "protocol_3_cross_dataset_celebdf": proto3,
        "inference_speed_benchmark": speed_rep,
    }

    # 8. Raporu Diske Kaydet
    rep_path = Path(args.output_report)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    # 8b. Ampirik Video-Level ROC Eğrilerini .npz Olarak Kaydet
    roc_out_path = Path(args.output_roc) if getattr(args, "output_roc", None) else (
        PROJECT_ROOT / "outputs" / "logs" / f"roc_data_{model_name}_{ablation_mode}.npz"
    )
    roc_out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        roc_out_path,
        # Protocol 1
        p1_comb_fpr=proto1_roc["combined"]["fpr"],
        p1_comb_tpr=proto1_roc["combined"]["tpr"],
        p1_comb_thresholds=proto1_roc["combined"]["thresholds"],
        p1_comb_auc=proto1_roc["combined"]["auc"],
        p1_comb_eer=proto1_roc["combined"]["eer"],
        p1_combined_fpr=proto1_roc["combined"]["fpr"],
        p1_combined_tpr=proto1_roc["combined"]["tpr"],
        p1_combined_auc=proto1_roc["combined"]["auc"],
        p1_combined_eer=proto1_roc["combined"]["eer"],

        p1_c23_fpr=proto1_roc["c23"]["fpr"],
        p1_c23_tpr=proto1_roc["c23"]["tpr"],
        p1_c23_thresholds=proto1_roc["c23"]["thresholds"],
        p1_c23_auc=proto1_roc["c23"]["auc"],
        p1_c23_eer=proto1_roc["c23"]["eer"],

        p1_c40_fpr=proto1_roc["c40"]["fpr"],
        p1_c40_tpr=proto1_roc["c40"]["tpr"],
        p1_c40_thresholds=proto1_roc["c40"]["thresholds"],
        p1_c40_auc=proto1_roc["c40"]["auc"],
        p1_c40_eer=proto1_roc["c40"]["eer"],

        # Protocol 2
        p2_faceshifter_fpr=proto2_roc["FaceShifter"]["fpr"],
        p2_faceshifter_tpr=proto2_roc["FaceShifter"]["tpr"],
        p2_faceshifter_thresholds=proto2_roc["FaceShifter"]["thresholds"],
        p2_faceshifter_auc=proto2_roc["FaceShifter"]["auc"],
        p2_faceshifter_eer=proto2_roc["FaceShifter"]["eer"],
        p2_fs_fpr=proto2_roc["FaceShifter"]["fpr"],
        p2_fs_tpr=proto2_roc["FaceShifter"]["tpr"],
        p2_fs_auc=proto2_roc["FaceShifter"]["auc"],
        p2_fs_eer=proto2_roc["FaceShifter"]["eer"],

        p2_dfd_fpr=proto2_roc["DeepFakeDetection"]["fpr"],
        p2_dfd_tpr=proto2_roc["DeepFakeDetection"]["tpr"],
        p2_dfd_thresholds=proto2_roc["DeepFakeDetection"]["thresholds"],
        p2_dfd_auc=proto2_roc["DeepFakeDetection"]["auc"],
        p2_dfd_eer=proto2_roc["DeepFakeDetection"]["eer"],
        p2_deepfakedetection_fpr=proto2_roc["DeepFakeDetection"]["fpr"],
        p2_deepfakedetection_tpr=proto2_roc["DeepFakeDetection"]["tpr"],
        p2_deepfakedetection_auc=proto2_roc["DeepFakeDetection"]["auc"],
        p2_deepfakedetection_eer=proto2_roc["DeepFakeDetection"]["eer"],

        # Protocol 3
        p3_celebdf_fpr=proto3_roc["fpr"],
        p3_celebdf_tpr=proto3_roc["tpr"],
        p3_celebdf_thresholds=proto3_roc["thresholds"],
        p3_celebdf_auc=proto3_roc["auc"],
        p3_celebdf_eer=proto3_roc["eer"],
        p3_celeb_fpr=proto3_roc["fpr"],
        p3_celeb_tpr=proto3_roc["tpr"],
        p3_celeb_auc=proto3_roc["auc"],
        p3_celeb_eer=proto3_roc["eer"],
    )
    if not getattr(args, "output_roc", None) and roc_out_path.name != "roc_data.npz":
        default_roc = PROJECT_ROOT / "outputs" / "logs" / "roc_data.npz"
        try:
            import shutil
            shutil.copyfile(roc_out_path, default_roc)
        except Exception:
            pass

    logger.info("Değerlendirme tamamlandı! Tam rapor kaydedildi: %s", rep_path)
    logger.info("Ampirik Video ROC verisi kaydedildi: %s", roc_out_path)

    # 9. Konsol Özet Tablosu
    print("\n" + "=" * 80)
    print(f"  PHD-Net DEĞERLENDİRME RAPORU — Model: {model_name.upper()} (Ablasyon: {ablation_mode})")
    print(f"  Val Kalibreli Eşikler: frame_τ={val_thresholds['val_frame_thresh']:.4f} | video_τ={val_thresholds['val_video_thresh']:.4f}")
    print("=" * 80)
    p1_comb = proto1["combined_c23_c40"]["video_metrics"]
    p1_c23 = proto1["compression_c23"]["video_metrics"]
    p1_c40 = proto1["compression_c40"]["video_metrics"]
    p1_pix = proto1["combined_c23_c40"]["pixel_localization"]

    print("\n--- PROTOKOL 1: FF++ Within-Dataset (Video-Level Metrikler) ---")
    print(f"  Birleşik (c23 + c40) : Video-AUC: {p1_comb['auc']:.4f} | EER: {p1_comb['eer']:.4f} | AP: {p1_comb['ap']:.4f}")
    print(f"                         Sabit (0.50)  : F1={p1_comb['f1_at_0.50']:.4f} | Acc={p1_comb['acc_at_0.50']:.4f}")
    print(f"                         Val (τ={p1_comb['val_calibrated_threshold']:.2f}): F1={p1_comb['f1_at_val_thresh']:.4f} | Acc={p1_comb['acc_at_val_thresh']:.4f}")
    print(f"  c23 (Yüksek Kalite)  : Video-AUC: {p1_c23['auc']:.4f} | EER: {p1_c23['eer']:.4f} | F1@0.50: {p1_c23['f1_at_0.50']:.4f} | F1@Val: {p1_c23['f1_at_val_thresh']:.4f}")
    print(f"  c40 (Ağır Sıkıştırma): Video-AUC: {p1_c40['auc']:.4f} | EER: {p1_c40['eer']:.4f} | F1@0.50: {p1_c40['f1_at_0.50']:.4f} | F1@Val: {p1_c40['f1_at_val_thresh']:.4f}")
    if p1_pix.get("dice") is not None:
        print(
            f"  Piksel Yerelleştirme : Dice={p1_pix['dice']:.4f} | IoU={p1_pix['iou']:.4f} | "
            f"RealMaskMean={p1_pix.get('real_mask_mean_prob')} | RealMaskFP={p1_pix.get('real_mask_fp_pixel_rate')}"
        )

    print("\n--- PROTOKOL 2: Cross-Manipulation (Sıfır-Atış Video-Level) ---")
    for k, v in proto2.items():
        vm = v["video_metrics"]
        cb = v["class_balance"]
        print(
            f"  {k:<18} : Video-AUC: {vm['auc']:.4f} | EER: {vm['eer']:.4f} | "
            f"F1@0.50: {vm['f1_at_0.50']:.4f} | F1@Val(τ={vm['val_calibrated_threshold']:.2f}): {vm['f1_at_val_thresh']:.4f} "
            f"(real_ratio={cb['real_frame_ratio']:.2f})"
        )
        c23_vm = v.get("compression_c23", {}).get("video_metrics")
        c40_vm = v.get("compression_c40", {}).get("video_metrics")
        if c23_vm is not None and c40_vm is not None:
            print(f"    ├─ c23 / c40     : c23 Video-AUC={c23_vm['auc']:.4f} (EER={c23_vm['eer']:.4f}) | c40 Video-AUC={c40_vm['auc']:.4f} (EER={c40_vm['eer']:.4f})")
        pix_loc = v.get("pixel_localization")
        if isinstance(pix_loc, dict) and pix_loc.get("dice") is not None:
            print(
                f"    └─ Piksel Lok.   : Dice={pix_loc['dice']:.4f} | IoU={pix_loc['iou']:.4f} | "
                f"RealMaskMean={pix_loc.get('real_mask_mean_prob')}"
            )

    print("\n--- PROTOKOL 3: Celeb-DF v2 Cross-Dataset (Sıfır-Atış) ---")
    p3_vid = proto3["video_metrics"]
    p3_frame = proto3["frame_metrics"]
    print(f"  Protokol Durumu      : official_518_test_list={proto3['official_518_test_list']} ({proto3['protocol_status']})")
    print(f"  Celeb-DF Video-Level : Video-AUC: {p3_vid['auc']:.4f} | EER: {p3_vid['eer']:.4f} | F1@0.50: {p3_vid['f1_at_0.50']:.4f} | F1@Val(τ={p3_vid['val_calibrated_threshold']:.2f}): {p3_vid['f1_at_val_thresh']:.4f}")
    print(f"  Celeb-DF Frame-Level : Kare-AUC : {p3_frame['auc']:.4f} | EER: {p3_frame['eer']:.4f} | F1@0.50: {p3_frame['f1_at_0.50']:.4f} | F1@Val: {p3_frame['f1_at_val_thresh']:.4f}")

    print("\n--- ÇIKARIM HIZI VE GECİKME ---")
    for mode_name, m_res in speed_rep.items():
        print(f"  {mode_name:<30}: Medyan={m_res['median_ms']} ms | p95={m_res['p95_ms']} ms | {m_res['fps']} FPS")
    print("=" * 80 + "\n")

    return full_report


# ==============================================================================
# CLI ve Giriş Noktası
# ==============================================================================

def parse_args(raw_args: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PHD-Net / Meso-4 Çoklu-Protokol Değerlendirme Betiği")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Değerlendirilecek model kontrol noktası (.pt dosyası)")
    parser.add_argument("--model", type=str, default="phdnet", choices=["phdnet", "meso4"],
                        help="Model mimarisi")
    parser.add_argument("--ablation", type=str, default="full",
                        choices=["full", "no_qpc", "no_lfg", "no_dfsc", "no_ccm", "classical_freq"],
                        help="Ablasyon varyantı")
    parser.add_argument("--smoke_test", action="store_true",
                        help="Sentetik duman testi ile tüm değerlendirme hatlarını koştur")
    parser.add_argument("--data_root", type=str, default=None,
                        help="Kırpılmış yüzler veri kök dizini")
    parser.add_argument("--manifest_path", type=str, default=None,
                        help="Önceden üretilmiş manifest.json yolu")
    parser.add_argument("--ffpp_root", type=str, default=None,
                        help="FF++ veri seti kök dizini")
    parser.add_argument("--celebdf_root", type=str, default=None,
                        help="Celeb-DF v2 veri seti kök dizini")
    parser.add_argument("--celebdf_test_list", type=str, default=None,
                        help="Celeb-DF resmi test listesi dosyası (List_of_testing_videos.txt)")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Değerlendirme batch boyutu")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="DataLoader iş parçacığı sayısı")
    parser.add_argument("--prefetch_factor", type=int, default=2,
                        help="DataLoader prefetch katsayısı")
    parser.add_argument("--device", type=str, default=None,
                        help="Değerlendirme cihazı (cuda, cpu vb.)")
    parser.add_argument("--output_report", type=str,
                        default=str(PROJECT_ROOT / "outputs" / "logs" / "evaluation_report.json"),
                        help="Çıktı JSON raporunun kaydedileceği dosya yolu")
    parser.add_argument("--output_roc", type=str, default=None,
                        help="Video ROC eğrisi verisinin (.npz) kaydedileceği dosya yolu")
    parser.add_argument("--seed", type=int, default=42,
                        help="Rastgelelik tohumu")

    return parser.parse_args(raw_args)


if __name__ == "__main__":
    cli_args = parse_args()
    run_full_evaluation(cli_args)
