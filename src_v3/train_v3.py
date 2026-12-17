import argparse
import contextlib
import csv
import hashlib
import inspect
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]

for _entry in (str(PROJECT_ROOT), str(PROJECT_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

try:
    from src.phasefreq_net import PHDNet, PHDNetMultiTaskLoss
    from src.mesonet import Meso4
except ImportError:
    from phasefreq_net import PHDNet, PHDNetMultiTaskLoss
    from mesonet import Meso4

try:
    from src_v3.config_v3 import FFPP_MANIPULATIONS, PROJECT_ROOT as CONFIG_PROJECT_ROOT, get_outputs_v3_root, get_processed_v3_root, load_official_ffpp_splits
    from src_v3.dataset_v3 import BalancedBatchSamplerV3, SyntheticSmokeDatasetV3, UnifiedForensicsDatasetV3, load_ffpp_v3_items
    from src_v3.metrics_v3 import compute_binary_metrics, compute_cohens_d, compute_pixel_localization_metrics, compute_video_metrics, find_val_thresholds, fit_temperature_scaling
except ImportError:
    from config_v3 import FFPP_MANIPULATIONS, PROJECT_ROOT as CONFIG_PROJECT_ROOT, get_outputs_v3_root, get_processed_v3_root, load_official_ffpp_splits
    from dataset_v3 import BalancedBatchSamplerV3, SyntheticSmokeDatasetV3, UnifiedForensicsDatasetV3, load_ffpp_v3_items
    from metrics_v3 import compute_binary_metrics, compute_cohens_d, compute_pixel_localization_metrics, compute_video_metrics, find_val_thresholds, fit_temperature_scaling


def _all_manipulations() -> List[str]:
    try:
        raw = list(FFPP_MANIPULATIONS)
    except TypeError:
        raw = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
    out = [str(item).strip() for item in raw if isinstance(item, str) and item.strip()]
    if not out:
        out = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
    return out


_ALL_MANIPS = _all_manipulations()
_PIXEL_STORE_CAP = 8000
_CLS_DRIFT_TOL = 0.01
_GRAD_CLIP_NORM = 2.0
_ETA_MIN = 1e-6
_ECE_BINS = 15
_AMP_BF16 = False

_IMAGE_KEYS = ("rgb", "image", "images", "frame", "frames", "img", "input", "x", "pixel_values", "sample", "samples")
_LABEL_KEYS = ("label", "labels", "y", "target", "targets", "cls_label", "class_label", "is_fake", "fake", "cls")
_MASK_KEYS = ("mask", "masks", "gt_mask", "gt_masks", "seg_mask", "segmentation", "manipulation_mask", "localization_mask", "pixel_label")
_HAS_MASK_KEYS = ("has_mask", "has_gt_mask", "mask_valid", "with_mask", "masked")
_IS_SBI_KEYS = ("is_sbi", "sbi", "synthetic", "is_synthetic")
_META_KEYS = ("meta", "metadata", "info", "extra", "sample_info", "sample_meta", "aux")
_VIDEO_META_KEYS = ("video", "video_id", "vid", "video_name", "clip", "clip_id", "clip_name", "name", "file", "filename", "file_name", "path", "file_path", "image_path", "frame_path", "img_path", "image_name", "id", "key", "sample_id", "uid")
_MANIP_META_KEYS = ("manipulation", "manipulation_type", "manip", "manip_type", "kind", "category", "attack", "attack_type", "label_name", "class_name", "type")
_HAS_MASK_META_KEYS = ("has_mask", "has_gt_mask", "mask_valid", "with_mask", "masked", "mask_path", "gt_mask_path", "mask_file")
_IS_SBI_META_KEYS = ("is_sbi", "sbi", "synthetic", "is_synthetic", "sbi_mask")
_LABEL_META_KEYS = ("label", "labels", "y", "target", "is_fake", "fake", "class_id", "cls")


def _norm_key(key: Any) -> str:
    text = str(key).strip().lower()
    parts = []
    for char in text:
        if char.isalnum():
            parts.append(char)
        else:
            parts.append("_")
    joined = "".join(parts)
    while "__" in joined:
        joined = joined.replace("__", "_")
    return joined.strip("_")


_BINARY_ALIASES: Dict[str, str] = {}
_PIXEL_ALIASES: Dict[str, str] = {}
_THRESHOLD_ALIASES: Dict[str, str] = {}


def _register_aliases(table: Dict[str, str], canon: str, variants: List[str]) -> None:
    table[_norm_key(canon)] = canon
    for variant in variants:
        table[_norm_key(variant)] = canon


_register_aliases(_BINARY_ALIASES, "auc", ["auroc", "roc_auc", "roc_auc_score", "auc_score", "area_under_curve"])
_register_aliases(_BINARY_ALIASES, "eer", ["equal_error_rate", "eer_percent", "eer_rate"])
_register_aliases(_BINARY_ALIASES, "ap", ["average_precision", "average_precision_score", "ap_score", "avg_precision"])
_register_aliases(_BINARY_ALIASES, "tpr_at_fpr_1e-2", ["tpr_at_fpr_1e_2", "tpr_at_fpr_0_01", "tpr_at_fpr_001", "tpr_at_fpr_1", "tpr_fpr_0_01", "tpr_at_fpr_1_percent", "tpr_at_fpr1e_2", "tpr_at_low_fpr", "tpr_at_fpr_01"])
_register_aliases(_BINARY_ALIASES, "log_loss", ["logloss", "log_loss_value", "cross_entropy", "nll", "nll_loss", "ce", "binary_cross_entropy"])
_register_aliases(_BINARY_ALIASES, "ece", ["expected_calibration_error", "calibration_error"])
_register_aliases(_BINARY_ALIASES, "brier_score", ["brier", "brier_loss", "brier_score_loss"])
_register_aliases(_BINARY_ALIASES, "f1_at_0.50", ["f1_at_0_5", "f1", "f1_score", "f1_0_5", "f1_0_50", "f1_at_half", "f1_at_threshold_0_5"])
_register_aliases(_BINARY_ALIASES, "acc_at_0.50", ["acc", "accuracy", "acc_0_5", "acc_0_50", "accuracy_at_0_5", "acc_at_0_5", "accuracy_at_threshold_0_5"])
_register_aliases(_BINARY_ALIASES, "balanced_acc_at_0.50", ["balanced_acc", "balanced_accuracy", "bal_acc", "balanced_accuracy_score", "balanced_acc_at_0_5"])
_register_aliases(_PIXEL_ALIASES, "dice_at_0.50", ["dice", "dice_0_5", "dice_0_50", "dice_at_0_5", "dice_at_half", "dice_score", "mean_dice", "dice_at_threshold_0_5"])
_register_aliases(_PIXEL_ALIASES, "iou_at_0.50", ["iou", "iou_0_5", "iou_0_50", "iou_at_0_5", "jaccard", "jaccard_0_5", "jaccard_index", "iou_at_half"])
_register_aliases(_PIXEL_ALIASES, "pbca", ["p_b_c_a", "pixel_binary_classification_accuracy", "pixel_accuracy", "pixel_acc", "p_bca", "pixel_balanced_accuracy"])
_register_aliases(_PIXEL_ALIASES, "best_f1", ["bestf1", "best_f1_score", "f1_best", "optimal_f1", "best_f1_pixel", "bestf1_score"])
_register_aliases(_THRESHOLD_ALIASES, "youden_thresh", ["youden", "youden_threshold", "youden_j_threshold", "best_youden_threshold", "youden_best", "optimal_threshold", "best_threshold"])
_register_aliases(_THRESHOLD_ALIASES, "eer_thresh", ["eer_threshold", "threshold_at_eer", "eer_threshold_value", "eer_cutoff"])


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        if torch.is_tensor(value):
            if value.numel() == 0:
                return None
            if value.numel() == 1:
                value = value.reshape(-1)[0].item()
            else:
                value = value.float().mean().item()
        out = float(value)
        if math.isfinite(out):
            return out
        return None
    except (TypeError, ValueError, RuntimeError, AttributeError):
        return None


def _first_float(*values: Any) -> Optional[float]:
    for value in values:
        fv = _safe_float(value)
        if fv is not None:
            return fv
    return None


def _finite_or_neg_inf(value: Any) -> float:
    fv = _safe_float(value)
    if fv is not None:
        return fv
    return -math.inf


def _fmt(value: Any, spec: str = ".4f") -> str:
    fv = _safe_float(value)
    if fv is None:
        return "n/a"
    try:
        return format(fv, spec)
    except (TypeError, ValueError):
        return "n/a"


def _truthy(value: Any) -> Optional[bool]:
    try:
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return None
            return bool(float(value.reshape(-1)[0].item()) > 0.5)
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, float, np.integer, np.floating)):
            return bool(float(value) > 0.5)
        if isinstance(value, str):
            return value.strip().lower() not in ("", "none", "null", "false", "0", "nan")
        return bool(value)
    except Exception:
        return None


def _label_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return float(value.reshape(-1)[0].item())
        return None
    if isinstance(value, (bool, np.bool_)):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("real", "pristine", "original", "0", "genuine", "authentic"):
            return 0.0
        if low in ("fake", "forged", "manipulated", "1", "deepfake"):
            return 1.0
    return None


def _manip_name(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return _manip_name(value.reshape(-1)[0].item())
        return None
    if isinstance(value, (bool, np.bool_)):
        return "real" if not value else "unknown"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return "real" if float(value) <= 0.5 else "unknown"
    text = str(value).strip()
    low = text.lower()
    if low in ("", "none", "null", "nan"):
        return None
    if low in ("real", "pristine", "original", "genuine", "real_face", "authentic"):
        return "real"
    if low in ("sbi", "self_blended", "self-blended", "selfblended"):
        return "sbi"
    return low


def _same_manip(x: Any, m: Any) -> bool:
    if x is None or m is None:
        return False
    xm = str(x).strip().lower()
    ml = str(m).strip().lower()
    if xm == ml:
        return True
    return xm.startswith(ml)


def _excluded_list(args: Any) -> List[str]:
    raw = str(getattr(args, "exclude_manipulations", "") or "")
    return [part.strip() for part in raw.split(",") if part.strip()]


def _signature(fn: Any) -> Optional[inspect.Signature]:
    try:
        return inspect.signature(fn)
    except (TypeError, ValueError):
        return None


def _adaptive_call(fn: Any, args: tuple = (), pool: Optional[Dict[str, Any]] = None, required_fill: Optional[Dict[str, Any]] = None, ladders: Optional[List[tuple]] = None, owner: str = "callable") -> Any:
    pool = dict(pool or {})
    required_fill = dict(required_fill or {})
    sig = _signature(fn)
    attempts: List[Any] = []
    if sig is not None:
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        has_var_pos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values())
        positional_names = [name for name, p in params.items() if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) and name not in ("self", "cls")]
        provided = set(positional_names[: len(args)])
        kw = {name: value for name, value in pool.items() if (name in params or has_var_kw) and name not in provided}
        missing = [name for name, p in params.items() if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) and p.default is inspect.Parameter.empty and name not in kw and name not in provided and name not in ("self", "cls")]
        for name in list(missing):
            if name in required_fill:
                kw[name] = required_fill[name]
                missing.remove(name)
        if not missing or has_var_kw or has_var_pos:
            attempts.append(lambda: fn(*args, **kw))
    if ladders:
        for candidate in ladders:
            attempts.append((lambda c: (lambda: fn(*c)))(candidate))
    if not attempts:
        attempts.append(lambda: fn(*args))
    last_error: Optional[BaseException] = None
    for attempt in attempts:
        try:
            return attempt()
        except TypeError as error:
            last_error = error
    raise RuntimeError(f"unable to invoke {owner}: {last_error}")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("PYTHONHASHSEED", str(seed))


class ModelEMAV3:
    def __init__(self, model: Any, decay: float = 0.999, only_trainable: bool = False) -> None:
        self.model = model
        self.decay = float(decay)
        self.only_trainable = bool(only_trainable)
        self.shadow: Dict[str, torch.Tensor] = {}
        self.backup: Dict[str, torch.Tensor] = {}
        self._register()

    def _register(self) -> None:
        self.shadow = {}
        for name, param in self.model.named_parameters():
            if self.only_trainable and not param.requires_grad:
                continue
            self.shadow[name] = param.detach().clone()

    def update(self) -> None:
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if self.only_trainable and not param.requires_grad:
                    continue
                shadow = self.shadow.get(name)
                if shadow is None:
                    continue
                shadow.mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    def apply_shadow(self) -> None:
        self.backup = {}
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                shadow = self.shadow.get(name)
                if shadow is None:
                    continue
                if self.only_trainable and not param.requires_grad:
                    continue
                self.backup[name] = param.detach().clone()
                param.copy_(shadow)

    def restore(self) -> None:
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                backup = self.backup.get(name)
                if backup is None:
                    continue
                param.copy_(backup)
        self.backup = {}

    def state_dict(self) -> Dict[str, Any]:
        return {"decay": self.decay, "only_trainable": self.only_trainable, "shadow": dict(self.shadow)}

    def load_state_dict(self, state: Any) -> None:
        if not isinstance(state, dict):
            return
        incoming = state.get("shadow", state)
        if not isinstance(incoming, dict):
            return
        for name, tensor in incoming.items():
            target = self.shadow.get(name)
            if target is None or not torch.is_tensor(tensor):
                continue
            self.shadow[name] = tensor.detach().to(device=target.device, dtype=target.dtype).clone()


def _grid_3x3(values: List[float]) -> List[List[float]]:
    vals = [float(v) for v in values]
    if not vals:
        return [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    if len(vals) > 9:
        vals = vals[:9]
    while len(vals) < 9:
        vals.append(1.0)
    return [vals[0:3], vals[3:6], vals[6:9]]


def extract_intrinsic_telemetry(model: Any) -> Dict[str, Any]:
    telemetry: Dict[str, Any] = {
        "phase_gate_alpha": None,
        "dfsc_28_gamma_s_abs_mean": None,
        "dfsc_28_gamma_f_abs_mean": None,
        "dfsc_14_gamma_s_abs_mean": None,
        "dfsc_14_gamma_f_abs_mean": None,
        "freq_band_scales": None,
        "freq_gate_mean": None,
        "freq_gate_std": None,
    }
    gate = getattr(model, "phase_gate", None)
    if gate is not None:
        alpha = getattr(gate, "alpha", None)
        if torch.is_tensor(alpha):
            flat = alpha.detach().float().reshape(-1)
            if flat.numel() == 1:
                telemetry["phase_gate_alpha"] = float(flat[0].item())
            else:
                telemetry["phase_gate_alpha"] = float(flat.abs().mean().item())
    for attr in ("dfsc_28", "dfsc_14"):
        module = getattr(model, attr, None)
        if module is None:
            continue
        for suffix in ("s", "f"):
            value = getattr(module, f"gamma_{suffix}", None)
            if torch.is_tensor(value):
                telemetry[f"{attr}_gamma_{suffix}_abs_mean"] = float(value.detach().float().abs().mean().item())
    freq = getattr(model, "freq_branch", None)
    if freq is not None:
        band = getattr(freq, "band_scales", None)
        getter = getattr(freq, "get_band_scales", None)
        if torch.is_tensor(band):
            raw = band.detach().float().reshape(-1).cpu()
            effective_used = False
            if callable(getter):
                try:
                    got = getter()
                    if torch.is_tensor(got):
                        raw = got.detach().float().reshape(-1).cpu()
                        effective_used = True
                    elif isinstance(got, (list, tuple)) and len(got) > 0:
                        raw = torch.as_tensor(np.asarray(got, dtype=np.float32).reshape(-1))
                        effective_used = True
                except Exception:
                    effective_used = False
            if not effective_used:
                raw_values = raw.tolist()
                if any(float(v) < 0.0 for v in raw_values):
                    raw = torch.nn.functional.softplus(raw)
            values = [max(0.0, float(v)) for v in raw.tolist()]
            telemetry["freq_band_scales"] = _grid_3x3(values)
        gate_logits = getattr(freq, "freq_gate_logits", None)
        if torch.is_tensor(gate_logits):
            gate_values = 2.0 * torch.sigmoid(gate_logits.detach().float().cpu())
            telemetry["freq_gate_mean"] = float(gate_values.mean().item())
            if gate_values.numel() > 1:
                telemetry["freq_gate_std"] = float(gate_values.std().item())
            else:
                telemetry["freq_gate_std"] = 0.0
    return telemetry


def _norm_param_ids(model: Any) -> set:
    classes = []
    batchnorm_mod = getattr(torch.nn.modules, "batchnorm", None)
    instancenorm_mod = getattr(torch.nn.modules, "instancenorm", None)
    bn = getattr(batchnorm_mod, "_BatchNorm", None)
    ins = getattr(instancenorm_mod, "_InstanceNorm", None)
    for cls in (bn, getattr(torch.nn, "LayerNorm", None), getattr(torch.nn, "GroupNorm", None), ins, getattr(torch.nn, "RMSNorm", None)):
        if cls is not None:
            classes.append(cls)
    ids = set()
    if classes:
        for module in model.modules():
            if isinstance(module, tuple(classes)):
                for _, param in module.named_parameters(recurse=False):
                    ids.add(id(param))
    return ids


def _is_no_decay(name: str, param: torch.Tensor, norm_ids: set) -> bool:
    low = name.lower()
    if low.endswith("bias"):
        return True
    for token in ("alpha", "gamma", "freq_gate_logits", "band_scales"):
        if token in low:
            return True
    if param.dim() <= 1:
        return True
    if id(param) in norm_ids:
        return True
    return False


def _build_stage1_optimizer(model: Any, args: Any) -> torch.optim.AdamW:
    norm_ids = _norm_param_ids(model)
    backbone = getattr(model, "spatial_backbone", None)
    backbone_ids = set()
    if backbone is not None:
        for _, param in backbone.named_parameters():
            backbone_ids.add(id(param))
    buckets = {"backbone_decay": [], "backbone_no_decay": [], "head_decay": [], "head_no_decay": []}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        no_decay = _is_no_decay(name, param, norm_ids)
        if id(param) in backbone_ids:
            key = "backbone_no_decay" if no_decay else "backbone_decay"
        else:
            key = "head_no_decay" if no_decay else "head_decay"
        buckets[key].append(param)
    backbone_lr = args.lr * args.backbone_lr_mult
    param_groups = []
    if buckets["backbone_decay"]:
        param_groups.append({"params": buckets["backbone_decay"], "lr": backbone_lr, "weight_decay": args.weight_decay, "base_lr": backbone_lr, "name": "backbone_decay"})
    if buckets["backbone_no_decay"]:
        param_groups.append({"params": buckets["backbone_no_decay"], "lr": backbone_lr, "weight_decay": 0.0, "base_lr": backbone_lr, "name": "backbone_no_decay"})
    if buckets["head_decay"]:
        param_groups.append({"params": buckets["head_decay"], "lr": args.lr, "weight_decay": args.weight_decay, "base_lr": args.lr, "name": "head_decay"})
    if buckets["head_no_decay"]:
        param_groups.append({"params": buckets["head_no_decay"], "lr": args.lr, "weight_decay": 0.0, "base_lr": args.lr, "name": "head_no_decay"})
    if not param_groups:
        raise RuntimeError("no trainable parameters found for stage 1 optimizer")
    return torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)


def _build_stage2_optimizer(model: Any, args: Any) -> torch.optim.AdamW:
    head = getattr(model, "localization_head", None)
    if head is None:
        raise RuntimeError("model has no localization_head for stage 2 optimizer")
    norm_ids = _norm_param_ids(model)
    decay = []
    no_decay = []
    for name, param in head.named_parameters():
        if not param.requires_grad:
            continue
        if _is_no_decay(name, param, norm_ids):
            no_decay.append(param)
        else:
            decay.append(param)
    param_groups = []
    if decay:
        param_groups.append({"params": decay, "lr": args.stage2_lr, "weight_decay": args.weight_decay, "base_lr": args.stage2_lr, "name": "loc_decay"})
    if no_decay:
        param_groups.append({"params": no_decay, "lr": args.stage2_lr, "weight_decay": 0.0, "base_lr": args.stage2_lr, "name": "loc_no_decay"})
    if not param_groups:
        raise RuntimeError("no trainable parameters found in localization_head")
    return torch.optim.AdamW(param_groups, lr=args.stage2_lr, weight_decay=args.weight_decay)


def _grad_group_modules(model: Any) -> Dict[str, List[Any]]:
    backbone = getattr(model, "spatial_backbone", None)
    freq = getattr(model, "freq_branch", None)
    d28 = getattr(model, "dfsc_28", None)
    d14 = getattr(model, "dfsc_14", None)
    cls_mods = [m for m in (getattr(model, "classifier", None), getattr(model, "contrastive_head", None)) if m is not None]
    loc_mods = [m for m in (getattr(model, "localization_head", None),) if m is not None]
    if backbone is None:
        backbone_mods = [model]
    else:
        backbone_mods = [backbone]
    return {
        "backbone": backbone_mods,
        "freq": [freq] if freq is not None else [],
        "dfsc": [m for m in (d28, d14) if m is not None],
        "cls": cls_mods,
        "loc": loc_mods,
    }


def _grad_norm(modules: List[Any]) -> Optional[float]:
    sq_norms = []
    for module in modules:
        if module is None:
            continue
        for param in module.parameters():
            grad = param.grad
            if grad is None:
                continue
            sq_norms.append(grad.detach().float().pow(2).sum())
    if not sq_norms:
        return None
    return math.sqrt(float(torch.stack(sq_norms).sum().item()))


def _scheduled_lr(base_lr: float, step: int, warmup_steps: int, total_steps: int, eta_min: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    span = max(1, total_steps - warmup_steps)
    progress = min(max(float(step - warmup_steps) / float(span), 0.0), 1.0)
    return eta_min + 0.5 * (base_lr - eta_min) * (1.0 + math.cos(math.pi * progress))


def _apply_lr(optimizer: Any, step: int, warmup_steps: int, total_steps: int, eta_min: float) -> None:
    for group in optimizer.param_groups:
        base = group.get("base_lr", group.get("lr", eta_min))
        group["lr"] = _scheduled_lr(float(base), step, warmup_steps, total_steps, eta_min)


def _pick(source: Dict[str, Any], keys: tuple) -> Any:
    lowered = {str(k).lower(): k for k in source.keys()}
    for key in keys:
        if key in source:
            value = source[key]
            if value is not None:
                return value
        low = key.lower()
        if low in lowered:
            value = source[lowered[low]]
            if value is not None:
                return value
    return None


def _meta_rows(metas: Any) -> Optional[List[dict]]:
    if metas is None:
        return None
    if isinstance(metas, dict):
        lists = {}
        for key, value in metas.items():
            if isinstance(value, (list, tuple)):
                lists[key] = list(value)
        if lists:
            length = max(len(v) for v in lists.values())
            rows = [{key: (v[i] if i < len(v) else None) for key, v in lists.items()} for i in range(length)]
            for key, value in metas.items():
                if key not in lists:
                    for row in rows:
                        row[key] = value
            return rows
        return [dict(metas)]
    if isinstance(metas, (list, tuple)):
        rows = [item for item in metas if isinstance(item, dict)]
        if rows:
            return rows
    return None


def _meta_get(row: dict, keys: tuple) -> Any:
    if not isinstance(row, dict):
        return None
    lowered = {str(k).lower(): k for k in row.keys()}
    for key in keys:
        if key in row:
            value = row[key]
            if value is not None:
                return value
        low = key.lower()
        if low in lowered:
            value = row[lowered[low]]
            if value is not None:
                return value
    return None


def _parse_batch(batch: Any, device: torch.device) -> Dict[str, Any]:
    images = None
    labels = None
    masks = None
    has_mask_raw = None
    is_sbi_raw = None
    metas = None
    video_ids = None
    manips = None
    if isinstance(batch, dict):
        images = _pick(batch, _IMAGE_KEYS)
        labels = _pick(batch, _LABEL_KEYS)
        masks = _pick(batch, _MASK_KEYS)
        has_mask_raw = _pick(batch, _HAS_MASK_KEYS)
        is_sbi_raw = _pick(batch, _IS_SBI_KEYS)
        metas = _pick(batch, _META_KEYS)
        video_direct = _pick(batch, ("video_ids", "vids", "video_id", "clip_ids", "video_names", "ids", "keys", "video"))
        manip_direct = _pick(batch, ("manipulation", "manipulations", "manipulation_types", "manips", "manip_types", "attack_types", "attacks", "types", "kinds"))
        if torch.is_tensor(video_direct):
            video_direct = [str(v) for v in video_direct.detach().cpu().reshape(-1).tolist()]
        if torch.is_tensor(manip_direct):
            manip_direct = [str(v) for v in manip_direct.detach().cpu().reshape(-1).tolist()]
        if isinstance(video_direct, (list, tuple)):
            video_ids = [str(v) for v in video_direct]
        if isinstance(manip_direct, (list, tuple)):
            manips = [str(v) for v in manip_direct]
    elif isinstance(batch, (list, tuple)):
        four_d = [item for item in batch if torch.is_tensor(item) and item.dim() == 4]
        if four_d:
            rgb = [item for item in four_d if item.size(1) == 3]
            images = rgb[0] if rgb else four_d[0]
            others = [item for item in four_d if item is not images]
            masks = others[0] if others else None
        if images is not None:
            three_d = [item for item in batch if torch.is_tensor(item) and item.dim() == 3 and item.size(0) == images.size(0)]
            if masks is None and three_d:
                masks = three_d[0]
            one_d = [item for item in batch if torch.is_tensor(item) and item.dim() == 1 and item.numel() == images.size(0)]
            if one_d:
                labels = one_d[0]
                flags = [item for item in one_d[1:] if item.dtype == torch.bool]
                if len(flags) >= 1 and has_mask_raw is None:
                    has_mask_raw = flags[0]
                if len(flags) >= 2 and is_sbi_raw is None:
                    is_sbi_raw = flags[1]
        for item in batch:
            if isinstance(item, (list, tuple)) and item and isinstance(item[0], dict):
                if metas is None:
                    metas = list(item)
            elif isinstance(item, (list, tuple)) and item and isinstance(item[0], str):
                strs = [str(s) for s in item]
                known = {m.lower() for m in _ALL_MANIPS} | {"real", "sbi"}
                if any(s.strip().lower() in known for s in strs) and manips is None:
                    manips = strs
                elif video_ids is None:
                    video_ids = strs
    if isinstance(masks, (list, tuple)) and masks and any(torch.is_tensor(m) for m in masks):
        try:
            ref = next(m for m in masks if torch.is_tensor(m))
            masks = torch.stack([m if torch.is_tensor(m) else torch.zeros_like(ref) for m in masks], dim=0)
        except Exception:
            masks = None
    if labels is not None and not torch.is_tensor(labels):
        try:
            labels = torch.as_tensor(labels, dtype=torch.float32)
        except Exception:
            labels = None
    if masks is not None and not torch.is_tensor(masks) and not isinstance(masks, (list, tuple)):
        try:
            masks = torch.as_tensor(np.asarray(masks))
        except Exception:
            masks = None
    if images is not None and not torch.is_tensor(images):
        try:
            images = torch.as_tensor(np.asarray(images))
        except Exception:
            images = None
    rows = _meta_rows(metas)
    if rows:
        if video_ids is None:
            video_ids = [_meta_get(row, _VIDEO_META_KEYS) for row in rows]
        if manips is None:
            manips = [_meta_get(row, _MANIP_META_KEYS) for row in rows]
        if labels is None:
            values = [_label_float(_meta_get(row, _LABEL_META_KEYS)) for row in rows]
            if all(v is not None for v in values) and values:
                labels = torch.tensor(values, dtype=torch.float32)
        if has_mask_raw is None:
            flags = [_truthy(_meta_get(row, _HAS_MASK_META_KEYS)) for row in rows]
            if any(v is not None for v in flags):
                has_mask_raw = [bool(v) if v is not None else False for v in flags]
        if is_sbi_raw is None:
            flags = [_truthy(_meta_get(row, _IS_SBI_META_KEYS)) for row in rows]
            if any(v is not None for v in flags):
                is_sbi_raw = [bool(v) if v is not None else False for v in flags]
    if labels is None and manips is not None and len(manips) > 0:
        values = []
        for m in manips:
            nm = _manip_name(m)
            if nm in ("real", "sbi"):
                values.append(0.0)
            elif nm is None:
                values.append(None)
            else:
                values.append(1.0)
        if all(v is not None for v in values) and values:
            labels = torch.tensor(values, dtype=torch.float32)
    if images is None:
        raise ValueError("unable to parse images from batch")
    if labels is None:
        raise ValueError("unable to parse labels from batch")
    bsz = int(images.size(0))
    labels = labels.detach().reshape(-1).float()
    if labels.numel() != bsz:
        raise ValueError(f"labels size {labels.numel()} does not match batch size {bsz}")
    masks_t = masks if torch.is_tensor(masks) else None
    if masks_t is not None and masks_t.size(0) != bsz:
        masks_t = None
    has_mask_list = None
    if torch.is_tensor(has_mask_raw):
        has_mask_list = [bool(v > 0.5) for v in has_mask_raw.detach().cpu().reshape(-1).float().tolist()]
    elif isinstance(has_mask_raw, (list, tuple)):
        has_mask_list = [bool(_truthy(v)) if _truthy(v) is not None else False for v in has_mask_raw]
    is_sbi_list = None
    if torch.is_tensor(is_sbi_raw):
        is_sbi_list = [bool(v > 0.5) for v in is_sbi_raw.detach().cpu().reshape(-1).float().tolist()]
    elif isinstance(is_sbi_raw, (list, tuple)):
        is_sbi_list = [bool(_truthy(v)) if _truthy(v) is not None else False for v in is_sbi_raw]
    if has_mask_list is not None and len(has_mask_list) != bsz:
        has_mask_list = None
    if is_sbi_list is not None and len(is_sbi_list) != bsz:
        is_sbi_list = None
    manips_list = None
    if manips is not None and len(manips) == bsz:
        manips_list = [_manip_name(m) for m in manips]
    if is_sbi_list is None and manips_list is not None and any(nm == "sbi" for nm in manips_list):
        is_sbi_list = [nm == "sbi" for nm in manips_list]
    if has_mask_list is None and masks_t is not None:
        try:
            flat = masks_t.detach().float().reshape(masks_t.size(0), -1)
            has_mask_list = [bool(v > 0.5) for v in flat.sum(dim=1).detach().cpu().tolist()]
        except Exception:
            has_mask_list = None
    has_mask_t = torch.tensor(has_mask_list, dtype=torch.bool) if has_mask_list is not None else None
    is_sbi_t = torch.tensor(is_sbi_list, dtype=torch.bool) if is_sbi_list is not None else None
    video_list = None
    if video_ids is not None and len(video_ids) == bsz:
        video_list = [str(v) if v is not None else None for v in video_ids]
    return {
        "images": images,
        "labels": labels,
        "masks": masks_t,
        "has_mask": has_mask_t,
        "is_sbi": is_sbi_t,
        "has_mask_list": has_mask_list,
        "is_sbi_list": is_sbi_list,
        "manips": manips_list,
        "video_ids": video_list,
    }


def _prep_images(images: Any, device: torch.device) -> Optional[torch.Tensor]:
    if images is None:
        return None
    images = images.to(device, non_blocking=True)
    if images.dtype == torch.uint8:
        images = images.float().div_(255.0)
    else:
        images = images.float()
        if images.numel() > 0:
            mx = float(images.max().item())
            if mx > 10.0:
                images = images.div_(255.0)
    return images


def _to_bchw3(t: torch.Tensor) -> torch.Tensor:
    if t.dim() == 5:
        t = t.reshape(t.size(0), t.size(1), t.size(2), -1)[..., 0]
    if t.dim() == 4:
        if t.size(1) == 1:
            t = t[:, 0]
        elif t.size(3) == 1:
            t = t[:, :, :, 0]
        else:
            t = t[:, 0]
    if t.dim() == 2:
        t = t.unsqueeze(0)
    return t


def _ensure_dict(outputs: Any) -> Dict[str, Any]:
    if isinstance(outputs, dict):
        return outputs
    if torch.is_tensor(outputs):
        return {"logits": outputs, "embedding": None, "mask_logits": None, "her_global": None, "fused_14": None, "pooled": None}
    if isinstance(outputs, (list, tuple)) and outputs and torch.is_tensor(outputs[0]):
        return {"logits": outputs[0], "embedding": None, "mask_logits": None, "her_global": None, "fused_14": None, "pooled": None}
    raise TypeError("unsupported model output type")


def _forward_model(model: Any, images: torch.Tensor, loc_only: bool = False) -> Dict[str, Any]:
    try:
        outputs = model(images, compute_mask=True, loc_only=loc_only)
    except TypeError:
        outputs = model(images)
    return _ensure_dict(outputs)


def _extract_logits(outputs: Any, model: Any) -> torch.Tensor:
    if isinstance(outputs, dict):
        logits = outputs.get("logits")
        if torch.is_tensor(logits):
            return logits
        pooled = outputs.get("pooled")
        if torch.is_tensor(pooled) and model is not None:
            classify = getattr(model, "classify_from_pooled", None)
            if callable(classify):
                out = classify(pooled)
                if torch.is_tensor(out):
                    return out
        raise RuntimeError("model outputs contain no logits")
    if torch.is_tensor(outputs):
        return outputs
    raise TypeError("unsupported model outputs for logits")


def _unpack_criterion_result(result: Any) -> Tuple[Any, Dict[str, Any]]:
    if isinstance(result, (tuple, list)):
        if len(result) == 2:
            total, info = result
            if isinstance(info, dict):
                return total, info
            return total, {}
        if len(result) == 1:
            return result[0], {}
        total = None
        for item in result:
            if torch.is_tensor(item):
                total = item
                break
        info = {}
        for item in result:
            if isinstance(item, dict):
                info = item
                break
        return total, info
    if torch.is_tensor(result):
        return result, {}
    if isinstance(result, dict):
        info = dict(result)
        total = None
        for key in ("total", "total_loss", "loss", "full_loss", "overall_loss"):
            if key in info and torch.is_tensor(info[key]):
                total = info[key]
                break
        return total, info
    raise TypeError("unsupported criterion return type")


def _criterion_call(criterion: Any, outputs: Dict[str, Any], labels: torch.Tensor, masks: Any = None, has_mask: Any = None, is_sbi: Any = None, ccm_scale: Any = None, loc_only: bool = False, model: Any = None, allow_bce_fallback: bool = False, classifier: Any = None) -> Tuple[torch.Tensor, Dict[str, Any]]:
    if has_mask is not None and not torch.is_tensor(has_mask):
        has_mask = torch.as_tensor(has_mask, dtype=torch.bool, device=labels.device)
    elif torch.is_tensor(has_mask):
        has_mask = has_mask.to(device=labels.device, dtype=torch.bool)
    if is_sbi is not None and not torch.is_tensor(is_sbi):
        is_sbi = torch.as_tensor(is_sbi, dtype=torch.bool, device=labels.device)
    elif torch.is_tensor(is_sbi):
        is_sbi = is_sbi.to(device=labels.device, dtype=torch.bool)
    if classifier is None and model is not None:
        classifier = getattr(model, "classify_from_pooled", getattr(model, "classifier", None))
    pool = {"masks": masks, "mask_targets": masks, "has_mask": has_mask, "is_sbi": is_sbi, "ccm_scale": ccm_scale, "loc_only": bool(loc_only), "model": model, "classifier": classifier}
    fn = getattr(criterion, "forward", criterion)
    try:
        result = _adaptive_call(fn, args=(outputs, labels), pool=pool, ladders=[(outputs, labels)], owner="criterion forward")
        total, loss_dict = _unpack_criterion_result(result)
        if total is not None:
            return total, loss_dict
        raise RuntimeError("criterion returned no total loss")
    except Exception:
        if not allow_bce_fallback:
            raise
    logits = _extract_logits(outputs, None)
    total = F.binary_cross_entropy_with_logits(logits.float().reshape(-1), labels.float().reshape(-1))
    return total, {"bce": total.detach()}


def _make_criterion(args: Any, device: torch.device) -> Any:
    pool = {
        "lambda_dice": args.lambda_dice,
        "lambda_ccm": 0.0 if args.ablation in ("no_ccm", "baseline") else args.lambda_ccm,
        "lambda_rrr": args.lambda_rrr,
        "lambda_weak_mask": args.lambda_weak_mask,
        "label_smoothing": args.label_smoothing,
        "ccm_real_margin": 0.65,
        "loc_loss_mode": args.loc_loss_mode,
    }
    criterion = _adaptive_call(PHDNetMultiTaskLoss, pool=pool, ladders=[()], owner="PHDNetMultiTaskLoss")
    if isinstance(criterion, nn.Module):
        criterion = criterion.to(device)
    return criterion


def _ece(y_true: np.ndarray, y_prob: np.ndarray, bins: int) -> Optional[float]:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    total = y_true.size
    if total == 0:
        return None
    edges = np.linspace(0.0, 1.0, bins + 1)
    ids = np.digitize(np.clip(y_prob, 0.0, 1.0), edges) - 1
    ids = np.clip(ids, 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        members = ids == b
        count = int(np.count_nonzero(members))
        if count == 0:
            continue
        confidence = float(y_prob[members].mean())
        accuracy = float(y_true[members].mean())
        ece += abs(accuracy - confidence) * (count / total)
    return float(ece)


def _fallback_binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    out = {
        "auc": None,
        "eer": None,
        "ap": None,
        "tpr_at_fpr_1e-2": None,
        "log_loss": None,
        "ece": None,
        "brier_score": None,
        "f1_at_0.50": None,
        "acc_at_0.50": None,
        "balanced_acc_at_0.50": None,
    }
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    valid = np.isfinite(y_prob)
    y_true = y_true[valid]
    y_prob = y_prob[valid]
    if y_true.size == 0:
        return out
    y_pred = (y_prob >= 0.5).astype(np.int64)
    out["brier_score"] = float(np.mean((y_prob - y_true) ** 2))
    both_classes = bool(y_true.min() != y_true.max())
    if both_classes:
        try:
            out["auc"] = float(roc_auc_score(y_true, y_prob))
        except Exception:
            pass
        try:
            out["ap"] = float(average_precision_score(y_true, y_prob))
        except Exception:
            pass
        try:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            gap = np.abs(fpr + tpr - 1.0)
            idx = int(np.argmin(gap))
            out["eer"] = float((fpr[idx] + (1.0 - tpr[idx])) / 2.0)
            out["tpr_at_fpr_1e-2"] = float(np.interp(0.01, fpr, tpr))
        except Exception:
            pass
        try:
            clipped = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
            out["log_loss"] = float(log_loss(y_true, clipped, labels=[0, 1]))
        except Exception:
            pass
    out["acc_at_0.50"] = float(np.mean(y_pred == (y_true > 0.5).astype(np.int64)))
    try:
        out["f1_at_0.50"] = float(f1_score(y_true, y_pred, zero_division=0))
        out["balanced_acc_at_0.50"] = float(balanced_accuracy_score(y_true, y_pred))
    except Exception:
        pass
    out["ece"] = _ece(y_true, y_prob, _ECE_BINS)
    return out


def _normalize_metric_dict(source: Any, aliases: Dict[str, str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not isinstance(source, dict):
        return out
    for key, value in source.items():
        canon = aliases.get(_norm_key(key))
        if canon is None:
            canon = key
        out[canon] = value
    return out


def _binary_metrics_result(y_true: Any, y_prob: Any) -> Dict[str, Any]:
    y_true_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    result = _fallback_binary_metrics(y_true_arr, y_prob_arr)
    y_pred_arr = (y_prob_arr >= 0.5).astype(np.int64)
    try:
        primary = _adaptive_call(
            compute_binary_metrics,
            args=(y_true_arr, y_prob_arr),
            pool={"y_true": y_true_arr, "y_prob": y_prob_arr, "labels": y_true_arr, "probs": y_prob_arr, "y_score": y_prob_arr, "scores": y_prob_arr, "y_pred": y_pred_arr, "threshold": 0.5},
            ladders=[(y_true_arr, y_prob_arr), (y_true_arr, y_pred_arr, y_prob_arr), (y_true_arr, y_prob_arr, 0.5)],
            owner="compute_binary_metrics",
        )
        if isinstance(primary, dict):
            for key, value in _normalize_metric_dict(primary, _BINARY_ALIASES).items():
                fv = _safe_float(value)
                if fv is not None:
                    result[key] = fv
    except Exception:
        pass
    return result


def _fallback_thresholds(y_true: Any, y_prob: Any) -> Dict[str, Any]:
    out = {"youden_thresh": None, "eer_thresh": None}
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    if y_true.size < 2 or y_true.min() == y_true.max():
        return out
    try:
        fpr, tpr, thr = roc_curve(y_true, y_prob)
        finite = np.isfinite(thr)
        if not np.any(finite):
            return out
        fpr_f = fpr[finite]
        tpr_f = tpr[finite]
        thr_f = thr[finite]
        out["youden_thresh"] = float(thr_f[int(np.argmax(tpr_f - fpr_f))])
        out["eer_thresh"] = float(thr_f[int(np.argmin(np.abs(fpr_f + tpr_f - 1.0)))])
    except Exception:
        pass
    return out


def _thresholds_result(y_true: Any, y_prob: Any) -> Dict[str, Any]:
    y_true_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_prob_arr = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    result = _fallback_thresholds(y_true_arr, y_prob_arr)
    try:
        primary = _adaptive_call(
            find_val_thresholds,
            args=(y_true_arr, y_prob_arr),
            pool={"y_true": y_true_arr, "y_prob": y_prob_arr, "labels": y_true_arr, "probs": y_prob_arr, "y_score": y_prob_arr},
            ladders=[(y_true_arr, y_prob_arr)],
            owner="find_val_thresholds",
        )
        if isinstance(primary, dict):
            for key, value in _normalize_metric_dict(primary, _THRESHOLD_ALIASES).items():
                fv = _safe_float(value)
                if fv is not None:
                    result[key] = fv
    except Exception:
        pass
    return result


def _auc_from_parts(positive_probs: List[float], negative_probs: List[float]) -> Optional[float]:
    if len(positive_probs) == 0 or len(negative_probs) == 0:
        return None
    y = np.concatenate([np.ones(len(positive_probs)), np.zeros(len(negative_probs))])
    p = np.concatenate([np.asarray(positive_probs, dtype=np.float64), np.asarray(negative_probs, dtype=np.float64)])
    try:
        return float(roc_auc_score(y, p))
    except Exception:
        return None


def _aggregate_videos(labels: List[float], probs: List[float], vids: List[str], manips: Optional[List[Optional[str]]] = None) -> Tuple[List[float], List[float], List[Optional[str]], List[dict]]:
    order: List[dict] = []
    index: Dict[str, int] = {}
    for i, vid in enumerate(vids):
        key = str(vid)
        if key not in index:
            index[key] = len(order)
            order.append({"label": 0.0, "prob_sum": 0.0, "count": 0, "manip": None})
        record = order[index[key]]
        record["label"] = max(record["label"], float(labels[i]))
        record["prob_sum"] += float(probs[i])
        record["count"] += 1
        if manips is not None and i < len(manips):
            m = manips[i]
            if m is not None and str(m).lower() != "real":
                record["manip"] = str(m)
    vlabels = [r["label"] for r in order]
    vprobs = [r["prob_sum"] / max(r["count"], 1) for r in order]
    vmanips = [r["manip"] for r in order]
    return vlabels, vprobs, vmanips, order


def _video_metrics_result(frame_labels: List[float], frame_probs: List[float], video_ids: List[str]) -> Dict[str, Any]:
    vlabels, vprobs, _, _ = _aggregate_videos(frame_labels, frame_probs, video_ids)
    result = _binary_metrics_result(vlabels, vprobs)
    try:
        sig = _signature(compute_video_metrics)
        names = set(sig.parameters.keys()) if sig is not None else set()
        vid_names = {"video_ids", "vids", "video_id", "groups", "group_ids", "video_names", "video", "ids", "video_keys", "clip_ids", "clip_names"}
        labels_arr = np.asarray(frame_labels, dtype=np.float64).reshape(-1)
        probs_arr = np.asarray(frame_probs, dtype=np.float64).reshape(-1)
        vlabels_arr = np.asarray(vlabels, dtype=np.float64).reshape(-1)
        vprobs_arr = np.asarray(vprobs, dtype=np.float64).reshape(-1)
        if any(name in names for name in vid_names):
            ids = [str(v) for v in video_ids]
            primary = _adaptive_call(
                compute_video_metrics,
                args=(labels_arr, probs_arr, ids),
                pool={"y_true": labels_arr, "y_prob": probs_arr, "labels": labels_arr, "probs": probs_arr, "y_score": probs_arr, "video_ids": ids, "vids": ids, "groups": ids, "video_names": ids, "video_id": ids, "clip_ids": ids},
                ladders=[(labels_arr, probs_arr, ids)],
                owner="compute_video_metrics",
            )
        else:
            primary = _adaptive_call(
                compute_video_metrics,
                args=(vlabels_arr, vprobs_arr),
                pool={"y_true": vlabels_arr, "y_prob": vprobs_arr, "labels": vlabels_arr, "probs": vprobs_arr, "y_score": vprobs_arr},
                ladders=[(vlabels_arr, vprobs_arr)],
                owner="compute_video_metrics",
            )
        if isinstance(primary, dict):
            for key, value in _normalize_metric_dict(primary, _BINARY_ALIASES).items():
                fv = _safe_float(value)
                if fv is not None:
                    result[key] = fv
    except Exception:
        pass
    return result


def _fallback_pixel_metrics(preds: np.ndarray, gts: np.ndarray) -> Dict[str, Any]:
    out = {"dice_at_0.50": None, "iou_at_0.50": None, "pbca": None, "best_f1": None}
    preds = np.asarray(preds, dtype=np.float32)
    gts = np.asarray(gts, dtype=np.float32)
    if preds.ndim < 2 or preds.shape[0] == 0:
        return out
    p = preds.reshape(preds.shape[0], -1)
    g = (gts.reshape(gts.shape[0], -1) > 0.5).astype(np.float32)
    keep = g.sum(axis=1) > 0
    p = p[keep]
    g = g[keep]
    if p.shape[0] == 0:
        return out
    pb = (p >= 0.5).astype(np.float32)
    inter_rows = (pb * g).sum(axis=1)
    denom_rows = pb.sum(axis=1) + g.sum(axis=1)
    dice_rows = np.where(denom_rows > 0, 2.0 * inter_rows / np.maximum(denom_rows, 1e-8), 1.0)
    out["dice_at_0.50"] = float(dice_rows.mean())
    union_rows = np.maximum(pb, g).sum(axis=1)
    iou_rows = np.where(union_rows > 0, inter_rows / np.maximum(union_rows, 1e-8), 1.0)
    out["iou_at_0.50"] = float(iou_rows.mean())
    out["pbca"] = float((pb == g).mean())
    flat_p = p.reshape(-1)
    flat_g = g.reshape(-1)
    if flat_p.size > 4000000:
        idx = np.linspace(0, flat_p.size - 1, num=4000000).astype(np.int64)
        flat_p = flat_p[idx]
        flat_g = flat_g[idx]
    best = None
    for t in np.arange(0.05, 0.96, 0.05):
        sel = flat_p >= t
        tp = float(np.count_nonzero(sel & (flat_g > 0.5)))
        fp = float(np.count_nonzero(sel & (flat_g <= 0.5)))
        fn = float(np.count_nonzero((~sel) & (flat_g > 0.5)))
        denom = 2.0 * tp + fp + fn
        if denom <= 0:
            continue
        f1 = 2.0 * tp / denom
        if best is None or f1 > best:
            best = f1
    out["best_f1"] = best
    return out


def _pixel_metrics_result(preds: np.ndarray, gts: np.ndarray) -> Dict[str, Any]:
    result = _fallback_pixel_metrics(preds, gts)
    try:
        primary = _adaptive_call(
            compute_pixel_localization_metrics,
            args=(preds, gts),
            pool={"preds": preds, "gts": gts, "pred": preds, "gt": gts, "y_pred": preds, "y_true": gts, "pred_probs": preds, "pred_masks": preds, "gt_masks": gts, "probs": preds, "threshold": 0.5, "thresh": 0.5, "bin_threshold": 0.5},
            ladders=[(preds, gts), (preds, gts, 0.5)],
            owner="compute_pixel_localization_metrics",
        )
        if isinstance(primary, dict):
            for key, value in _normalize_metric_dict(primary, _PIXEL_ALIASES).items():
                fv = _safe_float(value)
                if fv is not None:
                    result[key] = fv
    except Exception:
        pass
    return result


def _mean_pixel_metrics(pixel: Dict[str, Any], keys: List[str]) -> Dict[str, Any]:
    out = {"dice_at_0.50": None, "iou_at_0.50": None, "pbca": None, "best_f1": None}
    for metric in ("dice_at_0.50", "iou_at_0.50", "pbca", "best_f1"):
        values = []
        for key in keys:
            entry = pixel.get(key)
            if isinstance(entry, dict) and entry.get(metric) is not None:
                values.append(float(entry[metric]))
        if values:
            out[metric] = float(np.mean(values))
    return out


def _temperature_result(logits: Any, labels: Any) -> Optional[float]:
    logits_arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    labels_arr = np.asarray(labels, dtype=np.float64).reshape(-1)
    if logits_arr.size == 0 or labels_arr.size == 0 or labels_arr.min() == labels_arr.max():
        return None
    try:
        primary = _adaptive_call(
            fit_temperature_scaling,
            args=(logits_arr, labels_arr),
            pool={"logits": logits_arr, "labels": labels_arr, "y_true": labels_arr, "targets": labels_arr, "y": labels_arr, "scores": logits_arr},
            ladders=[(logits_arr, labels_arr), (logits_arr.reshape(-1, 1), labels_arr)],
            owner="fit_temperature_scaling",
        )
        value = _safe_float(primary)
        if value is not None and value > 0:
            return value
    except Exception:
        pass
    try:
        z = torch.as_tensor(logits_arr, dtype=torch.float64).reshape(-1, 1)
        y = torch.as_tensor(labels_arr, dtype=torch.float64).reshape(-1, 1)
        log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=60)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(z / torch.exp(log_t), y)
            loss.backward()
            return loss

        optimizer.step(closure)
        t = float(torch.exp(log_t.detach()).item())
        if math.isfinite(t) and t > 0:
            return t
    except Exception:
        pass
    return None


def _cohens_d_result(real_values: Any, fake_values: Any) -> Optional[float]:
    real = np.asarray(real_values, dtype=np.float64).reshape(-1)
    fake = np.asarray(fake_values, dtype=np.float64).reshape(-1)
    if real.size == 0 or fake.size == 0:
        return None
    try:
        primary = _adaptive_call(
            compute_cohens_d,
            args=(real, fake),
            pool={"real": real, "fake": fake, "real_values": real, "fake_values": fake, "a": real, "b": fake, "group_a": real, "group_b": fake},
            ladders=[(real, fake), (fake, real)],
            owner="compute_cohens_d",
        )
        value = _safe_float(primary)
        if value is not None:
            return value
    except Exception:
        pass
    mr = float(real.mean())
    mf = float(fake.mean())
    vr = float(real.var(ddof=1)) if real.size > 1 else 0.0
    vf = float(fake.var(ddof=1)) if fake.size > 1 else 0.0
    pooled = math.sqrt(((real.size - 1) * vr + (fake.size - 1) * vf) / max(real.size + fake.size - 2, 1))
    if pooled <= 0:
        return None
    return (mf - mr) / pooled


def validate_epoch(model: Any, ema: Optional[ModelEMAV3], loader: Any, device: torch.device, args: Any, epoch: int = 0) -> Dict[str, Any]:
    if ema is not None:
        ema.apply_shadow()
    was_training = model.training
    model.eval()
    frame_logits: List[float] = []
    frame_labels: List[float] = []
    frame_probs: List[float] = []
    frame_manips: List[Optional[str]] = []
    frame_vids: List[Optional[str]] = []
    her_real: List[float] = []
    her_fake: List[float] = []
    pixel_store: Dict[str, Dict[str, list]] = {}
    stored = 0
    real_pos_pixels = 0
    real_total_pixels = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"val epoch {epoch}", dynamic_ncols=True, leave=False):
            try:
                parsed = _parse_batch(batch, device)
            except (ValueError, TypeError):
                continue
            images = _prep_images(parsed["images"], device)
            if images is None:
                continue
            labels_list = parsed["labels"].detach().reshape(-1).float().cpu().tolist()
            with _autocast(device.type, torch.bfloat16, device.type == "cuda" and _AMP_BF16):
                outputs = _forward_model(model, images, loc_only=False)
            logits = _extract_logits(outputs, model)
            probs_list = torch.sigmoid(logits.detach().float().reshape(-1)).cpu().tolist()
            logits_list = logits.detach().float().reshape(-1).cpu().tolist()
            frame_logits.extend(logits_list)
            frame_labels.extend(labels_list)
            frame_probs.extend(probs_list)
            manips = parsed["manips"]
            if not manips:
                manips = ["real" if lv <= 0.5 else "unknown" for lv in labels_list]
            frame_manips.extend(manips)
            vids = parsed["video_ids"]
            if not vids:
                vids = [None for _ in labels_list]
            frame_vids.extend(vids)
            her = outputs.get("her_global") if isinstance(outputs, dict) else None
            if torch.is_tensor(her):
                her_values = her.detach().float().reshape(-1).cpu().tolist()
                for lv, hv in zip(labels_list, her_values):
                    if hv is not None and math.isfinite(float(hv)):
                        if lv <= 0.5:
                            her_real.append(float(hv))
                        else:
                            her_fake.append(float(hv))
            mask_logits = outputs.get("mask_logits") if isinstance(outputs, dict) else None
            masks = parsed["masks"]
            if torch.is_tensor(mask_logits):
                mp = torch.sigmoid(mask_logits.detach().float())
                mp = _to_bchw3(mp)
                gt_np = None
                if torch.is_tensor(masks):
                    gt = _to_bchw3(masks.detach().float())
                    if tuple(mp.shape[-2:]) != tuple(gt.shape[-2:]):
                        mp = F.interpolate(mp.unsqueeze(1), size=tuple(gt.shape[-2:]), mode="bilinear", align_corners=False).squeeze(1)
                    gt_np = gt.detach().cpu().numpy() > 0.5
                mp_np = mp.detach().cpu().numpy().astype(np.float16)
                has_list = parsed["has_mask_list"]
                for i, lv in enumerate(labels_list):
                    if i >= mp_np.shape[0]:
                        break
                    if lv <= 0.5:
                        real_total_pixels += int(mp_np[i].size)
                        real_pos_pixels += int((mp_np[i] >= 0.5).sum())
                        continue
                    hm = None
                    if has_list is not None and i < len(has_list):
                        hm = has_list[i]
                    if hm is None and gt_np is not None and i < gt_np.shape[0]:
                        hm = bool(gt_np[i].any())
                    if not hm or gt_np is None or i >= gt_np.shape[0]:
                        continue
                    if stored >= _PIXEL_STORE_CAP:
                        continue
                    mkey = manips[i] if i < len(manips) and manips[i] is not None else "unknown"
                    bucket = pixel_store.setdefault(mkey, {"p": [], "g": []})
                    bucket["p"].append(mp_np[i])
                    bucket["g"].append(gt_np[i].astype(np.bool_))
                    stored += 1
    frame = _binary_metrics_result(frame_labels, frame_probs)
    have_vids = len(frame_vids) > 0 and any(v is not None for v in frame_vids)
    vlabels: List[float] = []
    vprobs: List[float] = []
    vmanips: List[Optional[str]] = []
    if have_vids:
        safe_vids = [str(v) if v is not None else f"sample_{i}" for i, v in enumerate(frame_vids)]
        vlabels, vprobs, vmanips, _ = _aggregate_videos(frame_labels, frame_probs, safe_vids, frame_manips)
        video = _video_metrics_result(frame_labels, frame_probs, safe_vids)
        video_thresholds = _thresholds_result(vlabels, vprobs)
    else:
        video = dict(frame)
        video_thresholds = _thresholds_result(frame_labels, frame_probs)
    frame_thresholds = _thresholds_result(frame_labels, frame_probs)
    per_manip_frame_auc: Dict[str, Any] = {}
    per_manip_video_auc: Dict[str, Any] = {}
    labels_arr = np.asarray(frame_labels, dtype=np.float64)
    probs_arr = np.asarray(frame_probs, dtype=np.float64)
    real_frames = labels_arr <= 0.5
    for m in _ALL_MANIPS:
        sel = np.zeros(labels_arr.shape[0], dtype=bool)
        for i, fm in enumerate(frame_manips):
            sel[i] = labels_arr[i] > 0.5 and _same_manip(fm, m)
        per_manip_frame_auc[m] = _auc_from_parts(probs_arr[sel].tolist(), probs_arr[real_frames].tolist())
    if have_vids:
        for m in _ALL_MANIPS:
            pos = [vprobs[i] for i in range(len(vlabels)) if vlabels[i] > 0.5 and _same_manip(vmanips[i], m)]
            neg = [vprobs[i] for i in range(len(vlabels)) if vlabels[i] <= 0.5]
            per_manip_video_auc[m] = _auc_from_parts(pos, neg)
    else:
        for m in _ALL_MANIPS:
            per_manip_video_auc[m] = per_manip_frame_auc[m]
    pixel: Dict[str, Any] = {}
    for m in _ALL_MANIPS:
        bucket = pixel_store.get(m.lower())
        if bucket is None:
            for key, value in pixel_store.items():
                if _same_manip(key, m):
                    bucket = value
                    break
        if bucket is not None and bucket["p"]:
            preds = np.stack(bucket["p"]).astype(np.float32)
            gts = np.stack(bucket["g"]).astype(np.float32)
            pixel[m] = _pixel_metrics_result(preds, gts)
        else:
            pixel[m] = None
    avg3_keys = [m for m in _ALL_MANIPS[:3] if isinstance(pixel.get(m), dict)]
    avg4_keys = [m for m in _ALL_MANIPS if isinstance(pixel.get(m), dict)]
    pixel["avg3"] = _mean_pixel_metrics(pixel, avg3_keys)
    pixel["avg4"] = _mean_pixel_metrics(pixel, avg4_keys)
    real_fp_rate = None
    if real_total_pixels > 0:
        real_fp_rate = float(real_pos_pixels) / float(real_total_pixels)
    temperature = _temperature_result(frame_logits, frame_labels)
    her = {
        "real_mean": float(np.mean(her_real)) if her_real else None,
        "fake_mean": float(np.mean(her_fake)) if her_fake else None,
        "cohens_d": _cohens_d_result(her_real, her_fake) if her_real and her_fake else None,
    }
    avg4_dice = pixel["avg4"].get("dice_at_0.50") if isinstance(pixel.get("avg4"), dict) else None
    avg3_dice = pixel["avg3"].get("dice_at_0.50") if isinstance(pixel.get("avg3"), dict) else None
    pix_dice = _first_float(avg4_dice, avg3_dice)
    video_auc = _first_float(video.get("auc"))
    if video_auc is not None and pix_dice is not None:
        forensic_score = 0.75 * video_auc + 0.25 * pix_dice
    else:
        forensic_score = None
    if was_training:
        model.train()
    else:
        model.eval()
    if ema is not None:
        ema.restore()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "frame": frame,
        "video": video,
        "per_manipulation_video_auc": per_manip_video_auc,
        "per_manipulation_frame_auc": per_manip_frame_auc,
        "pixel": pixel,
        "real_mask_fp_pixel_rate": real_fp_rate,
        "thresholds": {"frame": frame_thresholds, "video": video_thresholds},
        "temperature": temperature,
        "her": her,
        "forensic_score": forensic_score,
        "pix_dice": pix_dice,
    }


def _autocast(device_type: str, dtype: torch.dtype, enabled: bool) -> Any:
    amp_mod = getattr(torch, "amp", None)
    autocast_fn = getattr(amp_mod, "autocast", None) if amp_mod is not None else None
    if autocast_fn is None:
        autocast_fn = getattr(torch, "autocast", None)
    if autocast_fn is None:
        return contextlib.nullcontext()
    try:
        return autocast_fn(device_type=device_type, dtype=dtype, enabled=enabled)
    except TypeError:
        return contextlib.nullcontext()


def _bf16_supported() -> bool:
    if not torch.cuda.is_available():
        return False
    checker = getattr(torch.cuda, "is_bf16_supported", None)
    if checker is None:
        return True
    try:
        return bool(checker())
    except Exception:
        return True


def _train_one_epoch(epoch: int, stage: int, model: Any, ema: Optional[ModelEMAV3], loader: Any, optimizer: Any, criterion: Any, device: torch.device, args: Any, ccm_scale: float, loc_only: bool, global_step: int, warmup_steps: int, total_steps: int, grad_groups: Dict[str, List[Any]], allow_bce_fallback: bool, schedule: bool) -> Dict[str, Any]:
    if loc_only:
        model.eval()
        head = getattr(model, "localization_head", None)
        if head is not None:
            head.train()
    else:
        model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.time()
    loss_sums: Dict[str, float] = {}
    loss_counts: Dict[str, int] = {}
    total_sum = 0.0
    total_batches = 0
    skipped = 0
    seen = 0
    grad_acc: Dict[str, List[float]] = {"backbone": [], "freq": [], "dfsc": [], "cls": [], "loc": []}
    composition = {"real": 0, "sbi": 0, "fake": 0}
    nonfinite = 0
    last_lr: Optional[float] = None
    if optimizer.param_groups:
        last_lr = float(optimizer.param_groups[0].get("lr", 0.0))
    desc = f"stage{stage} epoch {epoch} train"
    for batch in tqdm(loader, desc=desc, dynamic_ncols=True, leave=False):
        try:
            parsed = _parse_batch(batch, device)
        except (ValueError, TypeError) as error:
            if not args.smoke_test:
                raise RuntimeError(f"unparseable training batch in stage {stage} epoch {epoch}") from error
            skipped += 1
            continue
        images = _prep_images(parsed["images"], device)
        if images is None:
            if not args.smoke_test:
                raise RuntimeError(f"training batch without images in stage {stage} epoch {epoch}")
            skipped += 1
            continue
        labels = parsed["labels"].to(device, non_blocking=True).float().reshape(-1)
        masks = parsed["masks"]
        if torch.is_tensor(masks):
            masks = masks.to(device, non_blocking=True)
        has_mask = parsed["has_mask"]
        if torch.is_tensor(has_mask):
            has_mask = has_mask.to(device, non_blocking=True)
        is_sbi = parsed["is_sbi"]
        if torch.is_tensor(is_sbi):
            is_sbi = is_sbi.to(device, non_blocking=True)
            sbi_flags = is_sbi.detach().reshape(-1).bool().cpu()
        else:
            sbi_flags = torch.zeros(labels.numel(), dtype=torch.bool)
        label_flags = labels.detach().cpu() > 0.5
        composition["real"] += int((~label_flags).sum().item())
        composition["sbi"] += int((label_flags & sbi_flags).sum().item())
        composition["fake"] += int((label_flags & ~sbi_flags).sum().item())
        amp_enabled = device.type == "cuda" and _AMP_BF16
        with _autocast(device.type, torch.bfloat16, amp_enabled):
            outputs = _forward_model(model, images, loc_only=loc_only)
            total, loss_dict = _criterion_call(criterion, outputs, labels, masks=masks, has_mask=has_mask, is_sbi=is_sbi, ccm_scale=ccm_scale, loc_only=loc_only, model=model, classifier=getattr(model, "classify_from_pooled", getattr(model, "classifier", None)), allow_bce_fallback=allow_bce_fallback)
        if total is None or not torch.isfinite(total):
            optimizer.zero_grad(set_to_none=True)
            nonfinite += 1
            continue
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        for gkey, mods in grad_groups.items():
            gval = _grad_norm(mods)
            if gval is not None:
                grad_acc[gkey].append(gval)
        torch.nn.utils.clip_grad_norm_(model.parameters(), _GRAD_CLIP_NORM)
        if schedule:
            _apply_lr(optimizer, global_step, warmup_steps, total_steps, _ETA_MIN)
            if optimizer.param_groups:
                last_lr = float(optimizer.param_groups[0].get("lr", last_lr))
        optimizer.step()
        global_step += 1
        if ema is not None:
            ema.update()
        bsz = int(labels.numel())
        total_sum += float(total.detach().float().item())
        total_batches += 1
        seen += bsz
        if isinstance(loss_dict, dict):
            for key, value in loss_dict.items():
                fv = _safe_float(value)
                if fv is None:
                    continue
                loss_sums[key] = loss_sums.get(key, 0.0) + fv
                loss_counts[key] = loss_counts.get(key, 0) + 1
    epoch_sec = max(time.time() - started, 1e-9)
    losses = {key: loss_sums[key] / loss_counts[key] for key in loss_sums}
    grad_means: Dict[str, Any] = {}
    for gkey, values in grad_acc.items():
        grad_means[gkey] = float(np.mean(values)) if values else None
    peak_vram: Optional[float] = None
    if device.type == "cuda":
        peak_vram = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
        torch.cuda.empty_cache()
    return {
        "loss_mean": total_sum / max(total_batches, 1),
        "losses": losses,
        "grad_norms": grad_means,
        "epoch_sec": epoch_sec,
        "samples": seen,
        "samples_per_sec": seen / epoch_sec,
        "peak_vram_mib": peak_vram,
        "skipped_batches": skipped,
        "nonfinite_batches": nonfinite,
        "batch_composition": {key: (value / max(total_batches + nonfinite, 1)) for key, value in composition.items()},
        "global_step": global_step,
        "last_lr": last_lr,
    }


def _torch_load(path: Any) -> Dict[str, Any]:
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def _save_checkpoint(path: Any, model: Any, ema: Optional[ModelEMAV3], optimizer: Any, epoch: int, args: Any, ablation_mode: str, val_thresholds: Any, val_temperature: Any, best_val_video_auc: Any, split_hash: str, stage: int = 1, best_val_pix_dice: Any = None, best_forensic_score: Any = None, use_ema_weights: bool = False) -> None:
    if use_ema_weights and ema is not None:
        ema.apply_shadow()
        try:
            model_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        finally:
            ema.restore()
    else:
        model_state_dict = model.state_dict()
    payload = {
        "model_state_dict": model_state_dict,
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "epoch": int(epoch),
        "args": dict(vars(args)),
        "ablation_mode": ablation_mode,
        "val_thresholds": val_thresholds,
        "val_temperature": val_temperature,
        "best_val_video_auc": _safe_float(best_val_video_auc),
        "split_hash": split_hash,
        "stage": int(stage),
        "best_val_pix_dice": _safe_float(best_val_pix_dice),
        "best_forensic_score": _safe_float(best_forensic_score),
    }
    tmp_path = Path(str(path) + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(str(tmp_path), str(path))


def _split_fingerprint(splits: Any) -> str:
    if splits is None:
        return hashlib.sha256(b"synthetic_smoke").hexdigest()
    try:
        blob = json.dumps(splits, sort_keys=True, default=str)
    except Exception:
        blob = str(splits)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _split_source_label(splits: Any) -> str:
    if isinstance(splits, dict):
        for key in ("split_source", "source", "split_version", "name"):
            if key in splits and splits[key] is not None:
                return str(splits[key])
    for attr in ("split_source", "source", "split_version", "name"):
        value = getattr(splits, attr, None)
        if value is not None:
            return str(value)
    return "load_official_ffpp_splits"


def _extract_split(splits: Any, name: str) -> Any:
    if splits is None:
        return None
    aliases = [name, name.lower(), name.upper(), f"{name}_split", f"{name}_list", f"{name}_items", f"{name}set", f"{name}_set", f"_{name}"]
    if isinstance(splits, dict):
        lowered = {str(k).lower(): k for k in splits.keys()}
        for alias in aliases:
            if alias in splits and splits[alias] is not None:
                return splits[alias]
            low = alias.lower()
            if low in lowered:
                value = splits[lowered[low]]
                if value is not None:
                    return value
    else:
        for alias in aliases:
            if hasattr(splits, alias):
                value = getattr(splits, alias)
                if value is not None:
                    return value
    if isinstance(splits, (list, tuple)) and len(splits) == 3:
        index = {"train": 0, "val": 1, "test": 2}.get(name)
        if index is not None:
            return splits[index]
    nested = None
    if isinstance(splits, dict):
        for key in ("splits", "split_dict", "data"):
            value = splits.get(key)
            if isinstance(value, dict):
                nested = value
                break
    else:
        for attr in ("splits", "split_dict"):
            value = getattr(splits, attr, None)
            if isinstance(value, dict):
                nested = value
                break
    if nested is not None:
        return _extract_split(nested, name)
    return None


def _try_load_items(args: Any, processed_root: Path, splits: Any, split_name: str, manips: List[str]) -> Any:
    if not callable(load_ffpp_v3_items):
        return None
    compression = str(args.train_compression)
    compression_list = compression.split("_") if "_" in compression else [compression]
    pool = {
        "root": str(processed_root),
        "processed_root": str(processed_root),
        "data_root": str(processed_root),
        "base_dir": str(processed_root),
        "split": split_name,
        "split_name": split_name,
        "phase": split_name,
        "subset": split_name,
        "which": split_name,
        "split_key": split_name,
        "compression": compression,
        "cprs": compression,
        "quality": compression,
        "compressions": compression_list,
        "compression_list": compression_list,
        "splits": splits,
        "split_dict": splits,
        "manipulations": manips,
        "exclude_manipulations": _excluded_list(args),
        "include_nt_mask": bool(args.include_nt_mask),
        "sbi_mode": args.sbi_mode,
        "seed": args.seed,
        "args": args,
    }
    try:
        result = _adaptive_call(load_ffpp_v3_items, pool=pool, ladders=[(str(processed_root), split_name, compression), (str(processed_root), split_name), (split_name, compression)], owner="load_ffpp_v3_items")
    except Exception:
        return None
    if isinstance(result, (list, tuple)) and len(result) > 0:
        return list(result)
    if isinstance(result, dict) and result:
        return result
    return None


def _ensure_frame_records(args: Any, processed_root: Path, split_name: str, manips: List[str], records: Any) -> Any:
    if isinstance(records, (list, tuple)) and len(records) > 0 and isinstance(records[0], dict):
        return records
    compression = str(args.train_compression)
    compression_list = compression.split("_") if "_" in compression else [compression]
    items, meta = load_ffpp_v3_items(split=split_name, compressions=compression_list, manipulations=manips, exclude_manipulations=(_excluded_list(args) if split_name == "train" else None), processed_root=str(processed_root))
    if not items:
        raise RuntimeError(f"no frame records loaded for split {split_name!r}: {meta}")
    print(f"{split_name} frame records loaded from manifest: {len(items)}")
    return items


def _load_splits(args: Any, processed_root: Path) -> Any:
    compression = str(args.train_compression)
    compression_list = compression.split("_") if "_" in compression else [compression]
    pool = {
        "root": str(processed_root),
        "processed_root": str(processed_root),
        "data_root": str(processed_root),
        "base_dir": str(processed_root),
        "split_root": str(processed_root),
        "compression": compression,
        "cprs": compression,
        "quality": compression,
        "compressions": compression_list,
        "compression_list": compression_list,
        "manipulations": list(_ALL_MANIPS),
        "exclude_manipulations": _excluded_list(args),
        "seed": args.seed,
        "args": args,
    }
    return _adaptive_call(load_official_ffpp_splits, pool=pool, ladders=[(compression,), (str(processed_root), compression), (str(processed_root),)], owner="load_official_ffpp_splits")


def _build_unified_dataset(args: Any, records: Any, split_name: str, is_train: bool, processed_root: Path, manips: List[str], splits: Any) -> Any:
    compression = str(args.train_compression)
    compression_list = compression.split("_") if "_" in compression else [compression]
    pool = {
        "root": str(processed_root),
        "processed_root": str(processed_root),
        "data_root": str(processed_root),
        "base_dir": str(processed_root),
        "dataset_root": str(processed_root),
        "items": records,
        "split_items": records,
        "samples": records,
        "records": records,
        "split_list": records,
        "split_records": records,
        "file_list": records,
        "split": split_name,
        "split_name": split_name,
        "phase": split_name,
        "subset": split_name,
        "split_key": split_name,
        "split_id": split_name,
        "compression": compression,
        "cprs": compression,
        "quality": compression,
        "compressions": compression_list,
        "compression_list": compression_list,
        "manipulations": manips,
        "manipulation_types": manips,
        "manip_types": manips,
        "attack_types": manips,
        "attacks": manips,
        "exclude_manipulations": _excluded_list(args),
        "sbi_mode": args.sbi_mode,
        "sbi_prob": 0.0,
        "include_nt_mask": bool(args.include_nt_mask),
        "use_nt_masks": bool(args.include_nt_mask),
        "nt_masks": bool(args.include_nt_mask),
        "is_train": is_train,
        "train": is_train,
        "training": is_train,
        "train_mode": is_train,
        "seed": args.seed,
        "splits": splits,
        "split_dict": splits,
        "official_splits": splits,
        "args": args,
    }
    required_fill = {
        "image_size": 256,
        "img_size": 256,
        "input_size": 256,
        "resolution": 256,
        "size": 256,
        "resize": 256,
        "seed": args.seed,
        "compression": compression,
        "split": split_name,
        "sbi_mode": args.sbi_mode,
        "include_nt_mask": bool(args.include_nt_mask),
        "is_train": is_train,
        "manipulations": manips,
    }
    ladders = []
    if records is not None:
        ladders.append((records,))
    ladders.append((str(processed_root), split_name))
    ladders.append((str(processed_root), split_name, manips))
    return _adaptive_call(UnifiedForensicsDatasetV3, pool=pool, required_fill=required_fill, ladders=ladders, owner="UnifiedForensicsDatasetV3")


def _build_smoke_dataset(args: Any, processed_root: Path, split_name: str, is_train: bool) -> Any:
    n = 32 if is_train else 16
    pool = {
        "root": str(processed_root),
        "processed_root": str(processed_root),
        "data_root": str(processed_root),
        "base_dir": str(processed_root),
        "num_samples": n,
        "n_samples": n,
        "num_items": n,
        "length": n,
        "total_samples": n,
        "image_size": 256,
        "img_size": 256,
        "input_size": 256,
        "resolution": 256,
        "seed": args.seed,
        "phase": split_name,
        "split": split_name,
        "split_name": split_name,
        "subset": split_name,
        "is_train": is_train,
        "train": is_train,
        "training": is_train,
        "sbi_mode": args.sbi_mode,
        "include_nt_mask": bool(args.include_nt_mask),
        "compression": str(args.train_compression),
        "manipulations": list(_ALL_MANIPS),
        "args": args,
    }
    required_fill = {
        "image_size": 256,
        "img_size": 256,
        "input_size": 256,
        "resolution": 256,
        "size": n,
        "num_samples": n,
        "n_samples": n,
        "length": n,
        "num_items": n,
        "total_samples": n,
        "seed": args.seed,
    }
    return _adaptive_call(SyntheticSmokeDatasetV3, pool=pool, required_fill=required_fill, ladders=[(), (split_name,), (n,), (256, n)], owner="SyntheticSmokeDatasetV3")


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _loader_common(args: Any, device: torch.device, offset: int) -> Dict[str, Any]:
    generator = torch.Generator()
    generator.manual_seed(int(args.seed) + offset)
    common: Dict[str, Any] = {"num_workers": args.num_workers, "pin_memory": device.type == "cuda", "persistent_workers": args.num_workers > 0, "worker_init_fn": _seed_worker, "generator": generator}
    if args.num_workers > 0:
        common["prefetch_factor"] = args.prefetch_factor
    return common


def _make_train_loader(train_ds: Any, args: Any, device: torch.device) -> DataLoader:
    sampler = BalancedBatchSamplerV3(train_ds, batch_size=args.batch_size, sbi_mode=args.sbi_mode, seed=args.seed)
    if len(sampler) <= 0:
        raise RuntimeError("balanced batch sampler produced no batches (no real training items?)")
    return DataLoader(train_ds, batch_sampler=sampler, **_loader_common(args, device, 0))


def _make_val_loader(val_ds: Any, args: Any, device: torch.device) -> DataLoader:
    return DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, **_loader_common(args, device, 1))


def _loader_steps(loader: Any, dataset: Any, batch_size: int) -> int:
    try:
        n = len(loader)
        if n > 0:
            return int(n)
    except Exception:
        pass
    try:
        size = len(dataset)
        return max(1, int(size) // max(1, int(batch_size)))
    except Exception:
        return 1


def _phdnet_defaults() -> Dict[str, float]:
    defaults = {"drop_path_rate": 0.1, "dropout": 0.1}
    sig = _signature(PHDNet.__init__)
    if sig is None:
        return defaults
    params = sig.parameters
    for key in ("drop_path_rate", "dropout"):
        param = params.get(key)
        if param is not None and param.default is not inspect.Parameter.empty:
            try:
                defaults[key] = float(param.default)
            except (TypeError, ValueError):
                pass
    return defaults


def _build_phdnet(args: Any) -> Any:
    defaults = _phdnet_defaults()
    use_pretrained = not args.no_pretrained
    pool = {
        "ablation_mode": args.ablation,
        "use_pretrained_backbone": use_pretrained,
        "drop_path_rate": defaults["drop_path_rate"],
        "dropout": defaults["dropout"],
        "freq_drop_prob": args.freq_drop_prob,
        "disable_her": bool(args.disable_her),
        "disable_edge_guide": bool(args.disable_edge_guide),
        "ablation": args.ablation,
        "mode": args.ablation,
        "pretrained": use_pretrained,
        "use_pretrained": use_pretrained,
    }
    return _adaptive_call(PHDNet, pool=pool, ladders=[(args.ablation,)], owner="PHDNet")


def _build_meso4() -> Any:
    try:
        return Meso4()
    except TypeError:
        return _adaptive_call(Meso4, pool={"num_classes": 2}, required_fill={"num_classes": 2}, ladders=[(), (2,)], owner="Meso4")


class _Meso4Wrapper(nn.Module):
    def __init__(self, meso: Any) -> None:
        super().__init__()
        self.meso = meso

    def forward(self, rgb: torch.Tensor, compute_mask: bool = True, loc_only: bool = False) -> Dict[str, Any]:
        out = self.meso(rgb)
        if isinstance(out, (list, tuple)) and out:
            out = out[0]
        if not torch.is_tensor(out):
            raise TypeError("Meso4 forward returned unsupported output")
        logits = out
        if logits.dim() == 1:
            logits = logits.unsqueeze(1)
        if logits.size(-1) > 1:
            fake = logits[:, 1:2]
            row_sums = logits.sum(dim=-1, keepdim=True)
            if row_sums.numel() > 0 and bool((row_sums - 1.0).abs().max().item() < 1e-3):
                fake = torch.logit(fake.clamp(1e-6, 1.0 - 1e-6))
            logits = fake
        return {"logits": logits.float(), "embedding": None, "mask_logits": None, "her_global": None, "fused_14": None, "pooled": None}


def _build_model(args: Any, device: torch.device) -> Any:
    if args.model == "meso4":
        model = _Meso4Wrapper(_build_meso4())
    else:
        model = _build_phdnet(args)
        if not args.no_pretrained and not getattr(model, "backbone_pretrained", False):
            # PHDNet falls back to random backbone weights when the ImageNet download fails;
            # a protocol run must not silently train from scratch.
            raise RuntimeError(
                "ImageNet-pretrained backbone weights could not be loaded (see the warning above); "
                "refusing to train from random init. Check network access or HF_HOME cache, "
                "or pass --no_pretrained to train from scratch on purpose."
            )
    return model.to(device)


def _git_commit() -> Optional[str]:
    git_dir = PROJECT_ROOT / ".git"
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(" ", 1)[1].strip()
        ref_file = git_dir / ref
        if ref_file.is_file():
            return ref_file.read_text(encoding="utf-8").strip()
        packed = git_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split(" ")
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0]
    except OSError:
        return None
    return None


def _processed_manifest_summary(processed_root: Path) -> Optional[Dict[str, Any]]:
    path = Path(processed_root) / "manifest_ffpp_v3.json"
    if not path.is_file():
        return None
    raw = path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:
        return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "metadata": None}
    meta = data.get("metadata") if isinstance(data, dict) else None
    keys = ("detector", "detector_backend", "detector_requested", "score_threshold", "frames_per_video", "img_save_size", "crop_scale", "generated_at", "videos_failed", "videos_no_face", "faces_saved", "masks_saved")
    summary = {k: meta.get(k) for k in keys} if isinstance(meta, dict) else None
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "metadata": summary}


def collect_run_manifest(args: Any, model: Any, splits: Any, processed_root: Optional[Path] = None) -> Dict[str, Any]:
    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    if splits is None:
        split_source = "SyntheticSmokeDatasetV3"
        split_hash = hashlib.sha256(b"synthetic_smoke").hexdigest()
    else:
        split_source = _split_source_label(splits)
        split_hash = _split_fingerprint(splits)
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "seed": int(args.seed),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "split_source": split_source,
        "split_hash": split_hash,
        "args": dict(vars(args)),
        "git_commit": _git_commit(),
        "processed_manifest": _processed_manifest_summary(processed_root) if processed_root is not None else None,
        "total_params": total_params,
        "backbone_pretrained": bool(getattr(model, "backbone_pretrained", False)),
        "trainable_params": trainable_params,
    }


def _flatten_record(record: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    flat: Dict[str, Any] = {}
    for key, value in record.items():
        name = f"{prefix}_{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(_flatten_record(value, name))
        else:
            flat[name] = value
    return flat


def _csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if math.isfinite(value):
            return format(value, ".8g")
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str)
    except Exception:
        return str(value)


def _write_metrics_csv(path: Any, records: List[Dict[str, Any]]) -> None:
    rows = [_flatten_record(record) for record in records]
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row[key]) for key in row})


def _run_name(args: Any) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = [args.model, args.ablation, args.train_compression, f"seed{args.seed}"]
    excluded = _excluded_list(args)
    if excluded:
        parts.append("loo-" + "-".join(e.lower() for e in excluded))
    if args.sbi_mode != "none":
        parts.append(f"sbi-{args.sbi_mode}")
    if args.include_nt_mask:
        parts.append("ntmask")
    if args.smoke_test:
        parts.append("smoke")
    parts.append(stamp)
    return "_".join(parts)


def _resolve_resume(args: Any, outputs_root: Path) -> Optional[Path]:
    value = str(args.resume or "").strip()
    if not value:
        return None
    if value.lower() != "auto":
        path = Path(value)
        if path.exists():
            return path
        raise FileNotFoundError(f"resume checkpoint not found: {value}")
    if args.output_dir:
        base = Path(args.output_dir)
        candidates = sorted(base.rglob("latest.pt"), key=lambda p: p.stat().st_mtime)
    else:
        candidates = sorted(outputs_root.rglob("latest.pt"), key=lambda p: p.stat().st_mtime)
    if not candidates:
        print("auto resume found no latest.pt checkpoint, starting fresh")
        return None
    return candidates[-1]


def _call_root_fn(fn: Any, fallback: Path, args: Any = None) -> Path:
    try:
        return Path(fn())
    except TypeError:
        pass
    except Exception:
        return Path(fallback)
    for candidate in ((args,), (None,)):
        try:
            return Path(fn(*candidate))
        except Exception:
            continue
    return Path(fallback)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PHD-Net v3 two-stage FaceForensics++ training")
    parser.add_argument("--model", type=str, default="phdnet", choices=["phdnet", "meso4"])
    parser.add_argument("--ablation", type=str, default="full", choices=["full", "no_qpc", "no_lfg", "no_dfsc", "classical_freq", "no_ccm", "monochrome_pc", "baseline"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_compression", type=str, default="c23", choices=["c23", "c40", "c23_c40"])
    parser.add_argument("--exclude_manipulations", type=str, default="")
    parser.add_argument("--include_nt_mask", action="store_true")
    parser.add_argument("--sbi_mode", type=str, default="multi_region", choices=["multi_region", "full_face", "none"])
    parser.add_argument("--freq_drop_prob", type=float, default=0.20)
    parser.add_argument("--disable_her", action="store_true")
    parser.add_argument("--disable_edge_guide", action="store_true")
    parser.add_argument("--loc_loss_mode", type=str, default="composite", choices=["composite", "bce_dice"])
    parser.add_argument("--lambda_dice", type=float, default=1.0)
    parser.add_argument("--lambda_ccm", type=float, default=0.15)
    parser.add_argument("--lambda_rrr", type=float, default=0.02)
    parser.add_argument("--lambda_weak_mask", type=float, default=0.02)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--min_epochs", type=int, default=12)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    parser.add_argument("--early_stop_patience", type=int, default=8)
    parser.add_argument("--stage2_loc_epochs", type=int, default=6)
    parser.add_argument("--stage2_lr", type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--backbone_lr_mult", type=float, default=0.25)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=2)
    parser.add_argument("--processed_root", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--allow_any_detector", action="store_true")
    args = parser.parse_args()
    if args.ablation == "baseline":
        # The baseline has no CCM or localization head: only the BCE classification loss
        # on the same data, SBI recipe and optimiser as the full model.
        forced = {"lambda_dice": 0.0, "lambda_ccm": 0.0, "lambda_rrr": 0.0, "lambda_weak_mask": 0.0, "stage2_loc_epochs": 0}
        changed = {key: value for key, value in forced.items() if getattr(args, key) != value}
        for key, value in forced.items():
            setattr(args, key, value)
        if changed:
            print(f"baseline ablation: forcing {changed}")
    if args.smoke_test:
        args.epochs = 2
        args.stage2_loc_epochs = 1
        args.batch_size = 8
        args.no_pretrained = True
    return args


def main() -> None:
    args = _parse_args()
    seed_everything(args.seed)
    global _AMP_BF16
    if args.device in ("auto", ""):
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            print("cuda requested but unavailable, falling back to cpu")
            device = torch.device("cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        _AMP_BF16 = _bf16_supported()
        try:
            torch.cuda.set_per_process_memory_fraction(0.92, device=device.index if device.index is not None else 0)
        except Exception as error:
            print(f"could not set CUDA memory fraction: {error}")
    processed_root = Path(args.processed_root) if args.processed_root else _call_root_fn(get_processed_v3_root, PROJECT_ROOT / "processed_v3", args)
    outputs_root = _call_root_fn(get_outputs_v3_root, PROJECT_ROOT / "outputs_v3", args)
    run_dir = Path(args.output_dir) if args.output_dir else outputs_root / "train" / _run_name(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}")
    print(f"run dir: {run_dir}")
    if args.smoke_test:
        print("smoke test mode: synthetic data, 2 stage-1 epochs, 1 stage-2 epoch, batch_size=8, no pretrained download")
    excluded = _excluded_list(args)
    excluded_lower = {e.lower() for e in excluded}
    train_manips = [m for m in _ALL_MANIPS if m.lower() not in excluded_lower] or list(_ALL_MANIPS)
    val_manips = list(_ALL_MANIPS)
    print(f"train manipulations: {train_manips}")
    if excluded:
        print(f"leave-one-out excluded from train (kept in val for generalization): {excluded}")
    resume_path = _resolve_resume(args, outputs_root)
    splits = None
    if args.smoke_test:
        train_ds = _build_smoke_dataset(args, processed_root, "train", True)
        val_ds = _build_smoke_dataset(args, processed_root, "val", False)
    else:
        splits = _load_splits(args, processed_root)
        train_records = _extract_split(splits, "train")
        val_records = _extract_split(splits, "val")
        if train_records is None:
            train_records = _try_load_items(args, processed_root, splits, "train", train_manips)
        if val_records is None:
            val_records = _try_load_items(args, processed_root, splits, "val", val_manips)
        train_records = _ensure_frame_records(args, processed_root, "train", train_manips, train_records)
        val_records = _ensure_frame_records(args, processed_root, "val", val_manips, val_records)
        train_ds = _build_unified_dataset(args, train_records, "train", True, processed_root, train_manips, splits)
        val_ds = _build_unified_dataset(args, val_records, "val", False, processed_root, val_manips, splits)
        if getattr(train_ds, "sbi_mode", None) != args.sbi_mode or float(getattr(train_ds, "sbi_prob", -1.0)) != 0.0:
            raise RuntimeError(f"train dataset built with sbi_mode={getattr(train_ds, 'sbi_mode', None)} sbi_prob={getattr(train_ds, 'sbi_prob', None)}; expected sbi_mode={args.sbi_mode} sbi_prob=0.0")
    train_loader = _make_train_loader(train_ds, args, device)
    val_loader = _make_val_loader(val_ds, args, device)
    for ds_name, ds in (("train", train_ds), ("val", val_ds)):
        try:
            print(f"{ds_name} dataset size: {len(ds)}")
        except Exception:
            print(f"{ds_name} dataset size: unknown")
    model = _build_model(args, device)
    manifest = collect_run_manifest(args, model, splits, None if args.smoke_test else processed_root)
    split_hash = manifest["split_hash"]
    if not args.smoke_test and not args.allow_any_detector:
        pm = manifest.get("processed_manifest") or {}
        backend = (pm.get("metadata") or {}).get("detector_backend")
        if backend != "retinaface_pytorch":
            raise RuntimeError(f"protocol requires faces extracted with retinaface_pytorch, found {backend!r} in {pm.get('path')}; pass --allow_any_detector to override")
    print(f"model: {args.model} ablation: {args.ablation} total_params: {manifest['total_params']} trainable_params: {manifest['trainable_params']} backbone_pretrained: {manifest['backbone_pretrained']}")
    print(f"split source: {manifest['split_source']} split hash: {split_hash}")
    criterion = _make_criterion(args, device)
    optimizer = _build_stage1_optimizer(model, args)
    ema = ModelEMAV3(model, decay=0.999, only_trainable=False)
    grad_groups = _grad_group_modules(model)
    steps_per_epoch = _loader_steps(train_loader, train_ds, args.batch_size)
    warmup_steps = steps_per_epoch * max(int(args.warmup_epochs), 0)
    total_steps = steps_per_epoch * max(args.epochs, 1)
    history: Dict[str, Any] = {"manifest": manifest, "stage1": [], "stage2": [], "best": {}, "stage2_info": {}}
    start_epoch = 0
    global_step = 0
    best_monitor = -math.inf
    best_dice = -math.inf
    best_forensic = -math.inf
    best_stage_dice = -math.inf
    since_best = 0
    best_thresholds = None
    best_temperature = None
    if resume_path is not None:
        payload = _torch_load(resume_path)
        state = payload.get("model_state_dict")
        if state is not None:
            try:
                model.load_state_dict(state)
            except RuntimeError:
                model.load_state_dict(state, strict=False)
        ema_state = payload.get("ema_state_dict")
        if ema_state is not None:
            ema.load_state_dict(ema_state)
        opt_state = payload.get("optimizer_state_dict")
        if opt_state is not None:
            try:
                optimizer.load_state_dict(opt_state)
            except Exception as error:
                print(f"optimizer state not restored: {error}")
        start_epoch = int(payload.get("epoch", -1)) + 1
        global_step = max(start_epoch, 0) * steps_per_epoch
        best_monitor = _finite_or_neg_inf(payload.get("best_val_video_auc"))
        best_dice = _finite_or_neg_inf(payload.get("best_val_pix_dice"))
        best_forensic = _finite_or_neg_inf(payload.get("best_forensic_score"))
        best_cls_path = run_dir / "best_cls.pt"
        if best_cls_path.exists():
            best_payload = _torch_load(best_cls_path)
            best_thresholds = best_payload.get("val_thresholds")
            best_temperature = best_payload.get("val_temperature")
            del best_payload
        if (run_dir / "stage1_complete.json").exists():
            start_epoch = args.epochs
            print("stage 1 already complete for this run, resuming at stage 2")
        print(f"resumed from {resume_path} starting at epoch {start_epoch}")
        history_path = run_dir / "train_history.json"
        if history_path.exists():
            try:
                with open(history_path, "r", encoding="utf-8") as handle:
                    loaded = json.load(handle)
                if isinstance(loaded, dict):
                    history = loaded
                    history["manifest"] = manifest
                    if not isinstance(history.get("stage1"), list):
                        history["stage1"] = []
                    if not isinstance(history.get("stage2"), list):
                        history["stage2"] = []
            except Exception:
                history = {"manifest": manifest, "stage1": [], "stage2": [], "best": {}, "stage2_info": {}}
    allow_bce_fallback = args.model == "meso4"
    stage2_info: Dict[str, Any] = {"source_checkpoint": None, "skipped": None, "reason": None, "cls_auc_base": None, "drift_stop": False}
    try:
        for epoch in range(start_epoch, args.epochs):
            if epoch < 0:
                continue
            ccm_scale = min(1.0, (epoch + 1) / 3.0)
            stats = _train_one_epoch(epoch, 1, model, ema, train_loader, optimizer, criterion, device, args, ccm_scale, False, global_step, warmup_steps, total_steps, grad_groups, allow_bce_fallback, True)
            global_step = stats["global_step"]
            val = validate_epoch(model, ema, val_loader, device, args, epoch)
            telemetry = extract_intrinsic_telemetry(model)
            for gkey in ("backbone", "freq", "dfsc", "cls", "loc"):
                telemetry[f"grad_norm_{gkey}"] = stats["grad_norms"].get(gkey)
            telemetry["epoch_sec"] = stats["epoch_sec"]
            telemetry["samples_per_sec"] = stats["samples_per_sec"]
            telemetry["peak_vram_mib"] = stats["peak_vram_mib"]
            record = {
                "epoch": epoch,
                "stage": 1,
                "lr": stats["last_lr"],
                "train_loss": stats["loss_mean"],
                "train_samples": stats["samples"],
                "train_skipped_batches": stats["skipped_batches"],
                "train_nonfinite_batches": stats["nonfinite_batches"],
                "batch_composition": stats["batch_composition"],
                "ccm_scale": ccm_scale,
                "losses": stats["losses"],
                "telemetry": telemetry,
                "val": val,
            }
            history["stage1"].append(record)
            monitor = _first_float(val["video"].get("auc"), val["frame"].get("auc"))
            if monitor is not None and monitor > best_monitor:
                best_monitor = monitor
                since_best = 0
                best_thresholds = val["thresholds"]
                best_temperature = val["temperature"]
                _save_checkpoint(run_dir / "best_cls.pt", model, ema, optimizer, epoch, args, args.ablation, val["thresholds"], val["temperature"], best_monitor, split_hash, 1, best_dice, best_forensic, use_ema_weights=True)
            else:
                since_best += 1
            pix_dice = val["pix_dice"]
            if pix_dice is not None and pix_dice > best_dice:
                best_dice = pix_dice
                _save_checkpoint(run_dir / "best_loc.pt", model, ema, optimizer, epoch, args, args.ablation, val["thresholds"], val["temperature"], best_monitor, split_hash, 1, best_dice, best_forensic, use_ema_weights=True)
            forensic = val["forensic_score"]
            if forensic is not None and forensic > best_forensic:
                best_forensic = forensic
                _save_checkpoint(run_dir / "best_forensic.pt", model, ema, optimizer, epoch, args, args.ablation, val["thresholds"], val["temperature"], best_monitor, split_hash, 1, best_dice, best_forensic, use_ema_weights=True)
            _save_checkpoint(run_dir / "latest.pt", model, ema, optimizer, epoch, args, args.ablation, val["thresholds"], val["temperature"], best_monitor, split_hash, 1, best_dice, best_forensic)
            comp = stats["batch_composition"]
            print(f"[stage 1 epoch {epoch}] batch real/sbi/fake={_fmt(comp.get('real'), '.1f')}/{_fmt(comp.get('sbi'), '.1f')}/{_fmt(comp.get('fake'), '.1f')} nonfinite={stats['nonfinite_batches']}")
            print(f"[stage 1 epoch {epoch}] loss={_fmt(record['train_loss'])} val_video_auc={_fmt(monitor)} val_frame_auc={_fmt(val['frame'].get('auc'))} pix_dice={_fmt(pix_dice)} forensic={_fmt(forensic)} lr={_fmt(record['lr'], '.2e')} sec={_fmt(stats['epoch_sec'], '.1f')}")
            if (epoch + 1) >= args.min_epochs and since_best >= args.early_stop_patience:
                print(f"early stopping after epoch {epoch} (no val improvement for {since_best} epochs)")
                break
        if not (run_dir / "stage1_complete.json").exists():
            with open(run_dir / "stage1_complete.json", "w", encoding="utf-8") as handle:
                json.dump({"best_val_video_auc": _safe_float(best_monitor), "epochs_run": len(history["stage1"]), "finished_at": datetime.now().isoformat(timespec="seconds")}, handle, indent=2)
        head = getattr(model, "localization_head", None)
        if args.stage2_loc_epochs <= 0:
            stage2_info["skipped"] = True
            stage2_info["reason"] = "stage2_loc_epochs <= 0"
        elif head is None:
            stage2_info["skipped"] = True
            stage2_info["reason"] = f"model {args.model} has no localization_head"
        else:
            src = run_dir / "best_cls.pt"
            if not src.exists():
                src = run_dir / "latest.pt"
            if not src.exists():
                stage2_info["skipped"] = True
                stage2_info["reason"] = "no stage-1 checkpoint found"
            else:
                payload = _torch_load(src)
                state = payload.get("model_state_dict")
                if state is not None:
                    try:
                        model.load_state_dict(state)
                    except RuntimeError:
                        model.load_state_dict(state, strict=False)
                for param in model.parameters():
                    param.requires_grad_(False)
                for param in head.parameters():
                    param.requires_grad_(True)
                model.eval()
                head.train()
                model.zero_grad(set_to_none=True)
                ema2 = ModelEMAV3(model, decay=0.995, only_trainable=True)
                optimizer2 = _build_stage2_optimizer(model, args)
                cls_base = _safe_float(best_monitor)
                stage2_info["source_checkpoint"] = str(src)
                stage2_info["skipped"] = False
                stage2_info["cls_auc_base"] = cls_base
                print(f"stage 2: frozen backbone localization finetune from {src} for {args.stage2_loc_epochs} epochs")
                for ep in range(args.stage2_loc_epochs):
                    stats = _train_one_epoch(ep, 2, model, ema2, train_loader, optimizer2, criterion, device, args, 0.0, True, global_step, 0, 0, grad_groups, allow_bce_fallback, False)
                    val = validate_epoch(model, ema2, val_loader, device, args, ep)
                    model.eval()
                    head.train()
                    telemetry = extract_intrinsic_telemetry(model)
                    for gkey in ("backbone", "freq", "dfsc", "cls", "loc"):
                        telemetry[f"grad_norm_{gkey}"] = stats["grad_norms"].get(gkey)
                    telemetry["epoch_sec"] = stats["epoch_sec"]
                    telemetry["samples_per_sec"] = stats["samples_per_sec"]
                    telemetry["peak_vram_mib"] = stats["peak_vram_mib"]
                    monitor2 = _first_float(val["video"].get("auc"), val["frame"].get("auc"))
                    drift = None
                    if monitor2 is not None and cls_base is not None:
                        drift = monitor2 - cls_base
                    record = {
                        "epoch": ep,
                        "stage": 2,
                        "lr": stats["last_lr"],
                        "train_loss": stats["loss_mean"],
                        "train_samples": stats["samples"],
                        "train_skipped_batches": stats["skipped_batches"],
                        "losses": stats["losses"],
                        "telemetry": telemetry,
                        "val": val,
                        "cls_auc": monitor2,
                        "cls_auc_drift": drift,
                    }
                    history["stage2"].append(record)
                    pix_dice = val["pix_dice"]
                    if pix_dice is not None and pix_dice > best_stage_dice:
                        best_stage_dice = pix_dice
                        _save_checkpoint(run_dir / "best_staged.pt", model, ema2, optimizer2, ep, args, args.ablation, val["thresholds"], val["temperature"], best_monitor, split_hash, 2, best_stage_dice, best_forensic, use_ema_weights=True)
                        print(f"stage 2 best pix dice improved to {_fmt(best_stage_dice)}")
                    zero_drift_ok = drift is not None and abs(drift) <= _CLS_DRIFT_TOL
                    print(f"[stage 2 epoch {ep}] loc_loss={_fmt(stats['loss_mean'])} pix_dice={_fmt(pix_dice)} cls_auc={_fmt(monitor2)} drift={_fmt(drift, '+.5f')} zero_drift_check={'PASS' if zero_drift_ok else 'FAIL'}")
                    if drift is not None and abs(drift) > _CLS_DRIFT_TOL:
                        print(f"stage 2 stopped: classification AUC drift {_fmt(drift, '+.5f')} exceeds tolerance {_CLS_DRIFT_TOL}")
                        stage2_info["drift_stop"] = True
                        break
    finally:
        history["manifest"] = manifest
        history["stage2_info"] = stage2_info
        history["best"] = {
            "val_video_auc": _safe_float(best_monitor),
            "val_pix_dice": _safe_float(best_dice),
            "forensic_score": _safe_float(best_forensic),
            "best_staged_pix_dice": _safe_float(best_stage_dice),
            "val_thresholds": best_thresholds,
            "val_temperature": best_temperature,
        }
        history_path = run_dir / "train_history.json"
        with open(history_path, "w", encoding="utf-8") as handle:
            json.dump(history, handle, indent=2, default=str)
        csv_path = run_dir / "train_metrics.csv"
        _write_metrics_csv(csv_path, history.get("stage1", []) + history.get("stage2", []))
        print(f"saved {history_path}")
        print(f"saved {csv_path}")
        print(f"best val video auc: {_fmt(best_monitor)}")
        print(f"best val pix dice: {_fmt(best_dice)}")
        print(f"best forensic score: {_fmt(best_forensic)}")
        print(f"best staged pix dice: {_fmt(best_stage_dice)}")


if __name__ == "__main__":
    main()
