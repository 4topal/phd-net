import argparse
import inspect
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from sklearn.metrics import (
    average_precision_score,
    davies_bouldin_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.phasefreq_net import PHDNet
from src.mesonet import Meso4
from src_v3.config_v3 import (
    PROJECT_ROOT,
    PERTURBATION_PARAMS,
    CRF_SWEEP_LEVELS,
    FFPP_MANIPULATIONS,
    CLEAN_MASKED_MANIPULATIONS,
    ALL_MASKED_MANIPULATIONS,
    get_outputs_v3_root,
    get_processed_v3_root,
    get_ffpp_root,
    get_celebdf_root,
    get_dfdc_root,
    get_wilddeepfake_root,
    get_df40_root,
    get_dolos_root,
    load_official_ffpp_splits,
)
from src_v3.dataset_v3 import (
    DF40_METHOD_CATEGORIES,
    UnifiedForensicsDatasetV3,
    RealOnRealControlDatasetV3,
    SyntheticSmokeDatasetV3,
    load_ffpp_v3_items,
    load_faceshifter_v3_items,
    load_dfd_v3_items,
    load_celebdf_v3_items,
    load_dfdcp_items,
    load_dfdc_items,
    load_wilddeepfake_items,
    load_ffiw10k_items,
    load_df40_items,
    load_dolos_items,
)
from src_v3.metrics_v3 import (
    find_val_thresholds,
    fit_temperature_scaling,
    compute_binary_metrics,
    compute_video_metrics,
    compute_pixel_localization_metrics,
    compute_embedding_geometry,
    compute_cohens_d,
)

DEFAULT_PERTURB_VALUES = {
    "CS": [0.4, 0.3, 0.2, 0.1, 0.0],
    "CC": [0.85, 0.725, 0.6, 0.475, 0.35],
    "BW": [16, 32, 48, 64, 80],
    "GNC": [0.001, 0.002, 0.005, 0.01, 0.05],
    "GB": [7, 9, 13, 17, 21],
    "JPEG": [80, 65, 50, 35, 20],
    "VC": [30, 32, 35, 38, 40],
}

ALL_BENCHMARKS = [
    "ffpp_c23",
    "ffpp_c40",
    "faceshifter_c23",
    "faceshifter_c40",
    "dfd_c23",
    "dfd_c40",
    "dfd_maskguided_c23",
    "dfd_maskguided_c40",
    "celebdf_v2",
    "dfdcp",
    "dfdc",
    "wilddeepfake",
    "ffiw10k",
    "df40",
    "dolos",
    "real_on_real",
]

MASKED_BENCHMARKS = {
    "ffpp_c23",
    "ffpp_c40",
    "dfd_c23",
    "dfd_c40",
    "dfd_maskguided_c23",
    "dfd_maskguided_c40",
    "ffiw10k",
    "dolos",
    "real_on_real",
}

DF40_CATEGORY_KEYWORDS = {
    "FS": [
        "simswap",
        "blendshape",
        "faceshifter",
        "face_shifter",
        "mobileswap",
        "mobile_face",
        "mobileswap",
        "uniface",
        "hififace",
        "swap",
        "fs",
    ],
    "FR": [
        "reenact",
        "facevid",
        "face_vid",
        "liveportrait",
        "dinet",
        "pirender",
        "fsgan",
        "wav2lip",
        "fr",
    ],
    "EFS": [
        "stylegan",
        "synthesis",
        "efs",
        "pgan",
        "progan",
        "dalle",
        "glide",
        "diffusion",
        "sd",
        "gan",
    ],
    "FE": [
        "edit",
        "stargan",
        "attgan",
        "sc2",
        "faceapp",
        "fe",
    ],
}


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        if obj.ndim == 0:
            return _json_safe(obj.item())
        if obj.size <= 32:
            return _json_safe(obj.tolist())
        return None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, torch.Tensor):
        return _json_safe(obj.detach().cpu().numpy())
    return obj


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        val = float(x)
        if math.isnan(val) or math.isinf(val):
            return default
        return val
    except Exception:
        return default


def _safe_ratio(a: float, b: float, default: float = 0.0) -> float:
    if b == 0 or math.isnan(b):
        return default
    return float(a / b)


def _to_np(x: Any) -> Any:
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, (np.generic,)):
        return np.asarray(x)
    if isinstance(x, (list, tuple, float, int, bool)):
        try:
            return np.asarray(x)
        except Exception:
            return x
    return x


def _get_any(mapping: Any, keys: Sequence[str], default: Any = None) -> Any:
    if not isinstance(mapping, dict):
        return default
    lowered = {str(k).lower(): k for k in mapping.keys()}
    for key in keys:
        if key in mapping:
            return mapping[key]
        lk = key.lower()
        if lk in lowered:
            return mapping[lowered[lk]]
    return default


def _collate_values(vals: List[Any]) -> Any:
    if len(vals) == 0:
        return vals
    if all(v is None for v in vals):
        return vals
    if all(isinstance(v, torch.Tensor) for v in vals):
        try:
            return torch.stack(vals, dim=0)
        except Exception:
            return vals
    if all(isinstance(v, np.ndarray) for v in vals):
        try:
            return torch.from_numpy(np.stack(vals, axis=0))
        except Exception:
            return vals
    if all(isinstance(v, dict) for v in vals):
        keys = set()
        for v in vals:
            keys.update(v.keys())
        out = {}
        for k in keys:
            out[k] = _collate_values([v.get(k) for v in vals])
        return out
    if all(isinstance(v, (bool, int, float, np.integer, np.floating, np.bool_)) for v in vals):
        try:
            return torch.tensor(vals)
        except Exception:
            return vals
    if all(isinstance(v, str) for v in vals):
        return list(vals)
    return list(vals)


def _collate_batch(batch: List[Any]) -> Any:
    if len(batch) == 0:
        return batch
    if isinstance(batch[0], dict):
        keys = set()
        for b in batch:
            keys.update(b.keys())
        return {k: _collate_values([b.get(k) for b in batch]) for k in keys}
    if isinstance(batch[0], (tuple, list)):
        length = len(batch[0])
        return tuple(_collate_values([b[i] for b in batch]) for i in range(length))
    return _collate_values(batch)


def _extract_images(batch: Any) -> torch.Tensor:
    keys = [
        "image",
        "images",
        "img",
        "imgs",
        "rgb",
        "x",
        "input",
        "inputs",
        "pixel_values",
        "frame",
        "face",
    ]
    val = None
    if isinstance(batch, torch.Tensor):
        val = batch
    elif isinstance(batch, dict):
        val = _get_any(batch, keys)
        if val is None:
            nested = _get_any(batch, ["sample", "data", "batch"])
            if isinstance(nested, dict):
                val = _get_any(nested, keys)
    elif isinstance(batch, (tuple, list)) and len(batch) > 0:
        val = batch[0]
    if val is None:
        raise ValueError("Unable to locate image tensor in batch")
    if isinstance(val, torch.Tensor):
        images = val
    elif isinstance(val, np.ndarray):
        images = torch.from_numpy(val)
    elif isinstance(val, (list, tuple)):
        images = torch.stack([torch.as_tensor(v) for v in val], dim=0)
    else:
        images = torch.as_tensor(val)
    if images.ndim == 2:
        images = images.unsqueeze(0).unsqueeze(0)
    if images.ndim == 3:
        if images.shape[0] in (1, 3):
            images = images.unsqueeze(0)
        else:
            images = images.unsqueeze(0)
    if images.ndim == 4:
        if images.shape[1] not in (1, 3):
            if images.shape[-1] in (1, 3):
                if images.shape[-1] == 3:
                    images = images.permute(0, 3, 1, 2)
                else:
                    images = images.permute(0, 3, 1, 2)
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)
    if images.dtype == torch.uint8:
        images = images.float() / 255.0
    elif not torch.is_floating_point(images):
        images = images.float()
        if float(images.max().item()) > 1.5:
            images = images / 255.0
    else:
        try:
            if float(images.max().item()) > 1.5 and float(images.min().item()) >= 0.0:
                images = images / 255.0
        except Exception:
            pass
    return images


def _batch_field(
    batch: Any,
    keys: Sequence[str],
    n: int,
    fallback: Optional[Sequence[Any]] = None,
    allow_nested: bool = True,
) -> List[Any]:
    val = None
    if isinstance(batch, dict):
        val = _get_any(batch, keys)
        if val is None and allow_nested:
            for nk in ["meta", "metadata", "info", "sample_meta"]:
                nested = _get_any(batch, [nk])
                if isinstance(nested, dict):
                    val = _get_any(nested, keys)
                    if val is not None:
                        break
        if val is None and allow_nested:
            nested = _get_any(batch, ["sample", "data"])
            if isinstance(nested, dict):
                val = _get_any(nested, keys)
    elif isinstance(batch, (tuple, list)) and len(batch) > 0:
        if isinstance(batch[0], dict):
            vals = []
            for b in batch:
                v = _get_any(b, keys)
                if v is None:
                    meta = _get_any(b, ["meta", "metadata", "info"])
                    if isinstance(meta, dict):
                        v = _get_any(meta, keys)
                vals.append(v)
            if any(v is not None for v in vals):
                return [fallback[i] if (vals[i] is None and fallback is not None) else vals[i] for i in range(min(n, len(vals)))]
    if val is None:
        if fallback is not None:
            fb = list(fallback)
            if len(fb) < n:
                fb.extend([fb[-1] if len(fb) > 0 else None] * (n - len(fb)))
            return fb[:n]
        return [None] * n
    if isinstance(val, torch.Tensor):
        arr = val.detach().cpu().numpy()
        if arr.ndim == 0:
            return [arr.item()] * n
        if arr.shape[0] == n:
            return [arr[i] for i in range(n)]
        flat = arr.reshape(-1)
        if flat.size == n:
            return [flat[i] for i in range(n)]
        return [flat[0].item() if flat.size > 0 else None] * n
    if isinstance(val, np.ndarray):
        if val.ndim == 0:
            return [val.item()] * n
        if val.shape[0] == n:
            return [val[i] for i in range(n)]
        flat = val.reshape(-1)
        if flat.size == n:
            return [flat[i] for i in range(n)]
        return [flat[0].item() if flat.size > 0 else None] * n
    if isinstance(val, (list, tuple)):
        vals = list(val)
        if len(vals) == n:
            return vals
        if len(vals) == 1 and n > 1:
            return vals * n
        if len(vals) < n:
            vals.extend([vals[-1] if vals else None] * (n - len(vals)))
        return vals[:n]
    return [val] * n


def _unpack_model_output(out: Any) -> Dict[str, Any]:
    result = {
        "logits": None,
        "probs": None,
        "her_global": None,
        "z_ccm": None,
        "neck": None,
        "pred_mask": None,
        "pred_mask_is_logit": False,
    }
    if isinstance(out, dict):
        logits = _get_any(out, ["logits", "logit", "cls_logits", "class_logits", "classification", "main_logits", "head_logits", "output", "out"])
        probs = _get_any(out, ["probs", "prob", "probabilities", "pred_prob", "pred_probs", "y_prob", "fake_prob"])
        her = _get_any(out, ["her_global", "her", "her_score", "her_logits", "her_values", "her_val"])
        z_ccm = _get_any(out, ["z_ccm", "ccm", "z_ccm_emb", "ccm_embedding", "z_ccm_feature", "zccm"])
        neck = _get_any(out, ["neck", "shared_neck", "neck_feature", "neck_embedding"])
        mask = None
        mask_key = None
        for mk in ["pred_mask_probs", "pred_mask", "mask_probs", "mask_prob", "pred_masks", "pred_masks_probs", "pred_mask_logits", "mask_logits", "seg_logits", "mask", "segmentation"]:
            mv = _get_any(out, [mk])
            if mv is not None:
                mask = mv
                mask_key = mk.lower()
                break
        if logits is not None:
            result["logits"] = _to_np(logits)
        if probs is not None:
            result["probs"] = _to_np(probs)
        if her is not None:
            result["her_global"] = _to_np(her)
        if z_ccm is not None:
            result["z_ccm"] = _to_np(z_ccm)
        if neck is not None:
            result["neck"] = _to_np(neck)
        if mask is not None:
            result["pred_mask"] = _to_np(mask)
            result["pred_mask_is_logit"] = ("logit" in str(mask_key))
        return result
    if isinstance(out, (tuple, list)):
        tensors = []
        for item in out:
            if isinstance(item, (torch.Tensor, np.ndarray)):
                tensors.append(_to_np(item))
            elif isinstance(item, dict):
                sub = _unpack_model_output(item)
                for k, v in sub.items():
                    if k == "pred_mask_is_logit":
                        result[k] = result[k] or bool(v)
                    elif result.get(k) is None and v is not None:
                        result[k] = v
            elif isinstance(item, (tuple, list)):
                sub = _unpack_model_output(item)
                for k, v in sub.items():
                    if k == "pred_mask_is_logit":
                        result[k] = result[k] or bool(v)
                    elif result.get(k) is None and v is not None:
                        result[k] = v
        if result["logits"] is None and tensors:
            logits_idx = None
            for i, t in enumerate(tensors):
                arr = np.asarray(t)
                if arr.ndim <= 2 and (arr.ndim == 1 or arr.shape[-1] in (1, 2)):
                    logits_idx = i
                    break
            if logits_idx is None:
                for i, t in enumerate(tensors):
                    arr = np.asarray(t)
                    if arr.ndim >= 1 and arr.shape[0] > 0:
                        logits_idx = i
                        break
            if logits_idx is not None:
                result["logits"] = tensors[logits_idx]
            for i, t in enumerate(tensors):
                if i == logits_idx:
                    continue
                arr = np.asarray(t)
                if arr.ndim >= 3 and result["pred_mask"] is None:
                    result["pred_mask"] = t
                    result["pred_mask_is_logit"] = True
                elif arr.ndim == 2 and arr.shape[-1] == 128 and result["z_ccm"] is None:
                    result["z_ccm"] = t
                elif arr.ndim == 2 and arr.shape[-1] == 256 and result["neck"] is None:
                    result["neck"] = t
                elif arr.ndim == 2 and arr.shape[-1] in (1, 2) and result["her_global"] is None:
                    result["her_global"] = t
        return result
    if isinstance(out, (torch.Tensor, np.ndarray)):
        result["logits"] = _to_np(out)
    return result


def _binary_logits(raw: Any, probs_raw: Any, batch_size: int) -> np.ndarray:
    arr = None
    if raw is not None:
        arr = np.asarray(_to_np(raw), dtype=np.float32)
    if arr is None:
        parr = np.asarray(_to_np(probs_raw), dtype=np.float32)
        parr = np.clip(parr, 1e-6, 1.0 - 1e-6)
        parr = _squeeze_binary_array(parr, batch_size)
        return np.log(parr / (1.0 - parr)).astype(np.float32)
    arr = np.asarray(arr)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim >= 2:
        if arr.shape[1] == 2:
            arr = arr[:, 1] - arr[:, 0]
        elif arr.shape[-1] == 2 and arr.shape[0] != 2:
            arr = arr[..., 1] - arr[..., 0]
        else:
            arr = arr.reshape(arr.shape[0], -1)
            if arr.shape[1] >= 2:
                arr = arr[:, 1] - arr[:, 0]
            else:
                arr = arr[:, 0]
    arr = arr.reshape(-1)
    if arr.size != batch_size and arr.size == 1 and batch_size > 1:
        arr = np.repeat(arr, batch_size)
    return arr.astype(np.float32)


def _squeeze_binary_array(arr: np.ndarray, batch_size: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim >= 2:
        if arr.shape[1] == 2:
            arr = arr[:, 1]
        elif arr.shape[-1] == 2 and arr.shape[0] != 2:
            arr = arr[..., 1]
        else:
            arr = arr.reshape(arr.shape[0], -1)[:, 0]
    arr = arr.reshape(-1)
    if arr.size != batch_size and arr.size == 1 and batch_size > 1:
        arr = np.repeat(arr, batch_size)
    return arr


def _split_pred_masks(raw: Any, is_logit: bool, batch_size: int) -> Optional[np.ndarray]:
    if raw is None:
        return None
    arr = np.asarray(_to_np(raw), dtype=np.float32)
    if arr.size == 0:
        return None
    was_two_channel = False
    if arr.ndim == 4:
        if arr.shape[1] == 2:
            mx = np.max(arr, axis=1, keepdims=True)
            ex = np.exp(arr - mx)
            sm = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-8)
            arr = sm[:, 1]
            was_two_channel = True
        elif arr.shape[1] == 1:
            arr = arr[:, 0]
        else:
            arr = arr.mean(axis=1)
    elif arr.ndim == 3:
        if arr.shape[0] == batch_size:
            pass
        elif arr.shape[0] == 1 and batch_size == 1:
            pass
        elif arr.shape[0] == 2 and arr.shape[-1] != 2:
            mx = np.max(arr, axis=0, keepdims=True)
            ex = np.exp(arr - mx)
            sm = ex / np.maximum(ex.sum(axis=0, keepdims=True), 1e-8)
            arr = sm[1]
            arr = arr[None, :, :]
            was_two_channel = True
        elif arr.shape[0] == 1:
            arr = np.repeat(arr, batch_size, axis=0)
    elif arr.ndim == 2:
        if batch_size == 1:
            arr = arr[None, :, :]
        elif arr.shape[0] == batch_size:
            arr = arr[:, None, :]
    elif arr.ndim == 5:
        arr = arr[:, 0, 0]
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim == 2:
        if batch_size == 1:
            arr = arr[None, :, :]
        elif arr.shape[0] == batch_size:
            arr = arr[:, None, :]
    if arr.ndim != 3:
        return None
    if arr.shape[0] != batch_size and arr.shape[0] == 1:
        arr = np.repeat(arr, batch_size, axis=0)
    if batch_size == 1 and arr.shape[0] == 1:
        pass
    if not was_two_channel and (is_logit or float(arr.min()) < -1e-4 or float(arr.max()) > 1.0001):
        arr = 1.0 / (1.0 + np.exp(-np.clip(arr, -60.0, 60.0)))
    else:
        arr = np.clip(arr, 0.0, 1.0)
    if arr.shape[0] != batch_size and arr.shape[0] == 1:
        arr = np.repeat(arr, batch_size, axis=0)
    return arr.astype(np.float32)


def _normalize_target_masks(raw: Any, batch_size: int) -> Optional[np.ndarray]:
    if raw is None:
        return None
    arr = np.asarray(_to_np(raw), dtype=np.float32)
    if arr.size == 0:
        return None
    if arr.ndim == 4:
        if arr.shape[1] == 1:
            arr = arr[:, 0]
        else:
            arr = arr.max(axis=1) if arr.shape[1] == 2 else arr.mean(axis=1)
    elif arr.ndim == 2:
        if batch_size == 1:
            arr = arr[None, :, :]
        elif arr.shape[0] == batch_size:
            arr = arr[:, None, :]
    if arr.ndim != 3:
        return None
    if arr.shape[0] != batch_size and arr.shape[0] == 1:
        arr = np.repeat(arr, batch_size, axis=0)
    if float(arr.max()) > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    return arr.astype(np.float32)


def _extract_mask_batch(batch: Any) -> Any:
    keys = ["mask", "target_mask", "gt_mask", "mask_gt", "label_mask", "pixel_mask", "masks"]
    val = None
    if isinstance(batch, dict):
        val = _get_any(batch, keys)
        if val is None:
            for nk in ["meta", "metadata", "labels"]:
                nested = _get_any(batch, [nk])
                if isinstance(nested, dict):
                    val = _get_any(nested, keys)
                    if val is not None:
                        break
    elif isinstance(batch, (tuple, list)):
        for x in batch:
            if isinstance(x, dict):
                val = _get_any(x, keys)
                if val is not None:
                    break
    return val


def _to_batch_her(raw: Any, batch_size: int) -> Optional[np.ndarray]:
    if raw is None:
        return None
    arr = np.asarray(_to_np(raw), dtype=np.float32)
    if arr.size == 0:
        return None
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim >= 3:
        arr = arr.reshape(arr.shape[0], -1)
    if arr.ndim == 2:
        if arr.shape[1] == 2:
            arr = arr[:, 1] - arr[:, 0]
        else:
            arr = arr[:, 0]
    arr = arr.reshape(-1)
    if arr.size != batch_size and arr.size == 1 and batch_size > 1:
        arr = np.repeat(arr, batch_size)
    return arr.astype(np.float32)


def _hook_matrix(out: Any, target_dim: Optional[int] = None) -> Optional[np.ndarray]:
    val = out
    if isinstance(val, (tuple, list)):
        chosen = None
        for x in val:
            if isinstance(x, (torch.Tensor, np.ndarray)):
                arr = np.asarray(_to_np(x))
                if arr.ndim >= 2:
                    chosen = x
                    break
        if chosen is None and len(val) > 0:
            chosen = val[0]
        val = chosen
    elif isinstance(val, dict):
        val = _get_any(val, ["out", "output", "features", "feat", "embedding", "z_ccm", "neck", "x"])
        if val is None:
            for v in out.values():
                if isinstance(v, (torch.Tensor, np.ndarray)):
                    val = v
                    break
    if val is None:
        return None
    if isinstance(val, torch.Tensor):
        arr = val.detach().cpu().numpy()
    elif isinstance(val, np.ndarray):
        arr = val
    else:
        try:
            arr = np.asarray(val)
        except Exception:
            return None
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim == 0:
        arr = arr.reshape(1, 1)
    if arr.ndim >= 3:
        if target_dim is not None and arr.shape[-1] == target_dim and arr.shape[1] != target_dim:
            axes = tuple(range(1, arr.ndim - 1))
            arr = arr.mean(axis=axes)
        else:
            axes = tuple(range(2, arr.ndim))
            arr = arr.mean(axis=axes)
    if arr.ndim == 2 and target_dim is not None and arr.shape[1] != target_dim:
        if arr.shape[0] == 1 and arr.size % target_dim == 0:
            arr = arr.reshape(-1, target_dim)
        elif arr.size % target_dim == 0 and arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
    if arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return np.asarray(arr, dtype=np.float32)


def _hook_vector(out: Any) -> Optional[np.ndarray]:
    mat = _hook_matrix(out, target_dim=None)
    if mat is None:
        return None
    if mat.ndim == 2:
        if mat.shape[1] == 2:
            return (mat[:, 1] - mat[:, 0]).astype(np.float32)
        return mat[:, 0].astype(np.float32)
    return mat.reshape(-1).astype(np.float32)


def _find_submodule(model: nn.Module, candidates: Sequence[str]) -> Tuple[Optional[str], Optional[nn.Module]]:
    named = dict(model.named_modules())
    lowered = {str(k).lower(): k for k in named.keys()}
    for cand in candidates:
        if cand in named:
            return cand, named[cand]
        lc = cand.lower()
        if lc in lowered:
            k = lowered[lc]
            return k, named[k]
    for cand in candidates:
        lc = cand.lower()
        for lk, orig in lowered.items():
            leaf = lk.split(".")[-1]
            if leaf == lc or lk.endswith("." + lc):
                return orig, named[orig]
    for cand in candidates:
        lc = cand.lower()
        for lk, orig in lowered.items():
            if lc in lk and lc != "":
                return orig, named[orig]
    return None, None


def _extract_state_dict(ckpt: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(ckpt, dict):
        return None
    for key in ["model_state_dict", "state_dict", "model", "net", "weights", "params", "model_weights"]:
        val = _get_any(ckpt, [key])
        if isinstance(val, dict) and len(val) > 0:
            return val
    tensor_values = [v for v in ckpt.values() if isinstance(v, (torch.Tensor,))]
    if len(tensor_values) == len(ckpt) and len(tensor_values) > 0:
        return ckpt
    return None


def _instantiate_model(cls: Any, stored_args: Dict[str, Any], override_ablation: Optional[str]) -> nn.Module:
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    valid = {
        name
        for name, p in params.items()
        if name != "self" and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    bad_keys = {
        "device",
        "batch_size",
        "num_workers",
        "lr",
        "learning_rate",
        "epochs",
        "output_dir",
        "checkpoint",
        "resume",
        "data_root",
        "processed_root",
        "seed",
        "amp",
        "optimizer",
        "scheduler",
        "weight_decay",
        "log_dir",
        "val_compression",
        "benchmarks",
        "run_perturbations",
        "run_crf",
        "smoke_test",
        "save_embeddings",
        "max_samples",
        "max_embeddings",
        "save_raw_predictions",
        "perturbation_max_samples",
    }
    kwargs = {}
    for k, v in (stored_args or {}).items():
        if k in valid:
            kwargs[k] = v
        elif has_var_kw and k not in bad_keys:
            kwargs[k] = v
    if "ablation_mode" in valid:
        if override_ablation:
            kwargs["ablation_mode"] = override_ablation
        elif "ablation_mode" not in kwargs:
            kwargs["ablation_mode"] = "full"
    try:
        return cls(**kwargs)
    except Exception:
        kwargs2 = {k: v for k, v in kwargs.items() if k in valid}
        if "ablation_mode" in valid:
            kwargs2["ablation_mode"] = override_ablation or kwargs2.get("ablation_mode", "full")
        try:
            return cls(**kwargs2)
        except Exception:
            try:
                return cls()
            except Exception:
                if "ablation_mode" in valid:
                    return cls(ablation_mode=override_ablation or "full")
                raise


def load_model_v3(model_name: str, ablation_mode: str, checkpoint_path: str, device: Any) -> Tuple[nn.Module, Dict[str, Any]]:
    stored_args: Dict[str, Any] = {}
    state_dict = None
    ckpt_loaded = False
    ckpt = None
    if checkpoint_path:
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(str(path))
        try:
            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(str(path), map_location="cpu")
        ckpt_loaded = True
        if isinstance(ckpt, dict):
            for key in ["args", "hparams", "hyperparameters", "config", "model_args", "model_config", "kwargs"]:
                val = _get_any(ckpt, [key])
                if val is not None:
                    if isinstance(val, argparse.Namespace):
                        stored_args = vars(val).copy()
                    elif isinstance(val, dict):
                        stored_args = dict(val)
                    break
            state_dict = _extract_state_dict(ckpt)
    name_norm = str(model_name).lower().replace("_", "").replace("-", "")
    is_meso = "meso" in name_norm
    cls = Meso4 if is_meso else PHDNet
    model = _instantiate_model(cls, stored_args, ablation_mode)
    loaded_keys = 0
    missing_keys: List[str] = []
    unexpected_keys: List[str] = []
    if state_dict is not None:
        cleaned = {}
        for k, v in state_dict.items():
            nk = str(k)
            if nk.startswith("module."):
                nk = nk[7:]
            cleaned[nk] = v
        own = model.state_dict()
        if len(own) > 0 and all(k.startswith("model.") for k in cleaned.keys()) and not any(k.startswith("model.") for k in own.keys()):
            cleaned = {k[6:]: v for k, v in cleaned.items()}
        try:
            report = model.load_state_dict(cleaned, strict=False)
            missing_keys = list(getattr(report, "missing_keys", []))
            unexpected_keys = list(getattr(report, "unexpected_keys", []))
        except Exception:
            compatible = {k: v for k, v in cleaned.items() if k in own and tuple(v.shape) == tuple(own[k].shape)}
            report = model.load_state_dict(compatible, strict=False)
            missing_keys = list(getattr(report, "missing_keys", []))
            unexpected_keys = list(getattr(report, "unexpected_keys", []))
        loaded_keys = max(0, len(own) - len(missing_keys))
    try:
        model.to(device)
    except Exception:
        pass
    model.eval()
    info = {
        "model_name": str(model_name),
        "model_class": cls.__name__,
        "ablation_mode": ablation_mode,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else "",
        "checkpoint_loaded": ckpt_loaded,
        "state_dict_loaded": state_dict is not None,
        "loaded_keys": int(loaded_keys),
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "stored_args": _json_safe({k: v for k, v in stored_args.items() if isinstance(v, (int, float, str, bool, list, tuple, dict))}),
    }
    return model, info


def _perturb_values(ptype: str) -> List[float]:
    key = str(ptype).upper()
    val = None
    if isinstance(PERTURBATION_PARAMS, dict):
        for k, v in PERTURBATION_PARAMS.items():
            if str(k).upper() == key:
                val = v
                break
    if val is None:
        return list(DEFAULT_PERTURB_VALUES.get(key, [0]))
    if isinstance(val, dict):
        for kk in ["values", "params", "levels", "value"]:
            if kk in val:
                val = val[kk]
                break
        else:
            vals = []
            for i in range(5):
                if i in val:
                    vals.append(val[i])
                elif str(i) in val:
                    vals.append(val[str(i)])
            if vals:
                return list(vals)
            return [v for v in val.values() if isinstance(v, (int, float, np.integer, np.floating))]
    if isinstance(val, np.ndarray):
        return val.tolist()
    if isinstance(val, (list, tuple)):
        return list(val)
    return [val]


def _rng_for_image(arr: np.ndarray, ptype: str, level_idx: int) -> np.random.Generator:
    u8 = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    seed_a = zlib.crc32(np.ascontiguousarray(u8).tobytes())
    seed_b = zlib.crc32((str(ptype) + str(level_idx)).encode("utf-8"))
    seed = int((seed_a ^ seed_b) & 0xFFFFFFFF)
    return np.random.default_rng(seed)


def apply_perturbation_rgb(rgb_np: np.ndarray, ptype: str, level_idx: int) -> np.ndarray:
    if rgb_np is None:
        return rgb_np
    original = np.asarray(rgb_np)
    original_dtype = original.dtype
    ptype_u = str(ptype).upper()
    vals = _perturb_values(ptype_u)
    if len(vals) == 0:
        vals = list(DEFAULT_PERTURB_VALUES.get(ptype_u, [0]))
    idx = max(0, min(int(level_idx), len(vals) - 1))
    param = vals[idx]
    arr = original.astype(np.float32)
    if original_dtype == np.uint8 or (arr.size > 0 and float(arr.max()) > 1.5):
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    if ptype_u == "CS":
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1] * float(param), 0.0, 1.0)
        arr = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    elif ptype_u == "CC":
        factor = float(param)
        mean_val = float(arr.mean())
        arr = (arr - mean_val) * factor + mean_val
    elif ptype_u == "BW":
        h, w = arr.shape[0], arr.shape[1]
        count = int(round(float(param)))
        block = min(16, h, w)
        rng = _rng_for_image(arr, ptype_u, idx)
        if arr.ndim == 3:
            mean_color = arr.reshape(-1, arr.shape[-1]).mean(axis=0)
        else:
            mean_color = float(arr.mean())
        for _ in range(max(0, count)):
            if block <= 0 or h < block or w < block:
                break
            y0 = int(rng.integers(0, h - block + 1))
            x0 = int(rng.integers(0, w - block + 1))
            arr[y0 : y0 + block, x0 : x0 + block] = mean_color
    elif ptype_u == "GNC":
        variance = max(0.0, float(param))
        std = math.sqrt(variance)
        rng = _rng_for_image(arr, ptype_u, idx)
        noise = rng.normal(0.0, std, size=arr.shape).astype(np.float32)
        arr = arr + noise
    elif ptype_u == "GB":
        k = int(round(float(param)))
        if k % 2 == 0:
            k += 1
        k = max(1, k)
        arr = cv2.GaussianBlur(arr, (k, k), 0)
    elif ptype_u == "JPEG":
        quality = int(round(float(param)))
        quality = max(1, min(100, quality))
        u8 = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", u8, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                arr = dec.astype(np.float32) / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    if original_dtype == np.uint8:
        return (arr * 255.0).round().clip(0, 255).astype(np.uint8)
    if np.issubdtype(original_dtype, np.integer):
        return (arr * 255.0).round().clip(0, 255).astype(original_dtype)
    if original_dtype == np.float64:
        return arr.astype(np.float64)
    return arr.astype(np.float32)


def _cap_indices(n: int, max_n: int) -> np.ndarray:
    if n <= 0:
        return np.empty((0,), dtype=np.int64)
    if max_n is None or max_n <= 0 or n <= max_n:
        return np.arange(n, dtype=np.int64)
    idx = np.linspace(0, n - 1, int(max_n)).round().astype(np.int64)
    return np.unique(idx)


def _stack_or_list(values: List[Any], dtype: Any = np.float32) -> Any:
    if len(values) == 0:
        return np.empty((0, 0, 0), dtype=dtype)
    arrays = [np.asarray(v, dtype=dtype) for v in values]
    try:
        return np.stack(arrays, axis=0)
    except Exception:
        return arrays


def _video_key(manipulation: str, compression: str, video_id: str) -> str:
    # Loaders that already namespace ids (DFDC "DFDC_Fake/<id>", DF40 "<method>/<id>") are kept.
    if manipulation and video_id.startswith(manipulation + "/"):
        return video_id
    prefix = "/".join(part for part in (manipulation, compression) if part)
    return prefix + "/" + video_id if prefix else video_id


def run_inference_on_dataset(
    model: nn.Module,
    dataset: Dataset,
    device: Any,
    is_phdnet: bool = True,
    batch_size: int = 64,
    num_workers: int = 4,
    collect_masks: bool = False,
    collect_embeddings: bool = False,
    max_embeddings: int = 4000,
) -> Dict[str, Any]:
    model.eval()
    logits_list: List[float] = []
    probs_list: List[float] = []
    labels_list: List[int] = []
    video_ids: List[str] = []
    raw_video_ids: List[str] = []
    frame_indices: List[int] = []
    face_idxs: List[int] = []
    manipulations_all: List[str] = []
    compressions_all: List[str] = []
    rgb_paths: List[str] = []
    her_list: List[float] = []
    z_list: List[np.ndarray] = []
    z_labels: List[int] = []
    z_manips: List[str] = []
    neck_list: List[np.ndarray] = []
    pred_masks_list: List[np.ndarray] = []
    target_masks_list: List[np.ndarray] = []
    mask_is_fake: List[bool] = []
    mask_manips: List[str] = []
    mask_indices: List[int] = []
    hook_store: Dict[str, Any] = {}
    hooks: List[Any] = []
    neck_name = None
    z_name = None
    her_name = None
    try:
        if collect_embeddings:
            neck_name, neck_mod = _find_submodule(model, ["shared_neck", "neck", "feature_neck"])
            if neck_mod is not None:
                hooks.append(neck_mod.register_forward_hook(lambda m, i, o, k="neck": hook_store.__setitem__(k, o)))
            z_name, z_mod = _find_submodule(model, ["z_ccm", "z_ccm_head", "z_ccm_proj", "ccm_head", "ccm_proj", "zccm", "ccm"])
            if z_mod is not None:
                hooks.append(z_mod.register_forward_hook(lambda m, i, o, k="z_ccm": hook_store.__setitem__(k, o)))
        if is_phdnet:
            her_name, her_mod = _find_submodule(model, ["her_global", "her_head", "her"])
            if her_mod is not None:
                hooks.append(her_mod.register_forward_hook(lambda m, i, o, k="her": hook_store.__setitem__(k, o)))
        loader = DataLoader(
            dataset,
            batch_size=int(batch_size),
            shuffle=False,
            num_workers=int(num_workers),
            pin_memory=torch.cuda.is_available(),
            collate_fn=_collate_batch,
        )
        global_offset = 0
        with torch.inference_mode():
            for batch in tqdm(loader, desc="inference", leave=False):
                images = _extract_images(batch)
                n = int(images.shape[0])
                images = images.to(device)
                hook_store.clear()
                out = model(images)
                unpacked = _unpack_model_output(out)
                raw_logits = unpacked.get("logits")
                raw_probs = unpacked.get("probs")
                batch_logits = _binary_logits(raw_logits, raw_probs, n)
                if raw_probs is not None:
                    batch_probs = _squeeze_binary_array(np.asarray(_to_np(raw_probs), dtype=np.float32), n)
                    batch_probs = np.clip(batch_probs, 0.0, 1.0)
                else:
                    batch_probs = 1.0 / (1.0 + np.exp(-np.clip(batch_logits, -60.0, 60.0)))
                her_raw = unpacked.get("her_global")
                if her_raw is None and is_phdnet and hook_store.get("her") is not None:
                    her_raw = hook_store.get("her")
                batch_her = _to_batch_her(her_raw, n) if is_phdnet else None
                labels_raw = _batch_field(batch, ["label", "labels", "y", "target", "is_fake", "fake"], n)
                video_raw = _batch_field(batch, ["video_id", "video", "video_name", "vid", "seq_id", "sequence_id", "clip_id"], n)
                frame_raw = _batch_field(batch, ["frame_idx", "frame_index", "frame_id", "frame_no", "frame", "idx"], n)
                face_raw = _batch_field(batch, ["face_idx", "face_id", "face_index", "face"], n)
                manip_raw = _batch_field(batch, ["manipulation", "manip", "method", "fake_method", "generator", "attack", "category"], n)
                comp_raw = _batch_field(batch, ["compression", "comp", "codec", "quality"], n)
                path_raw = _batch_field(batch, ["rgb_path", "image_path", "img_path", "path", "file_path", "rgb_file", "frame_path", "video_path"], n)
                batch_labels: List[int] = []
                for i in range(n):
                    try:
                        lab = int(round(float(labels_raw[i])))
                    except Exception:
                        lab = 0
                    batch_labels.append(lab)
                    labels_list.append(lab)
                    gidx = global_offset + i
                    logit_v = float(batch_logits[i]) if i < batch_logits.size else 0.0
                    prob_v = float(batch_probs[i]) if i < batch_probs.size else 0.0
                    logits_list.append(logit_v)
                    probs_list.append(prob_v)
                    path_v = "" if path_raw[i] is None else str(path_raw[i])
                    vid = video_raw[i]
                    if vid is None or str(vid) == "":
                        vid = path_v if path_v else "sample_" + str(gidx)
                    raw_video_ids.append(str(vid))
                    rgb_paths.append(path_v)
                    fr = frame_raw[i]
                    if fr is None or str(fr) == "":
                        fr_i = gidx
                    else:
                        try:
                            fr_i = int(float(fr))
                        except Exception:
                            fr_i = gidx
                    frame_indices.append(fr_i)
                    fc = face_raw[i]
                    if fc is None or str(fc) == "":
                        fc_i = 0
                    else:
                        try:
                            fc_i = int(float(fc))
                        except Exception:
                            fc_i = 0
                    face_idxs.append(fc_i)
                    ma = manip_raw[i]
                    ma_s = "" if ma is None else str(ma)
                    manipulations_all.append(ma_s)
                    co = comp_raw[i]
                    co_s = "" if co is None else str(co)
                    compressions_all.append(co_s)
                    # FF++ reuses one source-pair id ("000_003") for DF, F2F, FS and NT, so the
                    # video key must include manipulation and compression or video-level
                    # aggregation averages four different videos together.
                    video_ids.append(_video_key(ma_s, co_s, str(vid)))
                    if is_phdnet:
                        if batch_her is not None and i < batch_her.size:
                            her_list.append(float(batch_her[i]))
                        else:
                            her_list.append(float("nan"))
                if collect_embeddings:
                    z_raw = unpacked.get("z_ccm")
                    if z_raw is None:
                        z_raw = hook_store.get("z_ccm")
                    z_mat = _hook_matrix(z_raw, target_dim=128) if z_raw is not None else None
                    if z_mat is not None:
                        for i in range(min(n, z_mat.shape[0])):
                            z_list.append(z_mat[i].astype(np.float32))
                            z_labels.append(batch_labels[i])
                            ma = manipulations_all[len(manipulations_all) - n + i] if len(manipulations_all) >= n else ""
                            z_manips.append(str(ma))
                    neck_raw = hook_store.get("neck") if hook_store.get("neck") is not None else unpacked.get("neck")
                    neck_mat = _hook_matrix(neck_raw, target_dim=256) if neck_raw is not None else None
                    if neck_mat is not None:
                        for i in range(min(n, neck_mat.shape[0])):
                            neck_list.append(neck_mat[i].astype(np.float32))
                if collect_masks:
                    target_batch = _normalize_target_masks(_extract_mask_batch(batch), n)
                    pred_batch = _split_pred_masks(unpacked.get("pred_mask"), bool(unpacked.get("pred_mask_is_logit")), n)
                    if target_batch is not None and pred_batch is not None:
                        for i in range(n):
                            tmask = np.asarray(target_batch[i], dtype=np.float32)
                            pmask = np.asarray(pred_batch[i], dtype=np.float32)
                            if pmask.shape != tmask.shape:
                                try:
                                    pmask = cv2.resize(pmask, (tmask.shape[1], tmask.shape[0]), interpolation=cv2.INTER_LINEAR)
                                except Exception:
                                    continue
                            pred_masks_list.append(pmask)
                            target_masks_list.append(tmask)
                            lab_bool = bool(batch_labels[i] == 1) if i < len(batch_labels) else False
                            mask_is_fake.append(lab_bool)
                            ma = manipulations_all[len(manipulations_all) - n + i] if len(manipulations_all) >= n else ""
                            mask_manips.append(str(ma))
                            mask_indices.append(global_offset + i)
                global_offset += n
    finally:
        for h in hooks:
            try:
                h.remove()
            except Exception:
                pass
    z_arr = None
    emb_labels = np.empty((0,), dtype=np.int64)
    emb_manips = np.empty((0,), dtype=str)
    if collect_embeddings and len(z_list) > 0:
        try:
            z_all = np.stack(z_list, axis=0).astype(np.float32)
            idx = _cap_indices(z_all.shape[0], max_embeddings)
            z_arr = z_all[idx]
            emb_labels = np.asarray([z_labels[i] for i in idx], dtype=np.int64)
            emb_manips = np.asarray([z_manips[i] for i in idx], dtype=str)
        except Exception:
            z_arr = None
    neck_arr = None
    if collect_embeddings and len(neck_list) > 0:
        try:
            neck_all = np.stack(neck_list, axis=0).astype(np.float32)
            idx = _cap_indices(neck_all.shape[0], max_embeddings)
            neck_arr = neck_all[idx]
        except Exception:
            neck_arr = None
    return {
        "logits": np.asarray(logits_list, dtype=np.float32),
        "probs": np.asarray(probs_list, dtype=np.float32),
        "labels": np.asarray(labels_list, dtype=np.int64),
        "video_ids": np.asarray(video_ids, dtype=str),
        "raw_video_ids": np.asarray(raw_video_ids, dtype=str),
        "frame_indices": np.asarray(frame_indices, dtype=np.int64),
        "face_idxs": np.asarray(face_idxs, dtype=np.int64),
        "manipulations": np.asarray(manipulations_all, dtype=str),
        "compressions": np.asarray(compressions_all, dtype=str),
        "rgb_paths": np.asarray(rgb_paths, dtype=str),
        "her_global": np.asarray(her_list, dtype=np.float32) if is_phdnet else np.empty((0,), dtype=np.float32),
        "z_ccm": z_arr,
        "neck": neck_arr,
        "emb_labels": emb_labels,
        "emb_manipulations": emb_manips,
        "pred_mask_probs": _stack_or_list(pred_masks_list, np.float32) if len(pred_masks_list) > 0 else np.empty((0, 0, 0), dtype=np.float32),
        "target_masks": _stack_or_list(target_masks_list, np.float32) if len(target_masks_list) > 0 else np.empty((0, 0, 0), dtype=np.float32),
        "mask_is_fake": np.asarray(mask_is_fake, dtype=bool),
        "mask_manipulations": np.asarray(mask_manips, dtype=str),
        "mask_indices": np.asarray(mask_indices, dtype=np.int64),
        "num_samples": int(len(labels_list)),
    }


def _find_numeric(obj: Any, keys: Sequence[str]) -> Optional[float]:
    if isinstance(obj, dict):
        lowered = {str(k).lower(): v for k, v in obj.items()}
        for key in keys:
            lk = key.lower()
            if lk in lowered:
                try:
                    val = float(lowered[lk])
                    if not math.isnan(val):
                        return val
                except Exception:
                    pass
        for v in obj.values():
            if isinstance(v, dict):
                found = _find_numeric(v, keys)
                if found is not None:
                    return found
    return None


def _metric_num(obj: Any, keys: Sequence[str], default: float = 0.0) -> float:
    val = _find_numeric(obj, keys)
    if val is None:
        return float(default)
    if math.isnan(val) or math.isinf(val):
        return float(default)
    return float(val)


def _clean_metric_dict(obj: Any) -> Any:
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if isinstance(v, np.ndarray):
                if v.ndim == 0:
                    out[str(k)] = _json_safe(v.item())
                continue
            if isinstance(v, torch.Tensor):
                if v.numel() == 1:
                    out[str(k)] = _safe_float(v.item())
                continue
            if isinstance(v, (list, tuple)):
                if len(v) > 16:
                    continue
                if all(isinstance(x, (int, float, np.integer, np.floating, str, bool)) for x in v):
                    out[str(k)] = _json_safe(list(v))
                continue
            if isinstance(v, dict):
                out[str(k)] = _clean_metric_dict(v)
            else:
                out[str(k)] = _json_safe(v)
        return out
    return _json_safe(obj)


def _extract_curve_array(obj: Any, keys: Sequence[str]) -> Optional[np.ndarray]:
    if isinstance(obj, dict):
        lowered = {str(k).lower(): v for k, v in obj.items()}
        for key in keys:
            lk = key.lower()
            if lk in lowered:
                try:
                    arr = np.asarray(lowered[lk], dtype=np.float64).reshape(-1)
                    if arr.size >= 2:
                        return arr
                except Exception:
                    pass
        for v in obj.values():
            if isinstance(v, dict):
                found = _extract_curve_array(v, keys)
                if found is not None:
                    return found
    elif isinstance(obj, (tuple, list)):
        for v in obj:
            if isinstance(v, dict):
                found = _extract_curve_array(v, keys)
                if found is not None:
                    return found
    return None


def _extract_curves(metrics: Any, y: np.ndarray, probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    roc_fpr = _extract_curve_array(metrics, ["roc_fpr", "fpr", "fprs", "roc_false_positive_rate"])
    roc_tpr = _extract_curve_array(metrics, ["roc_tpr", "tpr", "tprs", "roc_true_positive_rate"])
    pr_precision = _extract_curve_array(metrics, ["pr_precision", "precision", "precisions"])
    pr_recall = _extract_curve_array(metrics, ["pr_recall", "recall", "recalls", "pr_rec"])
    try:
        if roc_fpr is None or roc_tpr is None or roc_fpr.size != roc_tpr.size:
            roc_fpr, roc_tpr, _ = roc_curve(y, probs)
    except Exception:
        roc_fpr = np.asarray([0.0, 1.0], dtype=np.float64)
        roc_tpr = np.asarray([0.0, 1.0], dtype=np.float64)
    try:
        if pr_precision is None or pr_recall is None or pr_precision.size != pr_recall.size:
            pr_precision, pr_recall, _ = precision_recall_curve(y, probs)
    except Exception:
        pr_precision = np.asarray([0.0, 1.0], dtype=np.float64)
        pr_recall = np.asarray([0.0, 1.0], dtype=np.float64)
    return (
        np.asarray(roc_fpr, dtype=np.float64),
        np.asarray(roc_tpr, dtype=np.float64),
        np.asarray(pr_precision, dtype=np.float64),
        np.asarray(pr_recall, dtype=np.float64),
    )


def _ece_score(y: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    if y.size == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo = bins[i]
        hi = bins[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            conf = float(p[mask].mean())
            acc = float(y[mask].mean())
            ece += (cnt / y.size) * abs(acc - conf)
    return float(ece)


def _binary_f1(y: np.ndarray, probs: np.ndarray, threshold: float) -> float:
    pred = probs >= threshold
    true = y == 1
    tp = float(np.sum(pred & true))
    fp = float(np.sum(pred & (~true)))
    fn = float(np.sum((~pred) & true))
    denom = 2.0 * tp + fp + fn
    if denom <= 0:
        return 0.0
    return float(2.0 * tp / denom)


def _balanced_acc(y: np.ndarray, probs: np.ndarray, threshold: float) -> float:
    pred = probs >= threshold
    pos = y == 1
    neg = y == 0
    tp = float(np.sum(pred & pos))
    fn = float(np.sum((~pred) & pos))
    tn = float(np.sum((~pred) & neg))
    fp = float(np.sum(pred & neg))
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return float(0.5 * (tpr + tnr))


def _fallback_binary_metrics(
    y: np.ndarray,
    probs: np.ndarray,
    logits: Optional[np.ndarray],
    val_thresh: float,
    eer_thresh: Optional[float],
    temperature: Optional[float],
    return_curves: bool,
) -> Dict[str, Any]:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    if logits is not None and temperature is not None and float(temperature) > 0:
        lg = np.asarray(logits, dtype=np.float64).reshape(-1) / float(temperature)
        p = 1.0 / (1.0 + np.exp(-np.clip(lg, -60.0, 60.0)))
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    out: Dict[str, Any] = {}
    if y.size > 0 and len(np.unique(y)) >= 2:
        out["auc"] = float(roc_auc_score(y, p))
        out["ap"] = float(average_precision_score(y, p))
        fpr, tpr, thr = roc_curve(y, p)
        fnr = 1.0 - tpr
        eer_val = 1.0
        for i in range(len(fpr)):
            val = max(fpr[i], fnr[i])
            if val < eer_val:
                eer_val = float(val)
        out["eer"] = float(eer_val)
        out["tpr_at_fpr_1e-2"] = float(np.interp(1e-2, fpr, tpr))
        out["tpr_at_fpr_1e-3"] = float(np.interp(1e-3, fpr, tpr))
        youden_idx = int(np.argmax(tpr - fpr))
        out["youden_thresh"] = float(thr[youden_idx])
        out["eer_thresh"] = float(thr[int(np.argmin(np.abs(fpr - fnr)))])
        out["roc_fpr"] = fpr
        out["roc_tpr"] = tpr
        pr_p, pr_r, _ = precision_recall_curve(y, p)
        out["pr_precision"] = pr_p
        out["pr_recall"] = pr_r
    else:
        out["auc"] = 0.0
        out["ap"] = 0.0
        out["eer"] = 0.0
        out["tpr_at_fpr_1e-2"] = 0.0
        out["tpr_at_fpr_1e-3"] = 0.0
        out["youden_thresh"] = float(val_thresh)
        out["eer_thresh"] = float(eer_thresh if eer_thresh is not None else val_thresh)
        out["roc_fpr"] = np.asarray([0.0, 1.0])
        out["roc_tpr"] = np.asarray([0.0, 1.0])
        out["pr_precision"] = np.asarray([0.0, 1.0])
        out["pr_recall"] = np.asarray([0.0, 1.0])
    out["logloss"] = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))) if y.size > 0 else 0.0
    out["brier"] = float(np.mean((p - y) ** 2)) if y.size > 0 else 0.0
    out["ece"] = _ece_score(y, p)
    out["balanced_acc"] = _balanced_acc(y, p, val_thresh)
    out["f1"] = _binary_f1(y, p, val_thresh)
    out["f1_at_0.50"] = _binary_f1(y, p, 0.5)
    out["f1_at_val_thresh"] = _binary_f1(y, p, val_thresh)
    out["val_thresh"] = float(val_thresh)
    return out


def _compute_binary(
    y: np.ndarray,
    probs: np.ndarray,
    logits: Optional[np.ndarray],
    val_thresh: float,
    eer_thresh: Optional[float],
    temperature: Optional[float],
    return_curves: bool = False,
) -> Dict[str, Any]:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    lg = None if logits is None else np.asarray(logits, dtype=np.float64).reshape(-1)
    try:
        res = compute_binary_metrics(
            y_true=y,
            y_probs=probs,
            logits=lg,
            val_thresh=float(val_thresh),
            eer_thresh=eer_thresh,
            temperature=temperature,
            return_curves=return_curves,
        )
        if not isinstance(res, dict):
            res = {}
    except Exception:
        res = _fallback_binary_metrics(y, probs, lg, float(val_thresh), eer_thresh, temperature, return_curves)
    if "auc" not in res:
        found = _find_numeric(res, ["auc", "roc_auc", "frame_auc"])
        if found is not None:
            res["auc"] = found
    if "eer" not in res:
        found = _find_numeric(res, ["eer", "equal_error_rate"])
        if found is not None:
            res["eer"] = found
    if "ap" not in res:
        found = _find_numeric(res, ["ap", "average_precision", "prauc", "pr_auc"])
        if found is not None:
            res["ap"] = found
    if "balanced_acc" not in res:
        found = _find_numeric(res, ["balanced_acc", "balanced_accuracy", "bacc"])
        res["balanced_acc"] = float(found) if found is not None else _balanced_acc(y, probs, float(val_thresh))
    if "f1_at_0.50" not in res:
        found = _find_numeric(res, ["f1_at_0.50", "f1_0.5", "f1_050", "f1@0.50"])
        res["f1_at_0.50"] = float(found) if found is not None else _binary_f1(y, probs, 0.5)
    if "f1_at_val_thresh" not in res:
        found = _find_numeric(res, ["f1_at_val_thresh", "f1_val"])
        res["f1_at_val_thresh"] = float(found) if found is not None else _binary_f1(y, probs, float(val_thresh))
    res["val_thresh"] = float(val_thresh)
    return res


def _ensure_binary_fields(metrics: Dict[str, Any], y: np.ndarray, probs: np.ndarray, val_thresh: float) -> Dict[str, Any]:
    if not isinstance(metrics, dict):
        metrics = {}
    metrics["f1_at_0.50"] = _binary_f1(y, probs, 0.5)
    metrics["f1_at_val_thresh"] = _binary_f1(y, probs, float(val_thresh))
    bacc = _find_numeric(metrics, ["balanced_acc", "balanced_accuracy", "bacc"])
    if bacc is None:
        bacc = _balanced_acc(y, probs, float(val_thresh))
    metrics["balanced_acc"] = float(bacc)
    metrics["val_thresh"] = float(val_thresh)
    return metrics


def _aggregate_video_manual(
    video_ids: Sequence[Any],
    labels: np.ndarray,
    probs: np.ndarray,
    logits: Optional[np.ndarray],
    mode: str = "mean",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    groups: Dict[str, List[int]] = {}
    for i, vid in enumerate(video_ids):
        key = str(vid)
        groups.setdefault(key, []).append(i)
    vids = []
    vy = []
    vp = []
    vl = []
    for key, idxs in groups.items():
        idx_arr = np.asarray(idxs, dtype=np.int64)
        vids.append(key)
        vy.append(int(labels[idx_arr[0]]))
        if mode == "median":
            vp.append(float(np.median(probs[idx_arr])))
            if logits is not None:
                vl.append(float(np.median(logits[idx_arr])))
        else:
            vp.append(float(np.mean(probs[idx_arr])))
            if logits is not None:
                vl.append(float(np.mean(logits[idx_arr])))
    vids_arr = np.asarray(vids, dtype=str)
    vy_arr = np.asarray(vy, dtype=np.int64)
    vp_arr = np.asarray(vp, dtype=np.float64)
    vl_arr = np.asarray(vl, dtype=np.float64) if logits is not None else np.empty((0,), dtype=np.float64)
    return vids_arr, vy_arr, vp_arr, vl_arr


def _video_mean_metrics(
    video_ids: Sequence[Any],
    y: np.ndarray,
    probs: np.ndarray,
    logits: Optional[np.ndarray],
    frame_indices: Sequence[Any],
    multi_face_max: bool,
    val_thresh: float,
    eer_thresh: Optional[float],
    temperature: Optional[float],
) -> Dict[str, Any]:
    try:
        res = compute_video_metrics(
            video_ids=video_ids,
            y_true=np.asarray(y, dtype=np.int64),
            y_probs=np.asarray(probs, dtype=np.float64),
            logits=None if logits is None else np.asarray(logits, dtype=np.float64),
            frame_indices=frame_indices,
            multi_face_max=bool(multi_face_max),
            val_thresh=float(val_thresh),
            eer_thresh=eer_thresh,
            temperature=temperature,
            return_curves=False,
        )
        if not isinstance(res, dict):
            res = {}
        return _clean_metric_dict(res)
    except Exception:
        vids, vy, vp, vl = _aggregate_video_manual(video_ids, np.asarray(y), np.asarray(probs), None if logits is None else np.asarray(logits), mode="mean")
        res = _compute_binary(vy, vp, vl if vl.size > 0 else None, val_thresh, eer_thresh, temperature, False)
        res = _ensure_binary_fields(res, vy, vp, val_thresh)
        return _clean_metric_dict(res)


def _video_median_metrics(
    video_ids: Sequence[Any],
    y: np.ndarray,
    probs: np.ndarray,
    logits: Optional[np.ndarray],
    val_thresh: float,
    eer_thresh: Optional[float],
    temperature: Optional[float],
) -> Dict[str, Any]:
    vids, vy, vp, vl = _aggregate_video_manual(video_ids, np.asarray(y), np.asarray(probs), None if logits is None else np.asarray(logits), mode="median")
    res = _compute_binary(vy, vp, vl if vl.size > 0 else None, val_thresh, eer_thresh, temperature, False)
    res = _ensure_binary_fields(res, vy, vp, val_thresh)
    return _clean_metric_dict(res)


def _ensure_mask_arrays(pred: Any, target: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if pred is None or target is None:
        return None, None
    if isinstance(pred, list):
        try:
            pred = np.stack([np.asarray(x, dtype=np.float32) for x in pred], axis=0)
        except Exception:
            return None, None
    if isinstance(target, list):
        try:
            target = np.stack([np.asarray(x, dtype=np.float32) for x in target], axis=0)
        except Exception:
            return None, None
    pred_arr = np.asarray(pred, dtype=np.float32)
    target_arr = np.asarray(target, dtype=np.float32)
    if pred_arr.size == 0 or target_arr.size == 0:
        return None, None
    if pred_arr.shape != target_arr.shape:
        if pred_arr.ndim == 3 and target_arr.ndim == 3 and pred_arr.shape[1:] != target_arr.shape[1:]:
            resized = []
            for i in range(pred_arr.shape[0]):
                resized.append(cv2.resize(pred_arr[i], (target_arr.shape[2], target_arr.shape[1]), interpolation=cv2.INTER_LINEAR))
            pred_arr = np.stack(resized, axis=0)
        else:
            return None, None
    return pred_arr, target_arr


def _augment_pixel_metrics(metrics: Any, pred: Any, target: Any, flags: Any) -> Dict[str, Any]:
    if metrics is None:
        metrics = {}
    if not isinstance(metrics, dict):
        metrics = {}
    aliases = {
        "dice": ["dice", "dice@0.50", "dice_0.5", "dice_at_0.5", "dice_score"],
        "iou": ["iou", "iou@0.50", "iou_0.5", "iou_at_0.5"],
        "miou": ["miou", "mean_iou", "miou@0.50", "miou_0.5"],
        "pbca": ["pbca", "pbca@0.50", "pbca_score"],
        "pixel_auc": ["pixel_auc", "pixel-auc", "pixel_auc_roc", "pixel_auc_score", "pixel_roc_auc"],
        "best_f1": ["best_f1", "best-f1", "bestf1", "f1_best", "best_f1_score"],
        "boundary_f1": ["boundary_f1", "boundary-f1", "boundaryf1", "bf1", "boundary_f1_score"],
        "dssim": ["dssim", "d_ssim", "ssim_distance"],
        "real_mask_fp": ["real_mask_fp", "realmaskfp", "real_mask_fp_rate", "real_fp", "realmask_fp"],
        "image_auc": ["image_auc", "image-auc", "image_auc_score", "image_roc_auc"],
    }
    for canon, names in aliases.items():
        val = _find_numeric(metrics, names)
        if val is not None:
            metrics[canon] = float(val)
    pred_arr, target_arr = _ensure_mask_arrays(pred, target)
    if pred_arr is not None and target_arr is not None and pred_arr.ndim == 3:
        n = pred_arr.shape[0]
        if flags is None:
            flags_arr = None
        else:
            try:
                flags_arr = np.asarray(flags).reshape(-1).astype(bool)
                if flags_arr.size != n:
                    flags_arr = None
            except Exception:
                flags_arr = None
        if flags_arr is not None and np.any(flags_arr):
            selected = np.where(flags_arr)[0]
        else:
            selected = np.where(target_arr.reshape(n, -1).sum(axis=1) > 0)[0]
            if selected.size == 0:
                selected = np.arange(n)
        if selected.size > 0:
            pred_bin = pred_arr >= 0.5
            target_bin = target_arr >= 0.5
            dice_vals = []
            iou_vals = []
            for i in selected[:512]:
                pb = pred_bin[i]
                tb = target_bin[i]
                inter = float(np.sum(pb & tb))
                denom = float(np.sum(pb) + np.sum(tb))
                union = float(np.sum(pb | tb))
                dice_vals.append(2.0 * inter / denom if denom > 0 else 1.0)
                iou_vals.append(inter / union if union > 0 else 1.0)
            if metrics.get("dice") is None and dice_vals:
                metrics["dice"] = float(np.mean(dice_vals))
            if metrics.get("iou") is None and iou_vals:
                metrics["iou"] = float(np.mean(iou_vals))
            if metrics.get("miou") is None and iou_vals:
                metrics["miou"] = float(np.mean(iou_vals))
            sample_idx = selected[:128]
            ps = pred_arr[sample_idx].reshape(-1)
            ts = target_bin[sample_idx].reshape(-1)
            if ts.size > 0 and len(np.unique(ts)) >= 2:
                if metrics.get("pixel_auc") is None:
                    try:
                        metrics["pixel_auc"] = float(roc_auc_score(ts, ps))
                    except Exception:
                        pass
                if metrics.get("pbca") is None:
                    try:
                        metrics["pbca"] = float(average_precision_score(ts, ps))
                    except Exception:
                        pass
                if metrics.get("best_f1") is None:
                    best = 0.0
                    for th in np.linspace(0.05, 0.95, 19):
                        pred_t = ps >= th
                        tp = float(np.sum(pred_t & (ts > 0.5)))
                        fp = float(np.sum(pred_t & (ts <= 0.5)))
                        fn = float(np.sum((~pred_t) & (ts > 0.5)))
                        den = 2.0 * tp + fp + fn
                        f1v = 2.0 * tp / den if den > 0 else 0.0
                        if f1v > best:
                            best = f1v
                    metrics["best_f1"] = float(best)
            if metrics.get("real_mask_fp") is None:
                if flags_arr is not None and np.any(~flags_arr):
                    real_idx = np.where(~flags_arr)[0][:512]
                    metrics["real_mask_fp"] = float(np.mean(pred_bin[real_idx]))
                else:
                    metrics["real_mask_fp"] = 0.0
            if metrics.get("image_auc") is None:
                if flags_arr is not None and len(np.unique(flags_arr.astype(int))) >= 2:
                    try:
                        img_scores = pred_arr.reshape(n, -1).max(axis=1)
                        metrics["image_auc"] = float(roc_auc_score(flags_arr.astype(int), img_scores))
                    except Exception:
                        metrics["image_auc"] = 0.0
                else:
                    metrics["image_auc"] = 0.0
    for canon in aliases.keys():
        if metrics.get(canon) is None:
            metrics[canon] = 0.0
    return _clean_metric_dict(metrics)


def _compute_pixel_safe(pred: Any, target: Any, flags: Any) -> Dict[str, Any]:
    pred_arr, target_arr = _ensure_mask_arrays(pred, target)
    if pred_arr is None or target_arr is None:
        return {}
    flags_arr = None
    if flags is not None:
        try:
            flags_arr = np.asarray(flags).reshape(-1).astype(bool)
            if flags_arr.size != pred_arr.shape[0]:
                flags_arr = None
        except Exception:
            flags_arr = None
    try:
        res = compute_pixel_localization_metrics(
            pred_probs=pred_arr,
            target_masks=target_arr,
            is_fake_flags=flags_arr,
            threshold=0.5,
        )
    except Exception:
        res = {}
    return _augment_pixel_metrics(res, pred_arr, target_arr, flags_arr)


def _blind_mask_metrics(mean_mask: Optional[np.ndarray], target: Any, flags: Any) -> Dict[str, float]:
    if mean_mask is None:
        return {"dice": 0.0, "iou": 0.0}
    target_arr = None
    if isinstance(target, list):
        try:
            target_arr = np.stack([np.asarray(x, dtype=np.float32) for x in target], axis=0)
        except Exception:
            target_arr = None
    else:
        try:
            target_arr = np.asarray(target, dtype=np.float32)
        except Exception:
            target_arr = None
    if target_arr is None or target_arr.size == 0 or target_arr.ndim != 3:
        return {"dice": 0.0, "iou": 0.0}
    mean_arr = np.asarray(mean_mask, dtype=np.float32)
    if mean_arr.max() > 1.5:
        mean_arr = mean_arr / 255.0
    pred_bin = mean_arr >= 0.5
    target_bin = target_arr >= 0.5
    flags_arr = None
    if flags is not None:
        try:
            flags_arr = np.asarray(flags).reshape(-1).astype(bool)
            if flags_arr.size != target_arr.shape[0]:
                flags_arr = None
        except Exception:
            flags_arr = None
    if flags_arr is not None and np.any(flags_arr):
        selected = np.where(flags_arr)[0]
    else:
        selected = np.where(target_arr.reshape(target_arr.shape[0], -1).sum(axis=1) > 0)[0]
    if selected.size == 0:
        return {"dice": 0.0, "iou": 0.0}
    dice_vals = []
    iou_vals = []
    for i in selected:
        inter = float(np.sum(pred_bin & target_bin[i]))
        denom = float(np.sum(pred_bin) + np.sum(target_bin[i]))
        union = float(np.sum(pred_bin | target_bin[i]))
        dice_vals.append(2.0 * inter / denom if denom > 0 else 0.0)
        iou_vals.append(inter / union if union > 0 else 0.0)
    return {"dice": float(np.mean(dice_vals)), "iou": float(np.mean(iou_vals))}


def _average_metric_dicts(dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    if len(dicts) == 0:
        return {}
    keys = set()
    for d in dicts:
        if isinstance(d, dict):
            keys.update(d.keys())
    out = {}
    for k in keys:
        vals = []
        for d in dicts:
            if isinstance(d, dict) and k in d:
                v = d[k]
                if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                    try:
                        fv = float(v)
                        if not math.isnan(fv) and not math.isinf(fv):
                            vals.append(fv)
                    except Exception:
                        pass
        if len(vals) > 0:
            out[k] = float(np.mean(vals))
    return out


def _her_stats(her: Any, labels: Any) -> Dict[str, float]:
    if her is None:
        return {}
    try:
        h = np.asarray(her, dtype=np.float64).reshape(-1)
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        n = min(h.size, y.size)
        h = h[:n]
        y = y[:n]
    except Exception:
        return {}
    if n == 0:
        return {}
    finite = np.isfinite(h)
    h = h[finite]
    y = y[finite]
    if h.size == 0:
        return {}
    real_vals = h[y == 0]
    fake_vals = h[y == 1]
    real_mean = float(real_vals.mean()) if real_vals.size > 0 else 0.0
    fake_mean = float(fake_vals.mean()) if fake_vals.size > 0 else 0.0
    real_std = float(real_vals.std()) if real_vals.size > 0 else 0.0
    fake_std = float(fake_vals.std()) if fake_vals.size > 0 else 0.0
    coh = 0.0
    if real_vals.size > 0 and fake_vals.size > 0:
        try:
            coh = float(compute_cohens_d(real_vals, fake_vals))
        except Exception:
            pooled = math.sqrt((real_std ** 2 + fake_std ** 2) / 2.0)
            coh = (fake_mean - real_mean) / pooled if pooled > 0 else 0.0
    return {
        "real_mean": real_mean,
        "fake_mean": fake_mean,
        "real_std": real_std,
        "fake_std": fake_std,
        "cohens_d": float(_safe_float(coh, 0.0)),
        "num_real": int(real_vals.size),
        "num_fake": int(fake_vals.size),
    }


def _cosine_stats(embeddings: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    out = {
        "cosine_real_real": 0.0,
        "cosine_fake_fake": 0.0,
        "cosine_real_fake": 0.0,
    }
    try:
        emb = np.asarray(embeddings, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        n = min(emb.shape[0], y.size)
        emb = emb[:n]
        y = y[:n]
        if emb.size == 0:
            return out
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        embn = emb / np.maximum(norms, 1e-12)
        real = embn[y == 0]
        fake = embn[y == 1]
        if real.shape[0] >= 2:
            sim = real @ real.T
            mask = ~np.eye(real.shape[0], dtype=bool)
            out["cosine_real_real"] = float(sim[mask].mean())
        elif real.shape[0] == 1:
            out["cosine_real_real"] = 1.0
        if fake.shape[0] >= 2:
            sim = fake @ fake.T
            mask = ~np.eye(fake.shape[0], dtype=bool)
            out["cosine_fake_fake"] = float(sim[mask].mean())
        elif fake.shape[0] == 1:
            out["cosine_fake_fake"] = 1.0
        if real.shape[0] > 0 and fake.shape[0] > 0:
            out["cosine_real_fake"] = float((real @ fake.T).mean())
    except Exception:
        pass
    return out


def _compute_geometry_safe(embeddings: Any, labels: Any, manipulations: Any) -> Dict[str, Any]:
    if embeddings is None:
        return {}
    try:
        emb = np.asarray(embeddings, dtype=np.float32)
    except Exception:
        return {}
    if emb.ndim != 2 or emb.shape[0] == 0:
        return {}
    try:
        y = np.asarray(labels, dtype=np.int64).reshape(-1)
        n = min(emb.shape[0], y.size)
        emb = emb[:n]
        y = y[:n]
    except Exception:
        y = np.zeros((emb.shape[0],), dtype=np.int64)
    manips = None
    if manipulations is not None:
        try:
            ma = np.asarray(manipulations).reshape(-1)
            if ma.size >= emb.shape[0]:
                manips = ma[: emb.shape[0]]
        except Exception:
            manips = None
    geom = {}
    try:
        res = compute_embedding_geometry(
            embeddings=emb,
            labels=y,
            manipulations=manips,
            max_samples=4000,
            seed=42,
        )
        if isinstance(res, dict):
            geom = _clean_metric_dict(res)
    except Exception:
        geom = {}
    sil = _find_numeric(geom, ["silhouette", "silhouette_score", "silhouette_avg"])
    dbi = _find_numeric(geom, ["davies_bouldin", "davies_bouldin_score", "dbi", "davies_bouldin_index"])
    if (sil is None or dbi is None) and emb.shape[0] >= 3 and len(np.unique(y)) >= 2:
        try:
            if sil is None:
                sil = float(silhouette_score(emb, y))
        except Exception:
            sil = None
        try:
            if dbi is None:
                dbi = float(davies_bouldin_score(emb, y))
        except Exception:
            dbi = None
    if sil is not None:
        geom["silhouette"] = float(_safe_float(sil, 0.0))
    if dbi is not None:
        geom["davies_bouldin"] = float(_safe_float(dbi, 0.0))
    cos = _cosine_stats(emb, y)
    for k, v in cos.items():
        geom[k] = float(v)
    geom["num_samples"] = int(emb.shape[0])
    geom["embedding_dim"] = int(emb.shape[1])
    return geom


def _safe_get_path(fn: Any, *args: Any, default: Optional[str] = None) -> Path:
    try:
        val = fn(*args)
        return Path(val)
    except Exception:
        if default is not None:
            return Path(default)
        return ROOT


def _call_official_splits(processed_root: Path) -> Any:
    fn = load_official_ffpp_splits
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs = {}
        for name, p in params.items():
            if name in ["ffpp_root", "root", "ffpp_dir"]:
                kwargs[name] = _safe_get_path(get_ffpp_root, default=str(ROOT / "data" / "FF++"))
            elif name in ["processed_root"]:
                kwargs[name] = processed_root
            elif name in ["project_root", "root_dir"]:
                kwargs[name] = PROJECT_ROOT
            elif name in ["compression", "compressions"]:
                kwargs[name] = ["c23"]
            elif p.default is p.empty and not has_var_kw:
                pass
        missing = [
            name
            for name, p in params.items()
            if p.default is p.empty
            and p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            and name not in kwargs
        ]
        if len(missing) == 0:
            return fn(**kwargs)
    except Exception:
        pass
    for args in [(), (_safe_get_path(get_ffpp_root, default=str(ROOT)),), (processed_root,)]:
        try:
            return fn(*args)
        except Exception:
            continue
    return None


def _mean_masks_array(masks: Any, flags: Any = None, only_positive: bool = True) -> Optional[np.ndarray]:
    if masks is None:
        return None
    target_arr = None
    if isinstance(masks, list):
        try:
            target_arr = np.stack([np.asarray(x, dtype=np.float32) for x in masks], axis=0)
        except Exception:
            target_arr = None
    else:
        try:
            target_arr = np.asarray(masks, dtype=np.float32)
        except Exception:
            target_arr = None
    if target_arr is None or target_arr.size == 0 or target_arr.ndim != 3:
        return None
    if float(target_arr.max()) > 1.5:
        target_arr = target_arr / 255.0
    accum = None
    count = 0
    flags_arr = None
    if flags is not None:
        try:
            flags_arr = np.asarray(flags).reshape(-1).astype(bool)
            if flags_arr.size != target_arr.shape[0]:
                flags_arr = None
        except Exception:
            flags_arr = None
    for i in range(target_arr.shape[0]):
        if flags_arr is not None and not bool(flags_arr[i]):
            continue
        m = np.clip(target_arr[i], 0.0, 1.0)
        if only_positive and float(m.sum()) <= 0.0:
            continue
        if accum is None:
            accum = np.zeros_like(m, dtype=np.float32)
        accum += m
        count += 1
    if count == 0 or accum is None:
        return None
    return (accum / float(count)).astype(np.float32)


def _sample_mask_label(sample: Any) -> Tuple[Optional[np.ndarray], Optional[int]]:
    mask = None
    label = None
    if isinstance(sample, dict):
        mask = _get_any(sample, ["mask", "target_mask", "gt_mask", "mask_gt", "label_mask", "pixel_mask"])
        if mask is None:
            meta = _get_any(sample, ["meta", "metadata"])
            if isinstance(meta, dict):
                mask = _get_any(meta, ["mask", "target_mask", "gt_mask"])
        lv = _get_any(sample, ["label", "labels", "y", "target", "is_fake", "fake"])
        if lv is not None:
            try:
                label = int(round(float(_to_np(lv).reshape(-1)[0])))
            except Exception:
                label = None
    elif isinstance(sample, (tuple, list)):
        for x in sample:
            if isinstance(x, (torch.Tensor, np.ndarray)):
                arr = np.asarray(_to_np(x), dtype=np.float32)
                if arr.ndim >= 2 and arr.shape[-1] != 3 and arr.shape[-2] != 3:
                    mask = arr
                    break
        for x in sample:
            if isinstance(x, (int, float, np.integer, np.floating)):
                label = int(x)
                break
    if mask is None:
        return None, label
    if isinstance(mask, torch.Tensor):
        arr = mask.detach().cpu().numpy().astype(np.float32)
    else:
        arr = np.asarray(mask, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        return None, label
    if float(arr.max()) > 1.5:
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0), label


def _thresholds_from_result(res: Any) -> Dict[str, float]:
    out = {"youden_thresh": 0.5, "eer_thresh": 0.5, "f1_opt_thresh": 0.5}
    if isinstance(res, dict):
        out["youden_thresh"] = float(_metric_num(res, ["youden_thresh", "youden"], 0.5))
        out["eer_thresh"] = float(_metric_num(res, ["eer_thresh", "eer"], 0.5))
        out["f1_opt_thresh"] = float(_metric_num(res, ["f1_opt_thresh", "f1_thresh", "f1"], 0.5))
    return out


def calibrate_on_ffpp_val(
    model: nn.Module,
    device: Any,
    args: Any,
    processed_root: Path,
    batch_size: int = 64,
    num_workers: int = 4,
    output_dir: Optional[Path] = None,
    smoke_dataset: Optional[Dataset] = None,
) -> Dict[str, Any]:
    val_comp = str(getattr(args, "val_compression", "c23") or "c23")
    splits_info = None
    dataset = smoke_dataset
    if dataset is None:
        try:
            splits_info = _call_official_splits(processed_root)
            if isinstance(splits_info, dict):
                val_split = _get_any(splits_info, ["val", "validation"])
                if val_split is not None:
                    splits_info = {"val_count": len(val_split) if hasattr(val_split, "__len__") else None}
        except Exception:
            splits_info = None
        # No synthetic fallback here: calibrating on anything but FF++ val would silently
        # change every threshold and temperature used on the test sets.
        val_items = _loader_items(
            load_ffpp_v3_items("val", [val_comp], list(FFPP_MANIPULATIONS), [], processed_root),
            f"ffpp_{val_comp} val (calibration)",
        )
        dataset = UnifiedForensicsDatasetV3(
            items=val_items,
            target_size=224,
            is_train=False,
            sbi_mode="none",
            sbi_prob=0.0,
            include_nt_mask=True,
            invert_mask_polarity=False,
            transform_fn=None,
        )
    info = run_inference_on_dataset(
        model=model,
        dataset=dataset,
        device=device,
        is_phdnet=True,
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        collect_masks=True,
        collect_embeddings=False,
        max_embeddings=0,
    )
    y = np.asarray(info["labels"], dtype=np.int64)
    probs = np.asarray(info["probs"], dtype=np.float64)
    logits = np.asarray(info["logits"], dtype=np.float64)
    frame_th = _thresholds_from_result({})
    if y.size > 0 and len(np.unique(y)) >= 2:
        try:
            frame_th = _thresholds_from_result(find_val_thresholds(y_true=y, y_probs=probs))
        except Exception:
            frame_th = _thresholds_from_result({})
    temp_frame = 1.0
    if y.size > 0 and len(np.unique(y)) >= 2:
        try:
            t = fit_temperature_scaling(y_true=y, logits=logits)
            temp_frame = float(t)
            if not math.isfinite(temp_frame) or temp_frame <= 0:
                temp_frame = 1.0
        except Exception:
            temp_frame = 1.0
    vids, vy, vp, vl = _aggregate_video_manual(info["video_ids"], y, probs, logits, mode="mean")
    video_th = _thresholds_from_result({})
    if vy.size > 0 and len(np.unique(vy)) >= 2:
        try:
            video_th = _thresholds_from_result(find_val_thresholds(y_true=vy, y_probs=vp))
        except Exception:
            video_th = _thresholds_from_result({})
    temp_video = 1.0
    if vy.size > 0 and len(np.unique(vy)) >= 2 and vl.size > 0:
        try:
            tv = fit_temperature_scaling(y_true=vy, logits=vl)
            temp_video = float(tv)
            if not math.isfinite(temp_video) or temp_video <= 0:
                temp_video = 1.0
        except Exception:
            temp_video = 1.0
    # Blind_Center_Mask baseline: mean of training masks (protocol section 4), from a seeded
    # sample of DF/F2F/FS training frames that have a mask. The val masks are only a fallback.
    mean_mask = None
    if smoke_dataset is None:
        try:
            train_items = _loader_items(
                load_ffpp_v3_items("train", [val_comp], list(FFPP_MANIPULATIONS), [], processed_root),
                f"ffpp_{val_comp} train (blind mask)",
            )
            masked = [
                item for item in train_items
                if int(item.get("label", 0)) == 1
                and str(item.get("manipulation", "")) in CLEAN_MASKED_MANIPULATIONS
                and item.get("mask_path")
            ]
            rng = np.random.default_rng(42)
            pick = rng.choice(len(masked), size=min(500, len(masked)), replace=False) if masked else []
            train_ds = UnifiedForensicsDatasetV3(
                items=[masked[int(i)] for i in pick],
                target_size=224,
                is_train=False,
                sbi_mode="none",
                sbi_prob=0.0,
                include_nt_mask=False,
                invert_mask_polarity=False,
                transform_fn=None,
            )
            train_masks = []
            for i in range(len(train_ds)):
                m, lab = _sample_mask_label(train_ds[i])
                if m is not None and float(m.sum()) > 0:
                    train_masks.append(m)
            mean_mask = _mean_masks_array(train_masks, None, only_positive=True)
            print(f"blind center mask: mean of {len(train_masks)} training masks")
        except Exception as error:
            print(f"blind center mask: training masks unavailable ({error}); falling back to val masks")
    if mean_mask is None:
        mean_mask = _mean_masks_array(info.get("target_masks"), info.get("mask_is_fake"), only_positive=True)
    blind_val = _blind_mask_metrics(mean_mask, info.get("target_masks"), info.get("mask_is_fake"))
    mask_path = ""
    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if mean_mask is not None:
            mask_path_obj = out_dir / "blind_center_mask.npy"
            np.save(str(mask_path_obj), mean_mask.astype(np.float32))
            mask_path = str(mask_path_obj)
    frame_metrics = _compute_binary(y, probs, logits, frame_th["youden_thresh"], frame_th["eer_thresh"], temp_frame, False)
    frame_metrics = _clean_metric_dict(frame_metrics)
    video_metrics = _compute_binary(vy, vp, vl if vl.size > 0 else None, video_th["youden_thresh"], video_th["eer_thresh"], temp_video, False)
    video_metrics = _clean_metric_dict(video_metrics)
    calib = {
        "val_compression": val_comp,
        "val_frame_youden_thresh": float(frame_th["youden_thresh"]),
        "val_frame_eer_thresh": float(frame_th["eer_thresh"]),
        "val_frame_f1_opt_thresh": float(frame_th["f1_opt_thresh"]),
        "val_video_youden_thresh": float(video_th["youden_thresh"]),
        "val_video_eer_thresh": float(video_th["eer_thresh"]),
        "val_video_f1_opt_thresh": float(video_th["f1_opt_thresh"]),
        "val_temperature_frame": float(temp_frame),
        "val_temperature_video": float(temp_video),
        "val_num_frames": int(y.size),
        "val_num_videos": int(vy.size),
        "blind_center_mask": mean_mask,
        "blind_center_mask_path": mask_path,
        "blind_center_mask_dice": float(blind_val.get("dice", 0.0)),
        "blind_center_mask_iou": float(blind_val.get("iou", 0.0)),
        "val_frame_metrics": frame_metrics,
        "val_video_metrics": video_metrics,
        "official_splits_info": _json_safe(splits_info),
    }
    if output_dir is not None:
        save_obj = {k: v for k, v in calib.items() if k != "blind_center_mask"}
        with open(Path(output_dir) / "calibration.json", "w", encoding="utf-8") as f:
            json.dump(_json_safe(save_obj), f, indent=2)
    return calib


def _construct_dataset_from_candidates(cls: Any, candidates: List[Dict[str, Any]]) -> Dataset:
    sig = inspect.signature(cls)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    last_err = None
    for cand in candidates:
        kwargs = {}
        ok = True
        for name, p in params.items():
            if name == "self":
                continue
            if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                continue
            if name in cand:
                kwargs[name] = cand[name]
            elif p.default is p.empty:
                ok = False
                break
        if has_var_kw:
            for k, v in cand.items():
                if k not in kwargs:
                    kwargs[k] = v
        if not ok:
            continue
        try:
            return cls(**kwargs)
        except Exception as e:
            last_err = e
            continue
    try:
        return cls()
    except Exception as e:
        last_err = e
    try:
        return cls(32)
    except Exception as e:
        last_err = e
    if last_err is not None:
        raise last_err
    raise RuntimeError("Unable to construct dataset")


def _build_smoke_dataset(args: Any, processed_root: Path) -> Dataset:
    base = {
        "num_samples": 32,
        "n_samples": 32,
        "max_samples": 32,
        "size": 32,
        "length": 32,
        "num_videos": 8,
        "n_videos": 8,
        "max_frames": 8,
        "max_frames_per_seq": 8,
        "target_size": 224,
        "is_train": False,
        "seed": 42,
        "processed_root": processed_root,
        "root": processed_root,
        "data_root": processed_root,
        "include_nt_mask": True,
        "invert_mask_polarity": False,
    }
    candidates = [dict(base)]
    c2 = dict(base)
    c2["num_samples"] = 24
    c2["n_samples"] = 24
    candidates.append(c2)
    return _construct_dataset_from_candidates(SyntheticSmokeDatasetV3, candidates)


def _loader_items(result: Any, name: str) -> List[Dict[str, Any]]:
    """dataset_v3 loaders return (items, meta): unwrap it and fail loudly when nothing was loaded."""
    meta: Dict[str, Any] = {}
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        result, meta = result
    items = list(result or [])
    if not items or not all(isinstance(item, dict) for item in items):
        raise RuntimeError(f"{name}: no usable items loaded (status={meta.get('status')!r}, reason={meta.get('reason')!r})")
    return items


def _wrap_dataset_items(items: Any, name: str = "benchmark", **kwargs: Any) -> Dataset:
    if isinstance(items, Dataset):
        return items
    params = {
        "items": _loader_items(items, name),
        "target_size": 224,
        "is_train": False,
        "sbi_mode": "none",
        "sbi_prob": 0.0,
        "include_nt_mask": True,
        "invert_mask_polarity": False,
        "transform_fn": None,
    }
    params.update(kwargs)
    return UnifiedForensicsDatasetV3(**params)


def _dataset_roots(processed_root: Path) -> Dict[str, Path]:
    # Raw dataset roots come from config_v3 (env vars, container mounts, project datasets/),
    # the same resolution dataset_v3 and the extractor use.
    return {
        "data": Path(processed_root).parent,
        "ffpp": get_ffpp_root(),
        "celebdf": get_celebdf_root(),
        "dfdcp": get_dfdc_root(),
        "dfdc": get_dfdc_root(),
        "wilddeepfake": get_wilddeepfake_root(),
        "df40": get_df40_root(),
        "dolos": get_dolos_root(),
    }


def _build_real_on_real_dataset(args: Any, processed_root: Path) -> Dataset:
    items = _loader_items(
        load_ffpp_v3_items("test", ["c23"], list(FFPP_MANIPULATIONS), [], processed_root),
        "ffpp_c23 test (real-on-real)",
    )
    return RealOnRealControlDatasetV3(
        items=items,
        target_size=224,
        is_train=False,
        sbi_mode="multi_region",
        jpeg_sim_prob=0.0,
        transform_fn=None,
    )


def _load_benchmark_dataset(name: str, args: Any, processed_root: Path) -> Dataset:
    roots = _dataset_roots(processed_root)
    nm = str(name).lower()
    if nm == "real_on_real":
        return _build_real_on_real_dataset(args, processed_root)
    if nm.startswith("ffpp_"):
        comp = "c40" if nm.endswith("c40") else "c23"
        items = load_ffpp_v3_items("test", [comp], list(FFPP_MANIPULATIONS), [], processed_root)
        return _wrap_dataset_items(items, nm)
    if nm.startswith("faceshifter_"):
        comp = "c40" if nm.endswith("c40") else "c23"
        items = load_faceshifter_v3_items([comp], processed_root)
        return _wrap_dataset_items(items, nm)
    if nm.startswith("dfd_"):
        comp = "c40" if nm.endswith("c40") else "c23"
        # dfd_maskguided_*: supplementary set whose fake crops follow the manipulation mask.
        items = load_dfd_v3_items([comp], processed_root, mask_guided=nm.startswith("dfd_maskguided_"))
        return _wrap_dataset_items(items, nm)
    if nm == "celebdf_v2":
        items = load_celebdf_v3_items(processed_root, roots["celebdf"])
        return _wrap_dataset_items(items, nm)
    if nm == "dfdcp":
        items = load_dfdcp_items(roots["dfdcp"], "test")
        return _wrap_dataset_items(items, nm)
    if nm == "dfdc":
        items = load_dfdc_items(roots["dfdc"], "test")
        return _wrap_dataset_items(items, nm)
    if nm == "wilddeepfake":
        items = load_wilddeepfake_items(roots["wilddeepfake"], 16)
        return _wrap_dataset_items(items, nm)
    if nm == "ffiw10k":
        items = load_ffiw10k_items(processed_root)
        return _wrap_dataset_items(items, nm)
    if nm == "df40":
        items = load_df40_items(roots["df40"], ["FS", "FR", "EFS", "FE"], None)
        return _wrap_dataset_items(items, nm)
    if nm == "dolos":
        items = load_dolos_items(roots["dolos"], ["lama", "ldm", "pluralistic", "repaint-p2-9k"])
        return _wrap_dataset_items(items, nm)
    raise ValueError("Unknown benchmark: " + str(name))


_DF40_METHOD_TO_CATEGORY = {method.lower(): cat for cat, methods in DF40_METHOD_CATEGORIES.items() for method in methods}


def _df40_category(manip: str) -> str:
    s = str(manip).strip()
    if s.lower() in _DF40_METHOD_TO_CATEGORY:
        return _DF40_METHOD_TO_CATEGORY[s.lower()]
    su = s.upper()
    for cat in ["EFS", "FS", "FR", "FE"]:
        if su == cat or su.startswith(cat + "/") or su.startswith(cat + "_") or su.startswith(cat + "-"):
            return cat
    sl = s.lower()
    for cat, kws in DF40_CATEGORY_KEYWORDS.items():
        for kw in kws:
            if kw in sl:
                return cat
    return "UNKNOWN"


_REAL_MANIPULATIONS = {"real", "youtube", "original", "real_on_real", ""}


def _per_manip_frame_metrics(
    manipulations: Any,
    y: np.ndarray,
    probs: np.ndarray,
    logits: np.ndarray,
    val_thresh: float,
    eer_thresh: Optional[float],
    temperature: Optional[float],
    real_groups: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Frame metrics per fake manipulation: that manipulation's fakes against the real frames.

    With real_groups (DF40), each fake is compared only with the reals of its own group (the
    shared FF++ reals, or the method's own reals); otherwise with every real frame.
    """
    manips = np.asarray([str(m) for m in np.asarray(manipulations).reshape(-1)])
    out: Dict[str, Any] = {}
    if manips.size != y.size:
        return out
    is_real = y == 0
    groups = None
    if real_groups is not None and len(real_groups) == y.size:
        groups = np.asarray([str(g) for g in real_groups])
    for key in dict.fromkeys(manips[y == 1].tolist()):
        if key.lower() in _REAL_MANIPULATIONS:
            continue
        fake_sel = (manips == key) & (y == 1)
        real_sel = is_real
        if groups is not None:
            fake_groups = set(groups[fake_sel].tolist())
            real_sel = is_real & np.isin(groups, list(fake_groups))
        mask = fake_sel | real_sel
        if fake_sel.sum() == 0 or real_sel.sum() == 0:
            continue
        ym = y[mask]
        pm = probs[mask]
        lm = logits[mask]
        res = _compute_binary(ym, pm, lm, val_thresh, eer_thresh, temperature, False)
        res = _ensure_binary_fields(res, ym, pm, val_thresh)
        res = _clean_metric_dict(res)
        if isinstance(res, dict):
            res["n_fake_frames"] = int(fake_sel.sum())
            res["n_real_frames"] = int(real_sel.sum())
        out[key] = res
    return out


def _df40_categories(per_manip: Dict[str, Any]) -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = {"FS": [], "FR": [], "EFS": [], "FE": []}
    for manip, m in per_manip.items():
        cat = _df40_category(manip)
        if cat in groups and isinstance(m, dict):
            groups[cat].append(m)
    out = {}
    for cat, dicts in groups.items():
        out[cat] = _average_metric_dicts(dicts) if len(dicts) > 0 else {}
    return out


def _failure_cases_from_info(info: Dict[str, Any], top_n: int = 15) -> Dict[str, Any]:
    y = np.asarray(info.get("labels", []), dtype=np.int64).reshape(-1)
    probs = np.asarray(info.get("probs", []), dtype=np.float64).reshape(-1)
    logits = np.asarray(info.get("logits", []), dtype=np.float64).reshape(-1)
    n = min(y.size, probs.size)
    if n == 0:
        return {"false_negatives": [], "false_positives": []}
    video_ids = info.get("video_ids", [])
    frame_indices = info.get("frame_indices", [])
    face_idxs = info.get("face_idxs", [])
    manipulations = info.get("manipulations", [])
    compressions = info.get("compressions", [])
    rgb_paths = info.get("rgb_paths", [])

    def at(arr: Any, i: int, default: Any) -> Any:
        try:
            if i < len(arr):
                v = arr[i]
                if isinstance(v, (np.generic,)):
                    return v.item()
                return v
        except Exception:
            pass
        return default

    def make_entry(i: int, kind: str) -> Dict[str, Any]:
        try:
            fr = int(at(frame_indices, i, i))
        except Exception:
            fr = i
        try:
            fc = int(at(face_idxs, i, 0))
        except Exception:
            fc = 0
        return {
            "type": kind,
            "index": int(i),
            "label": int(y[i]),
            "prob": float(probs[i]),
            "logit": float(logits[i]) if i < logits.size else 0.0,
            "video_id": str(at(video_ids, i, "")),
            "frame_idx": fr,
            "face_idx": fc,
            "manipulation": str(at(manipulations, i, "")),
            "compression": str(at(compressions, i, "")),
            "rgb_path": str(at(rgb_paths, i, "")),
        }

    fn_idx = np.where(y[:n] == 1)[0]
    fp_idx = np.where(y[:n] == 0)[0]
    fn_sorted = fn_idx[np.argsort(probs[fn_idx])] if fn_idx.size > 0 else np.empty((0,), dtype=np.int64)
    fp_sorted = fp_idx[np.argsort(-probs[fp_idx])] if fp_idx.size > 0 else np.empty((0,), dtype=np.int64)
    fns = [make_entry(int(i), "false_negative") for i in fn_sorted[:top_n]]
    fps = [make_entry(int(i), "false_positive") for i in fp_sorted[:top_n]]
    return {"false_negatives": fns, "false_positives": fps}


def _str_array(values: Any) -> np.ndarray:
    vals = []
    if values is None:
        return np.asarray([], dtype=str)
    for v in np.asarray(values, dtype=object).reshape(-1) if not isinstance(values, list) else values:
        vals.append("" if v is None else str(v))
    return np.asarray(vals, dtype=str)


def _int_array(values: Any, default: int = -1) -> np.ndarray:
    out = []
    if values is None:
        return np.asarray([], dtype=np.int64)
    seq = values if isinstance(values, (list, tuple, np.ndarray)) else [values]
    for v in seq:
        try:
            out.append(int(v))
        except Exception:
            out.append(default)
    return np.asarray(out, dtype=np.int64)


def _save_predictions_npz(
    output_dir: Path,
    name: str,
    info: Dict[str, Any],
    curves: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> str:
    pred_dir = Path(output_dir) / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    roc_fpr, roc_tpr, pr_precision, pr_recall = curves
    payload = {
        "video_ids": _str_array(info.get("video_ids")),
        "raw_video_ids": _str_array(info.get("raw_video_ids")),
        "frame_indices": _int_array(info.get("frame_indices")),
        "face_idxs": _int_array(info.get("face_idxs"), 0),
        "labels": np.asarray(info.get("labels", []), dtype=np.int64),
        "manipulations": _str_array(info.get("manipulations")),
        "compressions": _str_array(info.get("compressions")),
        "rgb_paths": _str_array(info.get("rgb_paths")),
        "logits": np.asarray(info.get("logits", []), dtype=np.float32),
        "probs": np.asarray(info.get("probs", []), dtype=np.float32),
        "her_global": np.asarray(info.get("her_global", []), dtype=np.float32),
        "roc_fpr": np.asarray(roc_fpr, dtype=np.float64),
        "roc_tpr": np.asarray(roc_tpr, dtype=np.float64),
        "pr_precision": np.asarray(pr_precision, dtype=np.float64),
        "pr_recall": np.asarray(pr_recall, dtype=np.float64),
    }
    z = info.get("z_ccm")
    if z is not None:
        try:
            z_arr = np.asarray(z, dtype=np.float32)
            if z_arr.ndim == 2 and z_arr.shape[0] > 0:
                payload["z_ccm_embeddings"] = z_arr
                payload["emb_labels"] = np.asarray(info.get("emb_labels", []), dtype=np.int64)
                payload["emb_manipulations"] = _str_array(info.get("emb_manipulations"))
        except Exception:
            pass
    neck = info.get("neck")
    if neck is not None:
        try:
            n_arr = np.asarray(neck, dtype=np.float32)
            if n_arr.ndim == 2 and n_arr.shape[0] > 0:
                payload["neck_embeddings"] = n_arr
        except Exception:
            pass
    path = pred_dir / (str(name) + ".npz")
    np.savez_compressed(str(path), **payload)
    return str(path)


def _real_on_real_metrics(
    info: Dict[str, Any],
    calibration: Dict[str, Any],
    pred_masks: Any,
) -> Dict[str, Any]:
    y = np.asarray(info.get("labels", []), dtype=np.int64).reshape(-1)
    probs = np.asarray(info.get("probs", []), dtype=np.float64).reshape(-1)
    val_thresh = float(calibration.get("val_frame_youden_thresh", 0.5))
    real_mask = y == 0
    if real_mask.sum() == 0:
        p_real = probs
    else:
        p_real = probs[real_mask]
    fpr_05 = float(np.mean(p_real >= 0.5)) if p_real.size > 0 else 0.0
    fpr_val = float(np.mean(p_real >= val_thresh)) if p_real.size > 0 else 0.0
    mean_prob = float(np.mean(p_real)) if p_real.size > 0 else 0.0
    fp_rate = 0.0
    if pred_masks is not None:
        try:
            if isinstance(pred_masks, list):
                arr = np.stack([np.asarray(x, dtype=np.float32) for x in pred_masks], axis=0)
            else:
                arr = np.asarray(pred_masks, dtype=np.float32)
            if arr.ndim == 3 and arr.shape[0] > 0:
                if arr.shape[0] == y.size and real_mask.size == y.size and np.any(real_mask):
                    arr = arr[real_mask]
                fp_rate = float(np.mean(arr >= 0.5))
        except Exception:
            fp_rate = 0.0
    return {
        "fpr_at_0.50": fpr_05,
        "fpr_at_val_thresh": fpr_val,
        "mean_prob": mean_prob,
        "real_mask_fp_pixel_rate": fp_rate,
        "num_real_frames": int(p_real.size),
        "val_thresh": val_thresh,
    }


def evaluate_benchmark(
    model: nn.Module,
    name: str,
    dataset: Dataset,
    device: Any,
    args: Any,
    calibration: Dict[str, Any],
    output_dir: Path,
    is_phdnet: bool = True,
    save_raw: bool = True,
    smoke: bool = False,
) -> Dict[str, Any]:
    nm = str(name).lower()
    masked = nm in MASKED_BENCHMARKS or bool(smoke)
    info = run_inference_on_dataset(
        model=model,
        dataset=dataset,
        device=device,
        is_phdnet=bool(is_phdnet),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        collect_masks=bool(masked),
        collect_embeddings=True,
        max_embeddings=int(getattr(args, "max_embeddings", 4000)),
    )
    y = np.asarray(info["labels"], dtype=np.int64).reshape(-1)
    probs = np.asarray(info["probs"], dtype=np.float64).reshape(-1)
    logits = np.asarray(info["logits"], dtype=np.float64).reshape(-1)
    if y.size == 0:
        return {"error": "empty dataset"}
    val_thresh = float(calibration.get("val_frame_youden_thresh", 0.5))
    eer_thresh = float(calibration.get("val_frame_eer_thresh", 0.5))
    temp_frame = float(calibration.get("val_temperature_frame", 1.0))
    video_thresh = float(calibration.get("val_video_youden_thresh", 0.5))
    video_eer = float(calibration.get("val_video_eer_thresh", 0.5))
    temp_video = float(calibration.get("val_temperature_video", 1.0))
    multi_face_max = nm == "ffiw10k"
    frame_metrics_full = _compute_binary(y, probs, logits, val_thresh, eer_thresh, temp_frame, True)
    curves = _extract_curves(frame_metrics_full, y, probs)
    frame_metrics_full = _ensure_binary_fields(frame_metrics_full, y, probs, val_thresh)
    frame_metrics_clean = _clean_metric_dict(frame_metrics_full)
    video_mean = _video_mean_metrics(
        video_ids=info["video_ids"],
        y=y,
        probs=probs,
        logits=logits,
        frame_indices=info["frame_indices"],
        multi_face_max=multi_face_max,
        val_thresh=video_thresh,
        eer_thresh=video_eer,
        temperature=temp_video,
    )
    video_median = _video_median_metrics(
        video_ids=info["video_ids"],
        y=y,
        probs=probs,
        logits=logits,
        val_thresh=video_thresh,
        eer_thresh=video_eer,
        temperature=temp_video,
    )
    real_groups = None
    ds_items = getattr(dataset, "items", None)
    if isinstance(ds_items, list) and len(ds_items) == y.size and any(isinstance(it, dict) and it.get("real_group") for it in ds_items):
        # run_inference_on_dataset iterates the dataset in order (shuffle=False), so items align with y.
        real_groups = [str(it.get("real_group", "")) for it in ds_items]
    per_manip = _per_manip_frame_metrics(
        info["manipulations"],
        y,
        probs,
        logits,
        val_thresh,
        eer_thresh,
        temp_frame,
        real_groups=real_groups,
    )
    result: Dict[str, Any] = {
        "name": str(name),
        "num_frames": int(y.size),
        "num_videos": int(len(np.unique(info["video_ids"]))),
        "frame": frame_metrics_clean,
        "video_mean": video_mean,
        "video_median": video_median,
        "per_manipulation": per_manip,
    }
    if nm == "df40":
        result["df40_categories"] = _df40_categories(per_manip)
    if nm == "dolos":
        result["dolos_generators"] = per_manip
    blind_arr = calibration.get("blind_center_mask")
    if blind_arr is None:
        bpath = calibration.get("blind_center_mask_path")
        if bpath and Path(bpath).exists():
            try:
                blind_arr = np.load(bpath)
            except Exception:
                blind_arr = None
    if masked:
        pred_masks = info.get("pred_mask_probs")
        target_masks = info.get("target_masks")
        mask_flags = info.get("mask_is_fake")
        pixel = _compute_pixel_safe(pred_masks, target_masks, mask_flags)
        result["pixel"] = pixel
        mask_manips = np.asarray(info.get("mask_manipulations", []))
        mask_idx = np.asarray(info.get("mask_indices", []), dtype=np.int64)
        if mask_manips.size == 0 or np.all(mask_manips == ""):
            if mask_idx.size > 0 and np.asarray(info["manipulations"]).size >= int(mask_idx.max()) + 1:
                mask_manips = np.asarray(info["manipulations"])[mask_idx]
        pixel_per_manip: Dict[str, Any] = {}
        if mask_manips.size > 0:
            unique_m = []
            seen_m = set()
            for m in mask_manips:
                k = str(m)
                if k not in seen_m:
                    seen_m.add(k)
                    unique_m.append(k)
            for k in unique_m:
                sel = np.asarray([str(m) == k for m in mask_manips], dtype=bool)
                if int(sel.sum()) == 0:
                    continue
                p_sub = None
                t_sub = None
                f_sub = None
                try:
                    if not isinstance(pred_masks, list):
                        p_sub = np.asarray(pred_masks)[sel]
                    if not isinstance(target_masks, list):
                        t_sub = np.asarray(target_masks)[sel]
                    f_sub = np.asarray(mask_flags)[sel] if mask_flags is not None and len(mask_flags) == len(sel) else None
                except Exception:
                    p_sub = None
                    t_sub = None
                if p_sub is not None and t_sub is not None:
                    pixel_per_manip[k if k else "unknown"] = _compute_pixel_safe(p_sub, t_sub, f_sub)
        result["pixel_per_manipulation"] = pixel_per_manip
        blind = _blind_mask_metrics(blind_arr, target_masks, mask_flags)
        result["blind_center_mask_dice"] = float(blind.get("dice", 0.0))
        result["blind_center_mask_iou"] = float(blind.get("iou", 0.0))
        if nm.startswith("ffpp_"):
            def find_m(keys: List[str]) -> List[Dict[str, Any]]:
                found = []
                for target in keys:
                    for mk, mv in pixel_per_manip.items():
                        mu = str(mk).upper()
                        tu = target.upper()
                        if mu == tu or tu in mu:
                            found.append(mv)
                            break
                return found

            avg3 = _average_metric_dicts(find_m(["DF", "F2F", "FS"]))
            avg4 = _average_metric_dicts(find_m(["DF", "F2F", "FS", "NT"]))
            result["ffpp_pixel_summary"] = {
                "avg_3_clean": avg3,
                "avg_4_all": avg4,
                "blind_center_mask": {"dice": float(blind.get("dice", 0.0)), "iou": float(blind.get("iou", 0.0))},
                "avg_3_clean_dice": _metric_num(avg3, ["dice"], 0.0),
                "avg_3_clean_iou": _metric_num(avg3, ["iou"], 0.0),
                "avg_4_all_dice": _metric_num(avg4, ["dice"], 0.0),
                "avg_4_all_iou": _metric_num(avg4, ["iou"], 0.0),
            }
    her_values = info.get("her_global")
    result["her"] = _her_stats(her_values, y)
    per_manip_her: Dict[str, Any] = {}
    if is_phdnet and her_values is not None and np.asarray(her_values).size == y.size:
        for mk in per_manip.keys():
            sel = np.asarray([str(m) == str(mk) for m in info["manipulations"]], dtype=bool)
            if int(sel.sum()) > 0:
                per_manip_her[mk] = _her_stats(np.asarray(her_values)[sel], y[sel])
        result["her_per_manipulation"] = per_manip_her
    result["embedding_geometry"] = _compute_geometry_safe(
        info.get("z_ccm"),
        info.get("emb_labels"),
        info.get("emb_manipulations"),
    )
    if nm == "real_on_real":
        result["real_on_real"] = _real_on_real_metrics(info, calibration, info.get("pred_mask_probs"))
    if save_raw:
        try:
            result["predictions_path"] = _save_predictions_npz(output_dir, str(name), info, curves)
        except Exception as e:
            result["predictions_path"] = ""
            result["predictions_error"] = str(e)
    result["__failure_cases__"] = _failure_cases_from_info(info, top_n=15)
    return result


def _tensor_to_rgb_np(tensor: Any) -> np.ndarray:
    if isinstance(tensor, torch.Tensor):
        arr = tensor.detach().cpu().numpy().astype(np.float32)
    else:
        arr = np.asarray(tensor, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)
    elif arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=-1)
    if arr.size == 0:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    mn = float(arr.min())
    mx = float(arr.max())
    if mn < -0.05 or mx > 1.05:
        if mn >= -0.5 and mx <= 4.0:
            mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
            std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
            arr = arr * std + mean
        elif mx > 1.5:
            arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    return (arr * 255.0).round().astype(np.uint8)


def _rgb_np_to_tensor_like(rgb: np.ndarray, template: Any) -> torch.Tensor:
    if isinstance(template, torch.Tensor):
        t_arr = template.detach().cpu().numpy().astype(np.float32)
        dtype = template.dtype
        device = template.device
    else:
        t_arr = np.asarray(template, dtype=np.float32)
        dtype = torch.from_numpy(t_arr).dtype
        device = torch.device("cpu")
    is_norm = False
    if t_arr.size > 0:
        if float(t_arr.min()) < -0.05 or float(t_arr.max()) > 1.05:
            is_norm = True
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=-1)
    if is_norm:
        mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
        arr = (arr - mean) / std
    if t_arr.ndim == 3 and t_arr.shape[0] in (1, 3) and arr.shape[-1] in (1, 3):
        arr = np.transpose(arr, (2, 0, 1))
        if t_arr.shape[0] == 1 and arr.shape[0] == 3:
            arr = arr.mean(axis=0, keepdims=True)
    return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=dtype)


def _get_image_key_value(item: Any) -> Tuple[Any, Any]:
    if isinstance(item, dict):
        for key in ["image", "images", "img", "rgb", "x", "input", "pixel_values", "frame", "face"]:
            val = _get_any(item, [key])
            if val is not None:
                real_key = key
                lowered = {str(k).lower(): k for k in item.keys()}
                if key.lower() in lowered:
                    real_key = lowered[key.lower()]
                return real_key, val
        return None, None
    if isinstance(item, (tuple, list)) and len(item) > 0:
        return 0, item[0]
    return None, None


def _replace_image_value(item: Any, key: Any, new_val: Any) -> Any:
    if isinstance(item, dict):
        out = dict(item)
        out[key] = new_val
        return out
    if isinstance(item, (tuple, list)):
        arr = list(item)
        arr[int(key)] = new_val
        return tuple(arr) if isinstance(item, tuple) else arr
    return new_val


class _SubsetDataset(Dataset):
    def __init__(self, base: Dataset, indices: Sequence[int]):
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, idx: int) -> Any:
        return self.base[int(self.indices[idx])]


class _PerturbedDataset(Dataset):
    def __init__(self, base: Dataset, apply_fn: Any, level_idx: int):
        self.base = base
        self.apply_fn = apply_fn
        self.level_idx = int(level_idx)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int) -> Any:
        item = self.base[idx]
        key, img = _get_image_key_value(item)
        if img is None:
            return item
        rgb = _tensor_to_rgb_np(img)
        rgb2 = self.apply_fn(rgb, self.level_idx)
        new_img = _rgb_np_to_tensor_like(rgb2, img)
        return _replace_image_value(item, key, new_img)


def _apply_h264_crf(rgb_np: np.ndarray, crf: float) -> np.ndarray:
    if rgb_np is None:
        return rgb_np
    tmp_dir = tempfile.mkdtemp(prefix="phdnet_h264_")
    try:
        in_path = os.path.join(tmp_dir, "in.png")
        vid_path = os.path.join(tmp_dir, "tmp.mp4")
        out_path = os.path.join(tmp_dir, "out.png")
        bgr = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
        cv2.imwrite(in_path, bgr)
        cmd_enc = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            in_path,
            "-c:v",
            "libx264",
            "-crf",
            str(int(round(float(crf)))),
            "-pix_fmt",
            "yuv420p",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            vid_path,
        ]
        subprocess.run(cmd_enc, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cmd_dec = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-i",
            vid_path,
            "-frames:v",
            "1",
            out_path,
        ]
        subprocess.run(cmd_dec, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        dec = cv2.imread(out_path, cv2.IMREAD_COLOR)
        if dec is None:
            return rgb_np
        dec_rgb = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)
        if dec_rgb.shape[:2] != rgb_np.shape[:2]:
            dec_rgb = cv2.resize(dec_rgb, (rgb_np.shape[1], rgb_np.shape[0]), interpolation=cv2.INTER_LINEAR)
        if rgb_np.dtype == np.uint8:
            return dec_rgb
        return dec_rgb.astype(np.float32) / 255.0
    except Exception:
        return rgb_np
    finally:
        try:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception:
            pass


def _robust_summary(info: Dict[str, Any], calibration: Dict[str, Any]) -> Dict[str, Any]:
    y = np.asarray(info.get("labels", []), dtype=np.int64).reshape(-1)
    probs = np.asarray(info.get("probs", []), dtype=np.float64).reshape(-1)
    logits = np.asarray(info.get("logits", []), dtype=np.float64).reshape(-1)
    if y.size == 0:
        return {
            "frame_auc": 0.0,
            "video_auc": 0.0,
            "frame_eer": 0.0,
            "video_eer": 0.0,
            "her_cohens_d": 0.0,
            "pixel_dice": 0.0,
        }
    vt = float(calibration.get("val_frame_youden_thresh", 0.5))
    ve = float(calibration.get("val_frame_eer_thresh", 0.5))
    tf = float(calibration.get("val_temperature_frame", 1.0))
    vvt = float(calibration.get("val_video_youden_thresh", 0.5))
    vve = float(calibration.get("val_video_eer_thresh", 0.5))
    tv = float(calibration.get("val_temperature_video", 1.0))
    fm = _compute_binary(y, probs, logits, vt, ve, tf, False)
    fm = _clean_metric_dict(fm)
    vm = _video_mean_metrics(
        video_ids=info.get("video_ids", np.arange(y.size)),
        y=y,
        probs=probs,
        logits=logits,
        frame_indices=info.get("frame_indices", np.arange(y.size)),
        multi_face_max=False,
        val_thresh=vvt,
        eer_thresh=vve,
        temperature=tv,
    )
    pm = _compute_pixel_safe(info.get("pred_mask_probs"), info.get("target_masks"), info.get("mask_is_fake"))
    her = _her_stats(info.get("her_global"), y)
    return {
        "frame_auc": _metric_num(fm, ["auc", "roc_auc", "frame_auc"], 0.0),
        "video_auc": _metric_num(vm, ["auc", "roc_auc", "video_auc"], 0.0),
        "frame_eer": _metric_num(fm, ["eer", "equal_error_rate"], 0.0),
        "video_eer": _metric_num(vm, ["eer", "equal_error_rate"], 0.0),
        "frame_ap": _metric_num(fm, ["ap", "average_precision", "pr_auc"], 0.0),
        "video_ap": _metric_num(vm, ["ap", "average_precision", "pr_auc"], 0.0),
        "her_cohens_d": float(her.get("cohens_d", 0.0)),
        "her": her,
        "pixel_dice": _metric_num(pm, ["dice", "dice@0.50", "dice_0.5"], 0.0),
        "pixel_iou": _metric_num(pm, ["iou", "iou@0.50", "iou_0.5"], 0.0),
        "pixel": pm,
    }


def run_perturbation_suite(
    model: nn.Module,
    base_dataset: Dataset,
    device: Any,
    args: Any,
    calibration: Dict[str, Any],
    output_dir: Path,
    is_phdnet: bool = True,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    max_n = int(max_samples if max_samples is not None else getattr(args, "perturbation_max_samples", 2000))
    n_total = len(base_dataset)
    if max_n <= 0 or max_n > n_total:
        max_n = n_total
    idx = _cap_indices(n_total, max_n)
    subset = _SubsetDataset(base_dataset, idx)
    clean_info = run_inference_on_dataset(
        model=model,
        dataset=subset,
        device=device,
        is_phdnet=bool(is_phdnet),
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        collect_masks=True,
        collect_embeddings=False,
        max_embeddings=0,
    )
    clean_metrics = _robust_summary(clean_info, calibration)
    results: Dict[str, Any] = {
        "num_samples": int(len(subset)),
        "clean": clean_metrics,
        "perturbations": {},
    }
    types = ["CS", "CC", "BW", "GNC", "GB", "JPEG"]
    have_ffmpeg = shutil.which("ffmpeg") is not None
    if bool(getattr(args, "run_crf", False)) and have_ffmpeg:
        types.append("VC")
    crf_vals = CRF_SWEEP_LEVELS
    if not isinstance(crf_vals, (list, tuple, np.ndarray)):
        crf_vals = DEFAULT_PERTURB_VALUES["VC"]
    crf_vals = list(crf_vals)
    for ptype in types:
        entries = []
        if ptype == "VC":
            vals = crf_vals if len(crf_vals) > 0 else DEFAULT_PERTURB_VALUES["VC"]
            for lvl in range(len(vals)):
                apply_fn = lambda rgb, level, crfs=vals: _apply_h264_crf(rgb, crfs[level])
                pds = _PerturbedDataset(subset, apply_fn, lvl)
                info = run_inference_on_dataset(
                    model=model,
                    dataset=pds,
                    device=device,
                    is_phdnet=bool(is_phdnet),
                    batch_size=int(args.batch_size),
                    num_workers=int(args.num_workers),
                    collect_masks=True,
                    collect_embeddings=False,
                    max_embeddings=0,
                )
                m = _robust_summary(info, calibration)
                entry = {
                    "level": int(lvl + 1),
                    "param": float(vals[lvl]) if isinstance(vals[lvl], (int, float, np.integer, np.floating)) else vals[lvl],
                    "metrics": m,
                    "delta_frame_auc": float(m["frame_auc"] - clean_metrics["frame_auc"]),
                    "rauc_frame": _safe_ratio(m["frame_auc"], clean_metrics["frame_auc"], 0.0),
                    "delta_video_auc": float(m["video_auc"] - clean_metrics["video_auc"]),
                    "rauc_video": _safe_ratio(m["video_auc"], clean_metrics["video_auc"], 0.0),
                    "delta_her_cohens_d": float(m["her_cohens_d"] - clean_metrics["her_cohens_d"]),
                    "delta_pixel_dice": float(m["pixel_dice"] - clean_metrics["pixel_dice"]),
                }
                entries.append(entry)
        else:
            vals = _perturb_values(ptype)
            if len(vals) == 0:
                vals = list(DEFAULT_PERTURB_VALUES.get(ptype, [0]))
            for lvl in range(len(vals)):
                apply_fn = lambda rgb, level, pt=ptype: apply_perturbation_rgb(rgb, pt, level)
                pds = _PerturbedDataset(subset, apply_fn, lvl)
                info = run_inference_on_dataset(
                    model=model,
                    dataset=pds,
                    device=device,
                    is_phdnet=bool(is_phdnet),
                    batch_size=int(args.batch_size),
                    num_workers=int(args.num_workers),
                    collect_masks=True,
                    collect_embeddings=False,
                    max_embeddings=0,
                )
                m = _robust_summary(info, calibration)
                entry = {
                    "level": int(lvl + 1),
                    "param": float(vals[lvl]) if isinstance(vals[lvl], (int, float, np.integer, np.floating)) else vals[lvl],
                    "metrics": m,
                    "delta_frame_auc": float(m["frame_auc"] - clean_metrics["frame_auc"]),
                    "rauc_frame": _safe_ratio(m["frame_auc"], clean_metrics["frame_auc"], 0.0),
                    "delta_video_auc": float(m["video_auc"] - clean_metrics["video_auc"]),
                    "rauc_video": _safe_ratio(m["video_auc"], clean_metrics["video_auc"], 0.0),
                    "delta_her_cohens_d": float(m["her_cohens_d"] - clean_metrics["her_cohens_d"]),
                    "delta_pixel_dice": float(m["pixel_dice"] - clean_metrics["pixel_dice"]),
                }
                entries.append(entry)
        results["perturbations"][ptype] = entries
    try:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "perturbations.json", "w", encoding="utf-8") as f:
            json.dump(_json_safe(results), f, indent=2)
    except Exception:
        pass
    return results


def _compute_cross_compression(results: Dict[str, Any]) -> Dict[str, Any]:
    r23 = results.get("ffpp_c23")
    r40 = results.get("ffpp_c40")
    if not isinstance(r23, dict) or not isinstance(r40, dict):
        return {}
    if "error" in r23 or "error" in r40:
        return {}
    a23 = _metric_num(r23.get("frame", {}), ["auc", "roc_auc", "frame_auc"], 0.0)
    a40 = _metric_num(r40.get("frame", {}), ["auc", "roc_auc", "frame_auc"], 0.0)
    v23 = _metric_num(r23.get("video_mean", {}), ["auc", "roc_auc", "video_auc"], 0.0)
    v40 = _metric_num(r40.get("video_mean", {}), ["auc", "roc_auc", "video_auc"], 0.0)
    return {
        "auc_c23": float(a23),
        "auc_c40": float(a40),
        "delta_auc": float(a40 - a23),
        "delta_auc_c40_minus_c23": float(a40 - a23),
        "auc_drop": float(a23 - a40),
        "rauc": float(_safe_ratio(a40, a23, 0.0)),
        "video_auc_c23": float(v23),
        "video_auc_c40": float(v40),
        "delta_video_auc": float(v40 - v23),
        "video_rauc": float(_safe_ratio(v40, v23, 0.0)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="phdnet")
    parser.add_argument("--ablation", type=str, default="full")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--benchmarks", type=str, default="all")
    parser.add_argument("--processed_root", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--run_perturbations", action="store_true")
    parser.add_argument("--perturbation_max_samples", type=int, default=2000)
    parser.add_argument("--run_crf", action="store_true")
    parser.add_argument("--save_embeddings", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    parser.add_argument("--val_compression", type=str, default="c23")
    parser.add_argument("--save_raw_predictions", action="store_true", default=True)
    parser.add_argument("--no_save_raw_predictions", action="store_false", dest="save_raw_predictions")
    parser.add_argument("--max_embeddings", type=int, default=4000)
    return parser.parse_args()


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg and str(device_arg).lower() != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _parse_benchmarks(value: str) -> List[str]:
    if value is None:
        return list(ALL_BENCHMARKS)
    raw = str(value).strip()
    if raw == "" or raw.lower() == "all":
        return list(ALL_BENCHMARKS)
    names = [x.strip() for x in raw.split(",") if x.strip() != ""]
    out = []
    for n in names:
        if n.lower() == "all":
            return list(ALL_BENCHMARKS)
        out.append(n)
    return out


def main() -> int:
    args = parse_args()
    if args.smoke_test:
        args.num_workers = 0
        args.run_perturbations = True
    processed_root = Path(args.processed_root) if args.processed_root else _safe_get_path(get_processed_v3_root, default=str(ROOT / "processed_v3"))
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = _safe_get_path(get_outputs_v3_root, default=str(ROOT / "outputs_v3")) / "evaluate_v3"
    if args.smoke_test and not args.output_dir:
        output_dir = output_dir / "smoke_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)
    model, model_info = load_model_v3(args.model, args.ablation, args.checkpoint, device)
    name_norm = str(args.model).lower().replace("_", "").replace("-", "")
    is_phdnet = "meso" not in name_norm
    smoke_ds = _build_smoke_dataset(args, processed_root) if args.smoke_test else None
    calibration = calibrate_on_ffpp_val(
        model=model,
        device=device,
        args=args,
        processed_root=processed_root,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        output_dir=output_dir,
        smoke_dataset=smoke_ds,
    )
    if args.smoke_test:
        bench_names = ["ffpp_c23", "ffpp_c40", "ffiw10k", "real_on_real"]
    else:
        bench_names = _parse_benchmarks(args.benchmarks)
    results: Dict[str, Any] = {}
    failure_cases: Dict[str, Any] = {}
    for name in bench_names:
        try:
            if args.smoke_test:
                dataset = _build_smoke_dataset(args, processed_root)
            else:
                dataset = _load_benchmark_dataset(name, args, processed_root)
            res = evaluate_benchmark(
                model=model,
                name=name,
                dataset=dataset,
                device=device,
                args=args,
                calibration=calibration,
                output_dir=output_dir,
                is_phdnet=bool(is_phdnet),
                save_raw=bool(args.save_raw_predictions),
                smoke=bool(args.smoke_test),
            )
            if isinstance(res, dict) and "__failure_cases__" in res:
                failure_cases[name] = res.pop("__failure_cases__")
            results[name] = res
        except Exception as e:
            results[name] = {"error": str(e)}
            failure_cases[name] = {"false_negatives": [], "false_positives": []}
    cross_compression = _compute_cross_compression(results)
    perturbations = None
    if args.run_perturbations:
        try:
            if args.smoke_test:
                pert_ds = _build_smoke_dataset(args, processed_root)
            else:
                pert_ds = _load_ffpp_c23_for_perturbation(args, processed_root)
            perturbations = run_perturbation_suite(
                model=model,
                base_dataset=pert_ds,
                device=device,
                args=args,
                calibration=calibration,
                output_dir=output_dir,
                is_phdnet=bool(is_phdnet),
                max_samples=int(args.perturbation_max_samples),
            )
        except Exception as e:
            perturbations = {"error": str(e)}
    with open(output_dir / "failure_cases.json", "w", encoding="utf-8") as f:
        json.dump(_json_safe(failure_cases), f, indent=2)
    summary = {
        "model": model_info,
        "config": {
            "benchmarks": bench_names,
            "processed_root": str(processed_root),
            "output_dir": str(output_dir),
            "batch_size": int(args.batch_size),
            "num_workers": int(args.num_workers),
            "device": str(device),
            "run_perturbations": bool(args.run_perturbations),
            "run_crf": bool(args.run_crf),
            "save_embeddings": bool(args.save_embeddings),
            "smoke_test": bool(args.smoke_test),
            "val_compression": str(args.val_compression),
        },
        "calibration": _json_safe({k: v for k, v in calibration.items() if k != "blind_center_mask"}),
        "benchmarks": results,
        "cross_compression": cross_compression,
        "perturbations": perturbations,
        "failure_cases_path": str(output_dir / "failure_cases.json"),
        "predictions_dir": str(output_dir / "predictions"),
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_json_safe(summary), f, indent=2)
    if args.smoke_test:
        print("OK")
    else:
        print(str(output_dir / "summary.json"))
    return 0


def _load_ffpp_c23_for_perturbation(args: Any, processed_root: Path) -> Dataset:
    items = load_ffpp_v3_items("test", ["c23"], list(FFPP_MANIPULATIONS), [], processed_root)
    return _wrap_dataset_items(items, "ffpp_c23 test (perturbation)")


if __name__ == "__main__":
    raise SystemExit(main())
