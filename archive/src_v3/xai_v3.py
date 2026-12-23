import argparse
import copy
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

try:
    from src.phasefreq_net import PHDNet
except Exception:
    from phasefreq_net import PHDNet

from src_v3.config_v3 import (
    PROJECT_ROOT,
    CANONICAL_FACE_REGIONS_224,
    get_outputs_v3_root,
    get_processed_v3_root,
)
from src_v3.dataset_v3 import (
    UnifiedForensicsDatasetV3,
    RealOnRealControlDatasetV3,
    SyntheticSmokeDatasetV3,
    load_ffpp_v3_items,
    load_faceshifter_v3_items,
    load_dfd_v3_items,
    load_celebdf_v3_items,
    load_dolos_items,
)
from src_v3.metrics_v3 import compute_ssim_2d, compute_cohens_d
from src_v3.evaluate_v3 import load_model_v3, apply_perturbation_rgb


def _f(x, default=0.0):
    if x is None:
        return default
    if torch.is_tensor(x):
        if x.numel() == 0:
            return default
        return float(x.detach().float().mean().cpu().item())
    if isinstance(x, np.ndarray):
        if x.size == 0:
            return default
        return float(np.asarray(x, dtype=np.float64).mean())
    try:
        v = float(x)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def _to_py(x):
    if torch.is_tensor(x):
        return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (list, tuple)):
        return [_to_py(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _to_py(v) for k, v in x.items()}
    return x


def _jsonable(obj):
    if torch.is_tensor(obj):
        if obj.numel() == 1:
            return _f(obj)
        return _jsonable(obj.detach().cpu().numpy())
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    return obj


def _write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(obj), fh, indent=2)


def _rgb_hwc(rgb):
    if torch.is_tensor(rgb):
        rgb = rgb.detach().cpu().float().numpy()
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim != 3:
        arr = np.zeros((224, 224, 3), dtype=np.float32)
    if float(np.nanmax(arr)) > 1.5:
        arr = arr / 255.0
    if arr.shape[0] != 224 or arr.shape[1] != 224:
        arr = cv2.resize(arr, (224, 224), interpolation=cv2.INTER_LINEAR)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _rgb_to_tensor(rgb, device):
    arr = _rgb_hwc(rgb)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device).float()


def _fit_map(x):
    if torch.is_tensor(x):
        x = x.detach().cpu().float().numpy()
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 4:
        a = a[0, 0]
    elif a.ndim == 3:
        a = a[0]
    a = np.squeeze(a)
    if a.ndim != 2:
        a = np.zeros((224, 224), dtype=np.float32)
    if a.shape != (224, 224):
        a = cv2.resize(a, (224, 224), interpolation=cv2.INTER_LINEAR)
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return a.astype(np.float32)


def _minmax_norm(a):
    a = np.asarray(a, dtype=np.float32)
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(a.min()) if a.size else 0.0
    hi = float(a.max()) if a.size else 0.0
    if hi - lo < 1e-8:
        return np.zeros_like(a, dtype=np.float32)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _up_norm(t):
    t = t.detach().float()
    if t.dim() == 2:
        t = t[None, None]
    elif t.dim() == 3:
        t = t[:1][None]
    if t.shape[-2:] != (224, 224):
        t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
    return _minmax_norm(t[0, 0].cpu().numpy())


def _pearson(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size == 0 or a.size != b.size:
        return 0.0
    if float(a.std()) < 1e-12 or float(b.std()) < 1e-12:
        return 0.0
    v = float(np.corrcoef(a, b)[0, 1])
    return v if np.isfinite(v) else 0.0


def _spearman(a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size == 0 or a.size != b.size:
        return 0.0
    if float(a.std()) < 1e-12 or float(b.std()) < 1e-12:
        return 0.0
    try:
        res = spearmanr(a, b)
        v = float(getattr(res, "statistic", getattr(res, "correlation", 0.0)))
        return v if np.isfinite(v) else 0.0
    except Exception:
        return 0.0


def _ssim(a, b):
    a = _fit_map(a)
    b = _fit_map(b)
    try:
        v = compute_ssim_2d(a, b)
        if isinstance(v, dict):
            v = v.get("ssim", 0.0)
        if torch.is_tensor(v):
            v = float(v.detach().cpu().item())
        v = float(v)
        if np.isfinite(v):
            return v
    except Exception:
        pass
    try:
        ta = torch.from_numpy(a)[None, None]
        tb = torch.from_numpy(b)[None, None]
        v = compute_ssim_2d(ta, tb)
        v = float(v.detach().cpu().item()) if torch.is_tensor(v) else float(v)
        if np.isfinite(v):
            return v
    except Exception:
        pass
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    va = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu_a * mu_a
    vb = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu_b * mu_b
    cov = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_a * mu_b
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (va + vb + c2) + 1e-12
    return float(np.mean(num / den))


def _iou(a, b):
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 0.0
    return float(inter) / float(union)


def _dice(a, b):
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    denom = float(a.sum() + b.sum())
    if denom == 0:
        return 0.0
    return float(2.0 * np.logical_and(a, b).sum()) / denom


def _top_mask(x, frac=0.2):
    flat = np.asarray(x, dtype=np.float32).ravel()
    n = flat.size
    if n == 0:
        return np.zeros((0,), dtype=bool)
    k = max(1, min(n, int(round(frac * n))))
    idx = np.argpartition(flat, -k)[-k:]
    m = np.zeros(n, dtype=bool)
    m[idx] = True
    return m.reshape(np.asarray(x).shape)


def _pair_metrics(a, b):
    a = _fit_map(a)
    b = _fit_map(b)
    return {
        "pearson": _pearson(a, b),
        "spearman": _spearman(a, b),
        "ssim": _ssim(a, b),
        "top20_iou": _iou(_top_mask(a), _top_mask(b)),
    }


def _mean_metrics(items, keys):
    out = {}
    for key in keys:
        vals = [item.get(key) for item in items if item is not None]
        vals = [float(v) for v in vals if v is not None and np.isfinite(_f(v, float("nan")))]
        out[key] = float(np.mean(vals)) if vals else 0.0
    return out


def _region_mask(shape, spec):
    h, w = int(shape[0]), int(shape[1])
    m = np.zeros((h, w), dtype=bool)
    if spec is None:
        return m
    if isinstance(spec, dict):
        if "bbox" in spec:
            spec = spec["bbox"]
        elif "y" in spec and "x" in spec:
            y0, y1 = spec["y"]
            x0, x1 = spec["x"]
            m[max(0, int(y0)):min(h, int(y1)), max(0, int(x0)):min(w, int(x1))] = True
            return m
        else:
            y0 = spec.get("y0", spec.get("ymin", spec.get("top", 0)))
            y1 = spec.get("y1", spec.get("ymax", spec.get("bottom", h)))
            x0 = spec.get("x0", spec.get("xmin", spec.get("left", 0)))
            x1 = spec.get("x1", spec.get("xmax", spec.get("right", w)))
            m[max(0, int(y0)):min(h, int(y1)), max(0, int(x0)):min(w, int(x1))] = True
            return m
    if isinstance(spec, (tuple, list)) and len(spec) == 2 and all(isinstance(s, slice) for s in spec):
        m[spec[0], spec[1]] = True
        return m
    if isinstance(spec, (tuple, list)) and len(spec) == 4:
        if isinstance(spec[0], slice) and isinstance(spec[1], slice):
            m[spec[0], spec[1]] = True
            return m
        if max(abs(float(v)) for v in spec) <= 1.0:
            y0 = max(0, min(h, int(round(float(spec[0]) * h))))
            y1 = max(0, min(h, int(round(float(spec[1]) * h))))
            x0 = max(0, min(w, int(round(float(spec[2]) * w))))
            x1 = max(0, min(w, int(round(float(spec[3]) * w))))
            m[y0:y1, x0:x1] = True
            return m
        a, b, c, d = [int(v) for v in spec]
        if a < b and c < d and not (a < c and b < d):
            y0, y1, x0, x1 = a, b, c, d
        elif a < c and b < d:
            x0, y0, x1, y1 = a, b, c, d
        elif a < b and c < d:
            y0, y1, x0, x1 = a, b, c, d
        else:
            vals = sorted([a, b, c, d])
            y0, y1, x0, x1 = vals[0], vals[3], vals[1], vals[2]
        m[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = True
    return m


def _central_mask(shape):
    spec = None
    if isinstance(CANONICAL_FACE_REGIONS_224, dict):
        spec = CANONICAL_FACE_REGIONS_224.get("central_face")
    if spec is None:
        m = np.zeros((int(shape[0]), int(shape[1])), dtype=bool)
        m[48:176, 48:176] = True
        return m
    return _region_mask(shape, spec)


def _central_frac(cam):
    cam = _fit_map(cam)
    m = _central_mask(cam.shape)
    total = float(cam.sum())
    if total <= 1e-12 or not m.any():
        return 0.0
    return float(cam[m].sum()) / total


def _predict_probs_batch(model, x, device):
    if not torch.is_tensor(x):
        x = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(device)
    x = x.to(device).float()
    if x.dim() == 3:
        x = x.unsqueeze(0)
    model.eval()
    outs = []
    with torch.no_grad():
        for chunk in x.split(32, dim=0):
            try:
                out = model(chunk, compute_mask=False)
            except TypeError:
                out = model(chunk)
            if isinstance(out, dict):
                logits = out.get("logits")
            elif isinstance(out, (tuple, list)):
                logits = out[0]
            else:
                logits = out
            if not torch.is_tensor(logits):
                logits = torch.as_tensor(logits, device=device)
            if logits.dim() == 0:
                logits = logits.reshape(1)
            elif logits.dim() >= 2:
                logits = logits.reshape(logits.shape[0], -1).mean(dim=1)
            probs = torch.sigmoid(logits.float()).cpu()
            outs.append(probs)
    return torch.cat(outs, dim=0).numpy().astype(np.float64)


def _predict_prob(model, rgb_tensor, device):
    if torch.is_tensor(rgb_tensor):
        t = rgb_tensor.to(device).float()
        if t.dim() == 4:
            t = t[:1]
    else:
        t = _rgb_to_tensor(rgb_tensor, device)
    return float(_predict_probs_batch(model, t, device)[0])


def _energy_map(act, grad, device):
    if not torch.is_tensor(act) or not torch.is_tensor(grad):
        return _minmax_norm(np.zeros((224, 224), dtype=np.float32)), 0.0
    e = grad[:1].detach().float().pow(2).sum(dim=1)
    raw = float(e.sum().item())
    return _up_norm(e), raw


def compute_multi_cam_and_phda(model, rgb_tensor, device):
    model.eval()
    x = rgb_tensor.to(device).detach().float()
    if x.dim() == 3:
        x = x.unsqueeze(0)
    if x.dim() == 4 and x.shape[0] > 1:
        x = x[:1]
    x = x.requires_grad_(True)
    acts = {}
    hooks = []

    def cap_fused(module, inp, out):
        t = inp[0] if isinstance(inp, (tuple, list)) else inp
        if torch.is_tensor(t):
            acts["fused"] = t

    def cap_qpc(module, inp, out):
        t = out[0] if isinstance(out, (tuple, list)) else out
        if torch.is_tensor(t):
            acts["qpc"] = t

    def pre_dfsc(module, inp):
        if len(inp) >= 2:
            acts["f_spatial"] = inp[0]
            acts["f_freq"] = inp[1]

    def cap_freq(module, inp, out):
        t = out[0] if isinstance(out, (tuple, list)) else out
        if torch.is_tensor(t):
            acts["freq_proj"] = t

    if getattr(model, "global_pool", None) is not None:
        hooks.append(model.global_pool.register_forward_hook(cap_fused))
    if getattr(model, "preprocessor", None) is not None and getattr(model.preprocessor, "qpc", None) is not None:
        hooks.append(model.preprocessor.qpc.register_forward_hook(cap_qpc))
    if getattr(model, "dfsc_14", None) is not None:
        hooks.append(model.dfsc_14.register_forward_pre_hook(pre_dfsc))
        fa = getattr(model.dfsc_14, "freq_align", None)
        if fa is not None and hasattr(fa, "register_forward_hook"):
            hooks.append(fa.register_forward_hook(cap_freq))
    try:
        out = model(x, compute_mask=True)
    finally:
        for h in hooks:
            h.remove()
    if not isinstance(out, dict):
        out = {"logits": out}
    logits = out["logits"]
    fused = acts.get("fused", out.get("fused_14"))
    f_spatial = acts.get("f_spatial")
    f_freq = acts.get("f_freq")
    freq_proj = acts.get("freq_proj", f_freq)
    targets = []
    names = []
    for name, t in (("fused", fused), ("spatial", f_spatial), ("freq", freq_proj)):
        if torch.is_tensor(t) and t.requires_grad:
            targets.append(t)
            names.append(name)
    grads = {}
    score = logits.sum()
    if targets and score.requires_grad:
        gs = torch.autograd.grad(score, targets, allow_unused=True, retain_graph=False)
        for name, g in zip(names, gs):
            grads[name] = g
    if torch.is_tensor(fused):
        act_f = fused.detach().float()
        if act_f.dim() == 3:
            act_f = act_f.unsqueeze(0)
        act_f = act_f[:1]
    else:
        act_f = torch.zeros((1, 1, 14, 14), device=device)
    gf = grads.get("fused")
    if gf is None or not torch.is_tensor(gf):
        gf = torch.zeros_like(act_f)
    else:
        gf = gf.detach().float()
        if gf.dim() == 3:
            gf = gf.unsqueeze(0)
        gf = gf[:1]
    with torch.no_grad():
        layer_map = torch.relu(torch.relu(gf) * act_f).sum(dim=1)
        grad_map = torch.relu((gf.mean(dim=(2, 3), keepdim=True) * act_f).sum(dim=1))
        g2 = gf * gf
        g3 = g2 * gf
        sum_act = act_f.sum(dim=(2, 3), keepdim=True)
        alpha = g2 / (2.0 * g2 + (g3 * sum_act).sum(dim=(2, 3), keepdim=True) + 1e-7)
        alpha = alpha * (gf > 0).float()
        w_pp = (alpha * torch.relu(gf)).sum(dim=(2, 3), keepdim=True)
        pp_map = torch.relu((w_pp * act_f).sum(dim=1))
    layercam = _up_norm(layer_map)
    gradcam = _up_norm(grad_map)
    gradcampp = _up_norm(pp_map)
    spatial_map, es = _energy_map(f_spatial, grads.get("spatial"), device)
    freq_map, ef = _energy_map(freq_proj, grads.get("freq"), device)
    tot = es + ef
    spatial_share = float(es / tot) if tot > 1e-12 else 0.5
    freq_share = float(1.0 - spatial_share)
    cam_list = [("layercam", layercam), ("gradcam", gradcam), ("gradcampp", gradcampp)]
    pairs = {}
    for i in range(len(cam_list)):
        for j in range(i + 1, len(cam_list)):
            n1, c1 = cam_list[i]
            n2, c2 = cam_list[j]
            pairs[f"{n1}_{n2}"] = _pair_metrics(c1, c2)
    pair_vals = list(pairs.values())
    ecs = {
        "pearson": float(np.mean([p["pearson"] for p in pair_vals])) if pair_vals else 0.0,
        "spearman": float(np.mean([p["spearman"] for p in pair_vals])) if pair_vals else 0.0,
        "ssim": float(np.mean([p["ssim"] for p in pair_vals])) if pair_vals else 0.0,
        "top20_iou": float(np.mean([p["top20_iou"] for p in pair_vals])) if pair_vals else 0.0,
        "pairs": pairs,
    }
    mlog = out.get("mask_logits")
    if torch.is_tensor(mlog):
        m = mlog.detach().float()
        if m.dim() == 3:
            m = m.unsqueeze(1)
        if m.shape[-2:] != (224, 224):
            m = F.interpolate(m, size=(224, 224), mode="bilinear", align_corners=False)
        pred_mask = torch.sigmoid(m[:1])[0, 0].cpu().numpy().astype(np.float32)
    else:
        pred_mask = np.zeros((224, 224), dtype=np.float32)
    qpc = acts.get("qpc")
    if torch.is_tensor(qpc):
        q = qpc.detach().float()
        if q.dim() == 3:
            q = q.unsqueeze(0)
        if q.shape[-2:] != (224, 224):
            q = F.interpolate(q, size=(224, 224), mode="bilinear", align_corners=False)
        qpc_np = q[0].cpu().numpy().astype(np.float32)
    else:
        qpc_np = np.zeros((3, 224, 224), dtype=np.float32)
    logits_f = float(logits.detach().float().mean().item())
    prob = float(torch.sigmoid(torch.tensor(logits_f)).item())
    her = out.get("her_global")
    return {
        "layercam": layercam,
        "gradcam": gradcam,
        "gradcampp": gradcampp,
        "spatial_share": spatial_share,
        "freq_share": freq_share,
        "spatial_map": spatial_map,
        "freq_map": freq_map,
        "phda": {
            "spatial_share": spatial_share,
            "freq_share": freq_share,
            "spatial_map": spatial_map,
            "freq_map": freq_map,
        },
        "ecs_methods": ecs,
        "prob": prob,
        "logit": logits_f,
        "her_global": _f(her),
        "pred_mask_224": pred_mask,
        "qpc_map_224": qpc_np,
    }


def compute_mask_cam_alignment(cam_224, pred_mask_224, gt_mask_224=None):
    cam = _fit_map(cam_224)
    pm = _fit_map(pred_mask_224)
    central = _central_mask(cam.shape)
    total = float(cam.sum())
    central_frac = float(cam[central].sum()) / total if total > 1e-12 and central.any() else 0.0
    out = {
        "central_face_frac": central_frac,
        "border_energy_frac": float(1.0 - central_frac),
        "mask_cam_pearson": _pearson(cam, pm),
        "mask_cam_iou_0.5": _iou(cam >= 0.5, pm >= 0.5),
        "mask_cam_dice_0.5": _dice(cam >= 0.5, pm >= 0.5),
        "inside_gt_mask_frac": None,
        "pointing_acc_exact": None,
        "pointing_acc_dilated_3px": None,
        "cam_gt_iou_0.5": None,
    }
    if gt_mask_224 is not None:
        gt = _fit_map(gt_mask_224)
        if float(gt.max()) > 0.5:
            gm = gt >= 0.5
            out["inside_gt_mask_frac"] = float(cam[gm].sum()) / total if total > 1e-12 and gm.any() else 0.0
            yi, xi = np.unravel_index(int(np.argmax(cam)), cam.shape)
            out["pointing_acc_exact"] = 1.0 if bool(gm[yi, xi]) else 0.0
            dil = cv2.dilate(gm.astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1) > 0
            out["pointing_acc_dilated_3px"] = 1.0 if bool(dil[yi, xi]) else 0.0
            out["cam_gt_iou_0.5"] = _iou(cam >= 0.5, gm)
    return out


def compute_deletion_insertion_auc(model, rgb_np, cam_224, device, steps=20):
    img = _rgb_to_tensor(rgb_np, device)
    cam = _fit_map(cam_224)
    flat = img.reshape(1, 3, -1)
    base = flat.mean(dim=2, keepdim=True).expand_as(flat)
    order = np.argsort(cam.ravel())[::-1].copy()
    n = order.size
    del_list = []
    ins_list = []
    for k in range(steps + 1):
        nrep = int(round(float(k) * n / float(steps)))
        if nrep > 0:
            idx = torch.from_numpy(order[:nrep]).long().to(device)
            d = flat.clone()
            d[:, :, idx] = base[:, :, idx]
            ins = base.clone()
            ins[:, :, idx] = flat[:, :, idx]
        else:
            d = flat.clone()
            ins = base.clone()
        del_list.append(d.reshape_as(img))
        ins_list.append(ins.reshape_as(img))
    del_batch = torch.cat(del_list, dim=0)
    ins_batch = torch.cat(ins_list, dim=0)
    del_probs = _predict_probs_batch(model, del_batch, device)
    ins_probs = _predict_probs_batch(model, ins_batch, device)
    dx = 1.0 / float(max(1, steps))
    return {
        "del_auc": float((getattr(np, "trapezoid", None) or np.trapz)(del_probs, dx=dx)),
        "ins_auc": float((getattr(np, "trapezoid", None) or np.trapz)(ins_probs, dx=dx)),
        "del_curve": [float(v) for v in del_probs],
        "ins_curve": [float(v) for v in ins_probs],
    }


def _patch_pixels(grid):
    ps = 224 // int(grid)
    return ps


def compute_faithfulness_correlation(model, rgb_np, cam_224, device, n_subsets=24, grid=8, seed=42):
    img = _rgb_to_tensor(rgb_np, device)
    base = img.mean(dim=(2, 3), keepdim=True).expand_as(img)
    cam = _fit_map(cam_224)
    ps = _patch_pixels(grid)
    patch_attr = cam.reshape(grid, ps, grid, ps).sum(axis=(1, 3)).reshape(-1)
    rng = np.random.default_rng(int(seed))
    n_patches = grid * grid
    masks = []
    chosen_list = []
    for _ in range(int(n_subsets)):
        k = int(rng.integers(1, max(2, n_patches)))
        chosen = rng.choice(n_patches, size=min(k, n_patches), replace=False)
        pm = np.zeros(n_patches, dtype=bool)
        pm[chosen] = True
        pixel = np.kron(pm.reshape(grid, grid), np.ones((ps, ps), dtype=bool))
        masks.append(pixel)
        chosen_list.append(chosen)
    mask_np = np.stack(masks, axis=0)[:, None].repeat(3, axis=1)
    mask_t = torch.from_numpy(mask_np).bool().to(device)
    batch = torch.where(mask_t, base.expand(len(masks), -1, -1, -1), img.expand(len(masks), -1, -1, -1))
    probs = _predict_probs_batch(model, batch, device)
    clean_prob = float(_predict_probs_batch(model, img, device)[0])
    drops = clean_prob - probs
    attr_sums = np.array([float(patch_attr[c].sum()) for c in chosen_list], dtype=np.float64)
    score = _pearson(attr_sums, drops)
    return {
        "mu_f": float(score),
        "pearson": float(score),
        "n_subsets": int(n_subsets),
        "attr_sums": [float(v) for v in attr_sums],
        "prob_drops": [float(v) for v in drops],
    }


def compute_patch_irof(model, rgb_np, cam_224, device, grid=8):
    img = _rgb_to_tensor(rgb_np, device)
    base = img.mean(dim=(2, 3), keepdim=True).expand_as(img)
    cam = _fit_map(cam_224)
    ps = _patch_pixels(grid)
    patch_imp = cam.reshape(grid, ps, grid, ps).mean(axis=(1, 3)).reshape(-1)
    order = np.argsort(patch_imp)[::-1].copy()
    n_patches = int(grid) * int(grid)
    batch = []
    for k in range(n_patches + 1):
        pm = np.zeros(n_patches, dtype=bool)
        if k > 0:
            pm[order[:k]] = True
        pixel = np.kron(pm.reshape(grid, grid), np.ones((ps, ps), dtype=bool))
        pixel_t = torch.from_numpy(pixel).bool().to(device)
        x = torch.where(pixel_t[None, None].expand_as(img), base, img)
        batch.append(x)
    batch_t = torch.cat(batch, dim=0)
    probs = _predict_probs_batch(model, batch_t, device)
    auc = float((getattr(np, "trapezoid", None) or np.trapz)(probs, dx=1.0 / float(max(1, n_patches))))
    return {
        "irof_score": float(1.0 - auc),
        "del_patch_auc": auc,
        "curve": [float(v) for v in probs],
        "order": [int(v) for v in order],
    }


def _mask_dct_tensor(t, keep):
    k = keep.to(device=t.device, dtype=t.dtype)
    if t.dim() >= 2 and t.shape[-2:] == (8, 8):
        return t * k
    if t.dim() >= 1 and t.shape[-1] == 64:
        sh = t.shape
        return (t.reshape(*sh[:-1], 8, 8) * k).reshape(sh)
    if t.dim() >= 1 and t.shape[-1] % 64 == 0 and t.shape[-1] > 0:
        sh = t.shape
        n = sh[-1] // 64
        return (t.reshape(*sh[:-1], n, 8, 8) * k).reshape(sh)
    if t.dim() >= 6 and t.shape[2:4] == (8, 8):
        sh = t.shape
        return (t * k.view(1, 1, 8, 8, 1, 1)).reshape(sh)
    if t.dim() >= 5 and t.shape[2] == 64:
        sh = t.shape
        return (t.reshape(sh[0], sh[1], 8, 8, *sh[3:]) * k.view(1, 1, 8, 8, *([1] * (t.dim() - 4)))).reshape(sh)
    if t.dim() >= 4 and t.shape[1] % 64 == 0 and t.shape[1] >= 64:
        sh = t.shape
        n = sh[1] // 64
        kk = k.view(1, 1, 8, 8, *([1] * (t.dim() - 4)))
        return (t.reshape(sh[0], n, 8, 8, *sh[2:]) * kk).reshape(sh)
    return t


def _mask_dct_rec(o, keep):
    if torch.is_tensor(o):
        return _mask_dct_tensor(o, keep)
    if isinstance(o, tuple):
        return tuple(_mask_dct_rec(v, keep) for v in o)
    if isinstance(o, list):
        return [_mask_dct_rec(v, keep) for v in o]
    if isinstance(o, dict):
        return {k: _mask_dct_rec(v, keep) for k, v in o.items()}
    return o


def compute_dct_band_causality(model, rgb_tensor, device):
    rgb = rgb_tensor.to(device).detach().float()
    if rgb.dim() == 3:
        rgb = rgb.unsqueeze(0)
    if rgb.dim() == 4 and rgb.shape[0] > 1:
        rgb = rgb[:1]
    clean_prob = _predict_prob(model, rgb, device)
    blk = getattr(getattr(model, "preprocessor", None), "block_dct", None)
    if blk is None:
        return {
            "delta_low": 0.0,
            "delta_mid": 0.0,
            "delta_high": 0.0,
            "abs_delta_low": 0.0,
            "abs_delta_mid": 0.0,
            "abs_delta_high": 0.0,
            "clean_prob": clean_prob,
            "masked_probs": {},
        }
    ys, xs = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    s = ys + xs
    bands = {
        "low": (s >= 1) & (s <= 3),
        "mid": (s >= 4) & (s <= 8),
        "high": (s >= 9) & (s <= 14),
    }
    masked = {}
    for name, bmask in bands.items():
        keep = torch.from_numpy((~bmask).astype(np.float32)).to(device)
        def hook(module, inp, out, keep=keep):
            return _mask_dct_rec(out, keep)
        h = blk.register_forward_hook(hook)
        try:
            with torch.no_grad():
                out = model(rgb, compute_mask=False)
        finally:
            h.remove()
        if isinstance(out, dict):
            logits = out.get("logits")
        elif isinstance(out, (tuple, list)):
            logits = out[0]
        else:
            logits = out
        if logits.dim() == 0:
            logits = logits.reshape(1)
        masked[name] = float(torch.sigmoid(logits.float().reshape(-1)).mean().cpu().item())
    delta_low = clean_prob - masked["low"]
    delta_mid = clean_prob - masked["mid"]
    delta_high = clean_prob - masked["high"]
    return {
        "delta_low": float(delta_low),
        "delta_mid": float(delta_mid),
        "delta_high": float(delta_high),
        "abs_delta_low": float(abs(delta_low)),
        "abs_delta_mid": float(abs(delta_mid)),
        "abs_delta_high": float(abs(delta_high)),
        "clean_prob": float(clean_prob),
        "masked_probs": masked,
    }


def _apply_perturbation(rgb, kind, level, seed=42):
    rgb = _rgb_hwc(rgb)
    attempts = [
        lambda: apply_perturbation_rgb(rgb, kind, level),
        lambda: apply_perturbation_rgb(rgb, kind, level, seed),
        lambda: apply_perturbation_rgb(rgb, kind, level=level, seed=seed),
        lambda: apply_perturbation_rgb(rgb, perturbation=kind, level=level, seed=seed),
    ]
    for fn in attempts:
        try:
            res = fn()
            if isinstance(res, (tuple, list)):
                res = res[0]
            if torch.is_tensor(res):
                res = res.detach().cpu().float().numpy()
            arr = np.asarray(res, dtype=np.float32)
            if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
                arr = np.transpose(arr, (1, 2, 0))
            if float(np.nanmax(arr)) > 1.5:
                arr = arr / 255.0
            if arr.shape[0] != 224 or arr.shape[1] != 224:
                arr = cv2.resize(arr, (224, 224), interpolation=cv2.INTER_LINEAR)
            return np.clip(np.nan_to_num(arr, nan=0.0), 0.0, 1.0).astype(np.float32)
        except Exception:
            continue
    rng = np.random.default_rng(int(seed))
    k = str(kind).upper()
    if "GNC" in k or "NOISE" in k:
        sig = 0.1 if int(level) == 3 else (0.05 if int(level) == 2 else 0.02)
        out = rgb + rng.normal(0.0, sig, rgb.shape).astype(np.float32)
    elif "GB" in k or "BLUR" in k:
        kk = 13 if int(level) == 2 else (7 if int(level) == 1 else 21)
        out = cv2.GaussianBlur(rgb, (kk, kk), 0)
    elif "JPEG" in k or "COMP" in k:
        q = 35 if int(level) == 3 else (50 if int(level) == 2 else 75)
        bgr = cv2.cvtColor(np.clip(rgb, 0.0, 1.0), cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", (bgr * 255.0).astype(np.uint8), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            out = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        else:
            out = rgb
    else:
        out = rgb
    return np.clip(np.nan_to_num(out, nan=0.0), 0.0, 1.0).astype(np.float32)


def compute_perturbation_ecs(model, rgb_np, clean_cam, device):
    rgb = _rgb_hwc(rgb_np)
    clean_cam = _fit_map(clean_cam)
    clean_prob = _predict_prob(model, _rgb_to_tensor(rgb, device), device)
    clean_border = float(1.0 - _central_frac(clean_cam))
    specs = {"GNC": 3, "GB": 2, "JPEG": 3}
    out = {"clean_prob": clean_prob}
    for kind, level in specs.items():
        p_rgb = _apply_perturbation(rgb, kind, level, seed=42)
        p_t = _rgb_to_tensor(p_rgb, device)
        res = compute_multi_cam_and_phda(model, p_t, device)
        p_cam = res["layercam"]
        pm = _pair_metrics(clean_cam, p_cam)
        p_border = float(1.0 - _central_frac(p_cam))
        out[kind] = {
            "ecs_ssim": float(pm["ssim"]),
            "ecs_pearson": float(pm["pearson"]),
            "ecs_top20_iou": float(pm["top20_iou"]),
            "border_shift": float(p_border - clean_border),
            "prob_shift": float(res["prob"] - clean_prob),
            "prob": float(res["prob"]),
        }
    return out


def compute_anatomical_evidence(cam_224, pred_mask_224, qpc_map_3ch, her_val, prob):
    cam = _fit_map(cam_224)
    pm = _fit_map(pred_mask_224)
    q = qpc_map_3ch.detach().cpu().float().numpy() if torch.is_tensor(qpc_map_3ch) else np.asarray(qpc_map_3ch, dtype=np.float32)
    while q.ndim > 3:
        q = q[0]
    if q.ndim == 2:
        q = q[None]
    if q.ndim == 3 and q.shape[0] != 3 and q.shape[-1] == 3:
        q = np.transpose(q, (2, 0, 1))
    ch2 = np.zeros((224, 224), dtype=np.float32)
    if q.ndim == 3 and q.shape[0] >= 3:
        c = q[2]
        if c.shape != (224, 224):
            c = cv2.resize(c, (224, 224), interpolation=cv2.INTER_LINEAR)
        ch2 = np.nan_to_num(c.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    cam_total = float(cam.sum())
    regions = {}
    for name, spec in CANONICAL_FACE_REGIONS_224.items():
        if str(name) == "background_border" and spec == (0.0, 1.0, 0.0, 1.0):
            m = ~_region_mask(cam.shape, CANONICAL_FACE_REGIONS_224.get("central_face", (0.36, 0.84, 0.28, 0.72)))
        else:
            m = _region_mask(cam.shape, spec)
        area = float(m.mean()) if cam.size else 0.0
        if m.any():
            cam_share = float(cam[m].sum()) / cam_total if cam_total > 1e-12 else 0.0
            disp = float(np.std(ch2[m]))
            mprob = float(np.mean(pm[m]))
            mean_cam = float(np.mean(cam[m]))
        else:
            cam_share = 0.0
            disp = 0.0
            mprob = 0.0
            mean_cam = 0.0
        regions[str(name)] = {
            "area_frac": area,
            "cam_energy_share": cam_share,
            "mean_cam": mean_cam,
            "qpc_ch2_dispersion": disp,
            "mean_mask_prob": mprob,
        }
    dominant = max(regions.items(), key=lambda kv: kv[1]["cam_energy_share"])[0] if regions else "none"
    return {
        "prob_fake": _f(prob),
        "her_global": _f(her_val),
        "cam_total_energy": cam_total,
        "dominant_region": dominant,
        "regions": regions,
    }


def extract_intrinsic_xai_readout(model):
    out = {}
    fb = getattr(model, "freq_branch", None)
    if fb is not None:
        gate = getattr(fb, "freq_gate_logits", None)
        if gate is None:
            gate = getattr(fb, "freq_gate_8x8", None)
        out["freq_gate_8x8"] = _to_py(gate)
        out["band_scales"] = _to_py(getattr(fb, "band_scales", None))
    else:
        out["freq_gate_8x8"] = None
        out["band_scales"] = None
    pg = getattr(model, "phase_gate", None)
    out["phase_gate_alpha"] = _to_py(getattr(pg, "alpha", None)) if pg is not None else None
    for name in ("dfsc_28", "dfsc_14"):
        blk = getattr(model, name, None)
        if blk is None:
            out[name] = {"gamma_s": None, "gamma_f": None}
        else:
            out[name] = {
                "gamma_s": _to_py(getattr(blk, "gamma_s", None)),
                "gamma_f": _to_py(getattr(blk, "gamma_f", None)),
            }
    return out


def _reset_module(mod):
    for sub in mod.modules():
        did = False
        if hasattr(sub, "reset_parameters"):
            try:
                sub.reset_parameters()
                did = True
            except Exception:
                did = False
        if did:
            continue
        for n, p in sub.named_parameters(recurse=False):
            with torch.no_grad():
                if p.dim() >= 2:
                    torch.nn.init.kaiming_normal_(p, nonlinearity="relu")
                elif "bias" in n:
                    p.zero_()
                else:
                    torch.nn.init.normal_(p, 0.0, 0.02)


def _one_tensor(x, device):
    if torch.is_tensor(x):
        t = x.to(device).detach().float()
    else:
        t = _rgb_to_tensor(x, device)
    if t.dim() == 3:
        t = t.unsqueeze(0)
    elif t.dim() == 4 and t.shape[0] > 1:
        t = t[:1]
    return t


def compute_adebayo_sanity(model, rgb_tensors, device, max_samples=16):
    if torch.is_tensor(rgb_tensors):
        if rgb_tensors.dim() == 3:
            xs = [rgb_tensors]
        else:
            xs = [rgb_tensors[i] for i in range(min(int(rgb_tensors.shape[0]), int(max_samples)))]
    else:
        xs = list(rgb_tensors)[:int(max_samples)]
    xs = [_one_tensor(x, device) for x in xs]
    if not xs:
        return {"n_samples": 0, "stages": {}}
    orig_cams = []
    work_orig = model.eval()
    for x in xs:
        orig_cams.append(compute_multi_cam_and_phda(work_orig, x, device)["layercam"])
    work = copy.deepcopy(model).to(device).eval()
    torch.manual_seed(1234)
    stages = [
        ("classifier", ["classifier"]),
        ("classifier+shared_neck", ["shared_neck"]),
        ("classifier+shared_neck+dfsc_14", ["dfsc_14"]),
    ]
    results = {}
    for stage_name, mods in stages:
        for nm in mods:
            mod = getattr(work, nm, None)
            if mod is not None:
                _reset_module(mod)
        per = []
        for x, oc in zip(xs, orig_cams):
            rc = compute_multi_cam_and_phda(work, x, device)["layercam"]
            per.append({
                "pearson": _pearson(oc, rc),
                "spearman": _spearman(oc, rc),
                "ssim": _ssim(oc, rc),
            })
        results[stage_name] = _mean_metrics(per, ["pearson", "spearman", "ssim"])
    return {"n_samples": len(xs), "stages": results}


def render_xai_panel(
    rgb_np,
    gt_mask,
    pred_mask,
    layercam,
    phda_spatial,
    phda_freq,
    qpc_ch2,
    stability_rgb,
    prob,
    iou,
    dice,
    out_path,
    title="Forensic XAI Panel",
    phda_meta=None,
    failure=False,
):
    rgb = _rgb_hwc(rgb_np)
    gt = np.clip(_fit_map(gt_mask), 0.0, 1.0)
    pm = np.clip(_fit_map(pred_mask), 0.0, 1.0)
    lc = np.clip(_fit_map(layercam), 0.0, 1.0)
    sp = np.clip(_fit_map(phda_spatial), 0.0, 1.0)
    fr = np.clip(_fit_map(phda_freq), 0.0, 1.0)
    if torch.is_tensor(qpc_ch2):
        qpc_ch2 = qpc_ch2.detach().cpu().float().numpy()
    q = np.asarray(qpc_ch2, dtype=np.float32)
    while q.ndim > 2:
        if q.ndim == 3 and q.shape[0] == 3:
            q = q[2]
        elif q.ndim == 3 and q.shape[-1] == 3:
            q = q[..., 2]
        else:
            q = q[0]
    q = _minmax_norm(_fit_map(q))
    if stability_rgb is None:
        s1, s2 = rgb, rgb
    elif isinstance(stability_rgb, dict):
        s1 = _rgb_hwc(stability_rgb.get("clean", rgb))
        s2 = _rgb_hwc(stability_rgb.get("perturbed", stability_rgb.get("noisy", rgb)))
    elif isinstance(stability_rgb, (list, tuple)) and len(stability_rgb) >= 2:
        s1 = _rgb_hwc(stability_rgb[0])
        s2 = _rgb_hwc(stability_rgb[1])
    else:
        s1, s2 = _rgb_hwc(stability_rgb), rgb
    strip = np.concatenate([s1, np.ones((224, 4, 3), dtype=np.float32), s2], axis=1)
    fig = plt.figure(figsize=(24, 5.4), dpi=200)
    gs = fig.add_gridspec(2, 6, height_ratios=[5.0, 1.15], hspace=0.38, wspace=0.30)
    axes = [fig.add_subplot(gs[0, i]) for i in range(6)]
    ax_rgb, ax_gt, ax_pred, ax_lc, ax_phda, ax_qpc = axes
    tag = f"{title} | FAILURE CASE" if failure else title
    ax_rgb.imshow(rgb)
    ax_rgb.set_title(f"{tag}\nRGB | P(fake)={_f(prob):.3f}", fontsize=9)
    ax_rgb.axis("off")
    ax_gt.imshow(gt, cmap="gray", vmin=0.0, vmax=1.0)
    ax_gt.set_title("GT Mask", fontsize=9)
    ax_gt.axis("off")
    ax_pred.imshow(pm, cmap="magma", vmin=0.0, vmax=1.0)
    ax_pred.set_title("Pred Mask", fontsize=9)
    ax_pred.text(0.02, 0.97, f"IoU={_f(iou):.3f}\nDice={_f(dice):.3f}", transform=ax_pred.transAxes,
                 va="top", ha="left", fontsize=8, color="white",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.65, edgecolor="none"))
    ax_pred.axis("off")
    im_lc = ax_lc.imshow(lc, cmap="jet", vmin=0.0, vmax=1.0)
    ax_lc.set_title("LayerCAM", fontsize=9)
    ax_lc.axis("off")
    fig.colorbar(im_lc, ax=ax_lc, fraction=0.046, pad=0.04)
    phda_rgb = np.stack([sp, np.zeros_like(sp), fr], axis=-1)
    ax_phda.imshow(np.clip(phda_rgb, 0.0, 1.0))
    meta = phda_meta if isinstance(phda_meta, dict) else {}
    extra = ""
    if "spatial_share" in meta or "freq_share" in meta:
        extra = f"\nsp={_f(meta.get('spatial_share'), 0.0):.2f} fr={_f(meta.get('freq_share'), 0.0):.2f}"
    ax_phda.set_title(f"PHDA Red=Spatial Blue=Freq{extra}", fontsize=9)
    ax_phda.axis("off")
    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap="RdBu_r")
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax_phda, fraction=0.046, pad=0.04)
    cb.set_label("Spatial red / Freq blue", fontsize=7)
    im_q = ax_qpc.imshow(q, cmap="twilight", vmin=0.0, vmax=1.0)
    ax_qpc.set_title("QPC chromatic dispersion ch2", fontsize=9)
    ax_qpc.axis("off")
    fig.colorbar(im_q, ax=ax_qpc, fraction=0.046, pad=0.04)
    ax_s = fig.add_subplot(gs[1, 5])
    ax_s.imshow(strip, aspect="auto")
    ax_s.set_title("Stability: Clean | Perturbed (GNC)", fontsize=7)
    ax_s.set_xticks([])
    ax_s.set_yticks([])
    for spine in ax_s.spines.values():
        spine.set_visible(False)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _ellipse_mask():
    yy, xx = np.mgrid[0:224, 0:224]
    return (((xx - 112.0) / 56.0) ** 2 + ((yy - 112.0) / 72.0) ** 2 <= 1.0).astype(np.float32)


def _synthetic_sample(seed=42, index=0):
    rng = np.random.default_rng(int(seed) + int(index))
    yy, xx = np.mgrid[0:224, 0:224]
    base = rng.random((224, 224, 3)).astype(np.float32) * 0.55 + 0.2
    glow = np.exp(-((xx - 112.0) ** 2 + (yy - 108.0) ** 2) / (2.0 * 58.0 ** 2)).astype(np.float32)
    base[..., 0] = np.clip(base[..., 0] + 0.25 * glow, 0.0, 1.0)
    base[..., 1] = np.clip(base[..., 1] + 0.08 * glow, 0.0, 1.0)
    mask = _ellipse_mask()
    return {"rgb": np.clip(base, 0.0, 1.0).astype(np.float32), "mask": mask}


def _normalize_sample(sample, seed=42, index=0):
    rgb = None
    mask = None
    if isinstance(sample, dict):
        rgb = sample.get("rgb", sample.get("image", sample.get("img")))
        mask = sample.get("mask", sample.get("gt_mask", sample.get("target_mask")))
    elif isinstance(sample, (tuple, list)):
        if len(sample) > 0:
            rgb = sample[0]
        if len(sample) > 1:
            mask = sample[1]
    else:
        rgb = getattr(sample, "rgb", None) or getattr(sample, "image", None)
        mask = getattr(sample, "mask", None) or getattr(sample, "gt_mask", None)
    if rgb is None:
        return _synthetic_sample(seed, index)
    rgb_arr = _rgb_hwc(rgb)
    if mask is None:
        m = _ellipse_mask()
    else:
        if torch.is_tensor(mask):
            mask = mask.detach().cpu().float().numpy()
        m = np.asarray(mask, dtype=np.float32).squeeze()
        if m.ndim > 2:
            m = m[0] if m.shape[0] == 1 else m[..., 0]
        if m.ndim != 2:
            m = _ellipse_mask()
        if float(np.nanmax(m)) > 1.5:
            m = m / 255.0
        if m.shape != (224, 224):
            m = cv2.resize(m, (224, 224), interpolation=cv2.INTER_NEAREST)
        m = (np.nan_to_num(m, nan=0.0) > 0.5).astype(np.float32)
        if float(m.sum()) <= 0.0:
            m = _ellipse_mask()
        m = m.astype(np.float32)
    return {"rgb": rgb_arr, "mask": m}


def _smoke_samples(n, seed, processed_root):
    ds = None
    attempts = [
        lambda: SyntheticSmokeDatasetV3(),
        lambda: SyntheticSmokeDatasetV3(processed_root=processed_root),
        lambda: SyntheticSmokeDatasetV3(root=processed_root),
        lambda: SyntheticSmokeDatasetV3(processed_root),
    ]
    for fn in attempts:
        try:
            ds = fn()
            break
        except Exception:
            ds = None
    out = []
    if ds is not None:
        try:
            count = min(int(n), len(ds))
            for i in range(count):
                out.append(_normalize_sample(ds[i], seed, i))
        except Exception:
            out = []
    while len(out) < int(n):
        out.append(_synthetic_sample(seed, len(out)))
    return out


XAI_GROUPS = ("real", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")


def _load_real_samples(processed_root, samples_per_group, seed, device):
    """Seeded sample of FF++ c23 test frames: `samples_per_group` videos per group (real and the
    four manipulations), one random frame per video. Raises instead of falling back to synthetic
    images, and keeps real faces' empty masks (no pseudo ground truth)."""
    root = processed_root or get_processed_v3_root()
    items, meta = load_ffpp_v3_items(split="test", compressions=("c23",), processed_root=root)
    if not items:
        raise RuntimeError(f"XAI: no FF++ c23 test frames loaded ({meta.get('reason', meta)})")
    by_group = {}
    for item in items:
        group = "real" if int(item.get("label", 0)) == 0 else str(item.get("manipulation", ""))
        by_group.setdefault(group, {}).setdefault(str(item.get("video_id", "")), []).append(item)
    rng = random.Random(int(seed))
    chosen = []
    for group in XAI_GROUPS:
        videos = by_group.get(group)
        if not videos:
            raise RuntimeError(f"XAI: no FF++ c23 test frames for group {group!r}")
        video_ids = sorted(videos)
        rng.shuffle(video_ids)
        for video_id in video_ids[: int(samples_per_group)]:
            frames = sorted(videos[video_id], key=lambda it: int(it.get("frame_index", 0)))
            chosen.append((group, rng.choice(frames)))
    ds = UnifiedForensicsDatasetV3(
        items=[item for _, item in chosen],
        target_size=224,
        is_train=False,
        sbi_mode="none",
        sbi_prob=0.0,
        include_nt_mask=True,
    )
    out = []
    for i, (group, item) in enumerate(chosen):
        sample = ds[i]
        mask = sample["mask"].detach().cpu().numpy().astype(np.float32).squeeze()
        out.append({
            "rgb": _rgb_hwc(sample["rgb"]),
            "mask": (mask > 0.5).astype(np.float32),
            "meta": {
                "group": group,
                "label": int(sample["label"]),
                "manipulation": str(sample["manipulation"]),
                "video_id": str(sample["video_id"]),
                "frame_index": int(sample["frame_index"]),
                "rgb_path": str(sample["rgb_path"]),
                "has_mask": bool(sample["has_mask"]) and float(mask.sum()) > 0,
            },
        })
    print(f"XAI: {len(out)} FF++ c23 test frames ({int(samples_per_group)} videos x {len(XAI_GROUPS)} groups)")
    return out


def _load_model(checkpoint, ablation, device):
    attempts = [
        lambda: load_model_v3("phdnet", ablation or "full", checkpoint, device),
        lambda: load_model_v3(checkpoint, ablation=ablation, device=device),
        lambda: load_model_v3(checkpoint, ablation=ablation),
        lambda: load_model_v3(checkpoint, device=device),
        lambda: load_model_v3(checkpoint, ablation, device),
        lambda: load_model_v3(checkpoint),
    ]
    last = None
    for fn in attempts:
        try:
            m = fn()
            if isinstance(m, (tuple, list)):
                m = m[0]
            return m.to(device).eval()
        except Exception as exc:
            last = exc
    raise last


def _make_model(args, device):
    if getattr(args, "checkpoint", None):
        return _load_model(args.checkpoint, getattr(args, "ablation", None), device)
    ablation = getattr(args, "ablation", None)
    attempts = []
    if ablation:
        attempts.extend([
            lambda: PHDNet(ablation=ablation),
            lambda: PHDNet(ablation),
        ])
    attempts.append(lambda: PHDNet())
    last = None
    for fn in attempts:
        try:
            return fn().to(device).eval()
        except Exception as exc:
            last = exc
    raise last


def _mask_badge(pred_mask, gt_mask, align):
    gt = _fit_map(gt_mask)
    pm = _fit_map(pred_mask)
    if float(gt.max()) > 0.5:
        return _iou(pm >= 0.5, gt >= 0.5), _dice(pm >= 0.5, gt >= 0.5)
    return float(align.get("mask_cam_iou_0.5", 0.0)), float(align.get("mask_cam_dice_0.5", 0.0))


def _aggregate(entries):
    paths = {
        "del_auc": ("deletion_insertion", "del_auc"),
        "ins_auc": ("deletion_insertion", "ins_auc"),
        "mu_f": ("faithfulness_correlation", "mu_f"),
        "irof_score": ("patch_irof", "irof_score"),
        "dct_abs_delta_low": ("dct_band_causality", "abs_delta_low"),
        "dct_abs_delta_mid": ("dct_band_causality", "abs_delta_mid"),
        "dct_abs_delta_high": ("dct_band_causality", "abs_delta_high"),
        "spatial_share": ("multi_cam_phda", "spatial_share"),
        "freq_share": ("multi_cam_phda", "freq_share"),
        "mask_cam_pearson": ("mask_cam_alignment", "mask_cam_pearson"),
        "mask_cam_iou_0.5": ("mask_cam_alignment", "mask_cam_iou_0.5"),
        "mask_cam_dice_0.5": ("mask_cam_alignment", "mask_cam_dice_0.5"),
        "central_face_frac": ("mask_cam_alignment", "central_face_frac"),
        "border_energy_frac": ("mask_cam_alignment", "border_energy_frac"),
        "ecs_pearson": ("multi_cam_phda", "ecs_methods", "pearson"),
        "ecs_ssim": ("multi_cam_phda", "ecs_methods", "ssim"),
        "ecs_top20_iou": ("multi_cam_phda", "ecs_methods", "top20_iou"),
    }
    out = {}
    for key, path in paths.items():
        vals = []
        for e in entries:
            cur = e
            ok = True
            for p in path:
                if isinstance(cur, dict) and p in cur:
                    cur = cur[p]
                else:
                    ok = False
                    break
            if ok and cur is not None:
                v = _f(cur, float("nan"))
                if np.isfinite(v):
                    vals.append(v)
        out[key] = float(np.mean(vals)) if vals else 0.0
    return out


def _run_suite(model, samples, device, out_dir, title_prefix, smoke=False):
    os.makedirs(out_dir, exist_ok=True)
    panels_dir = os.path.join(out_dir, "panels")
    os.makedirs(panels_dir, exist_ok=True)
    entries = []
    cards = []
    panels = []
    for idx, sample in enumerate(samples):
        rgb_np = sample["rgb"]
        gt = sample["mask"]
        rgb_t = _rgb_to_tensor(rgb_np, device)
        cam_out = compute_multi_cam_and_phda(model, rgb_t, device)
        cam = cam_out["layercam"]
        pred = cam_out["pred_mask_224"]
        align = compute_mask_cam_alignment(cam, pred, gt)
        delins = compute_deletion_insertion_auc(model, rgb_np, cam, device)
        muf = compute_faithfulness_correlation(model, rgb_np, cam, device)
        irof = compute_patch_irof(model, rgb_np, cam, device)
        dct = compute_dct_band_causality(model, rgb_t, device)
        pert = compute_perturbation_ecs(model, rgb_np, cam, device)
        qpc = cam_out["qpc_map_224"]
        qpc_ch2 = qpc[2] if qpc.shape[0] >= 3 else qpc[0]
        evidence = compute_anatomical_evidence(cam, pred, qpc, cam_out["her_global"], cam_out["prob"])
        card = {"sample_index": idx}
        card.update(evidence)
        cards.append(card)
        entry = {
            "index": idx,
            "meta": sample.get("meta"),
            "multi_cam_phda": {
                "ecs_methods": cam_out["ecs_methods"],
                "spatial_share": cam_out["spatial_share"],
                "freq_share": cam_out["freq_share"],
                "prob": cam_out["prob"],
                "her_global": cam_out["her_global"],
            },
            "mask_cam_alignment": align,
            "deletion_insertion": delins,
            "faithfulness_correlation": muf,
            "patch_irof": irof,
            "dct_band_causality": dct,
            "perturbation_ecs": pert,
        }
        entries.append(entry)
        if smoke or idx < 8:
            stable_rgb = _apply_perturbation(rgb_np, "GNC", 3, seed=42)
            badge_iou, badge_dice = _mask_badge(pred, gt, align)
            pname = "smoke_panel.png" if smoke else f"sample_{idx:04d}.png"
            ppath = os.path.join(panels_dir, pname)
            title = f"{title_prefix} | Sample {idx}" if title_prefix else f"Sample {idx}"
            render_xai_panel(
                rgb_np,
                gt,
                pred,
                cam,
                cam_out["spatial_map"],
                cam_out["freq_map"],
                qpc_ch2,
                [rgb_np, stable_rgb],
                cam_out["prob"],
                badge_iou,
                badge_dice,
                ppath,
                title=title,
                phda_meta={"spatial_share": cam_out["spatial_share"], "freq_share": cam_out["freq_share"]},
            )
            panels.append(ppath)
    rgb_tensors = [_rgb_to_tensor(s["rgb"], device) for s in samples]
    intrinsic = extract_intrinsic_xai_readout(model)
    sanity = compute_adebayo_sanity(model, rgb_tensors, device, max_samples=min(len(rgb_tensors), 16))
    report = {
        "metadata": {
            "smoke_test": bool(smoke),
            "num_samples": len(samples),
            "device": str(device),
            "title_prefix": title_prefix,
            "project_root": str(PROJECT_ROOT),
        },
        "samples": entries,
        "aggregate": _aggregate(entries),
        "intrinsic_readout": intrinsic,
        "adebayo_sanity": sanity,
        "panels": panels,
    }
    _write_json(os.path.join(out_dir, "xai_report_v3.json"), report)
    _write_json(os.path.join(out_dir, "forensic_evidence_cards.json"), {"cards": cards})
    return report


def main():
    parser = argparse.ArgumentParser(description="PHD-Net V3 Forensic XAI Diagnostic Suite")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--ablation", default=None)
    parser.add_argument("--processed_root", default=None)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--samples_per_group", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--title_prefix", default="PHD-Net V3")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke_test", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    model = _make_model(args, device)
    processed_root = args.processed_root or get_processed_v3_root()
    out_dir = args.out_dir or os.path.join(get_outputs_v3_root(), "xai_v3")
    if args.smoke_test:
        samples = _smoke_samples(1, int(args.seed), processed_root)
        _run_suite(model, samples, device, out_dir, args.title_prefix, smoke=True)
    else:
        samples = _load_real_samples(processed_root, int(args.samples_per_group), int(args.seed), device)
        _run_suite(model, samples, device, out_dir, args.title_prefix, smoke=False)
    print("OK")


if __name__ == "__main__":
    main()
