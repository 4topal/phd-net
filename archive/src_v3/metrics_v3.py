import math
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm, wilcoxon
from sklearn.metrics import (
    average_precision_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)


def _as_1d_float(x):
    return np.asarray(x, dtype=np.float64).ravel()


def _finite_mask(x):
    if x.dtype.kind in "fc":
        return np.isfinite(x)
    return np.ones(x.shape, dtype=bool)


def _clean_pairs(y_true, y_scores):
    y = _as_1d_float(y_true)
    s = _as_1d_float(y_scores)
    mask = np.isfinite(y) & np.isfinite(s)
    return y[mask], s[mask]


def _sigmoid(z):
    z = np.atleast_1d(np.asarray(z, dtype=np.float64))
    out = np.empty(z.shape, dtype=np.float64)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _fpr_key(target):
    text = "{:.0e}".format(float(target))
    parts = text.split("e")
    mant = parts[0]
    exp = parts[1] if len(parts) > 1 else "0"
    sign = ""
    if exp and (exp[0] == "+" or exp[0] == "-"):
        sign = exp[0]
        exp = exp[1:]
    while len(exp) > 1 and exp[0] == "0":
        exp = exp[1:]
    return "tpr_at_fpr_" + mant + "e" + sign + exp


def _interp_tpr_at_fpr(fpr, tpr, target):
    fpr = np.asarray(fpr, dtype=np.float64)
    tpr = np.asarray(tpr, dtype=np.float64)
    if fpr.size == 0:
        return float("nan")
    if target <= fpr[0]:
        return float(tpr[0])
    if target >= fpr[-1]:
        return float(tpr[-1])
    idx = int(np.searchsorted(fpr, target, side="left"))
    if fpr[idx] == target:
        j = idx
        while j + 1 < fpr.size and fpr[j + 1] == target:
            j += 1
        return float(tpr[j])
    f1v = fpr[idx - 1]
    f2v = fpr[idx]
    w = (target - f1v) / (f2v - f1v)
    return float(tpr[idx - 1] + w * (tpr[idx] - tpr[idx - 1]))


def _subsample_curve(arr, max_points=512):
    values = np.asarray(arr, dtype=np.float64).ravel()
    if values.shape[0] <= max_points:
        return values.astype(np.float32)
    idx = np.round(np.linspace(0, values.shape[0] - 1, max_points)).astype(np.int64)
    idx = np.unique(idx)
    return values[idx].astype(np.float32)


def _threshold_metrics(y_true, y_probs, threshold):
    y = np.asarray(y_true, dtype=np.int64).ravel()
    p = np.asarray(y_probs, dtype=np.float64).ravel()
    if y.shape[0] == 0:
        return {
            "acc": float("nan"),
            "balanced_acc": float("nan"),
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "specificity": 0.0,
            "mcc": 0.0,
            "tp": 0,
            "fp": 0,
            "tn": 0,
            "fn": 0,
        }
    pred = (p >= float(threshold)).astype(np.int64)
    tp = int(np.count_nonzero((pred == 1) & (y == 1)))
    fp = int(np.count_nonzero((pred == 1) & (y == 0)))
    tn = int(np.count_nonzero((pred == 0) & (y == 0)))
    fn = int(np.count_nonzero((pred == 0) & (y == 1)))
    n_total = int(y.shape[0])
    acc = (tp + tn) / n_total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    balanced = 0.5 * (recall + specificity)
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mcc_num = tp * tn - fp * fn
    mcc_den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = mcc_num / mcc_den if mcc_den > 0.0 else 0.0
    return {
        "acc": float(acc),
        "balanced_acc": float(balanced),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": float(specificity),
        "mcc": float(mcc),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def compute_eer(y_true, y_scores) -> Tuple[float, float]:
    y, s = _clean_pairs(y_true, y_scores)
    y = (y >= 0.5).astype(np.int64)
    if y.shape[0] < 2 or np.unique(y).shape[0] < 2:
        return float("nan"), float("nan")
    fpr, tpr, thresholds = roc_curve(y, s, drop_intermediate=False)
    fnr = 1.0 - tpr
    diff = fpr - fnr
    above = np.nonzero(diff >= 0.0)[0]
    if above.shape[0] == 0:
        i = int(np.argmin(np.abs(diff)))
        thr = float(thresholds[i])
        if not np.isfinite(thr):
            finite = thresholds[np.isfinite(thresholds)]
            thr = float(np.max(finite)) if finite.shape[0] else 0.5
        return float(fpr[i]), thr
    i = int(above[0])
    if i == 0:
        thr = float(thresholds[0])
        if not np.isfinite(thr):
            finite = thresholds[np.isfinite(thresholds)]
            thr = float(np.max(finite)) if finite.shape[0] else 0.5
        return float(fpr[0]), thr
    d1 = float(diff[i - 1])
    d2 = float(diff[i])
    denom = d1 - d2
    t = 0.0 if denom == 0.0 else d1 / denom
    eer = float(fpr[i - 1] + t * (fpr[i] - fpr[i - 1]))
    if np.isfinite(thresholds[i - 1]) and np.isfinite(thresholds[i]):
        thr = float(thresholds[i - 1] + t * (thresholds[i] - thresholds[i - 1]))
    elif np.isfinite(thresholds[i]):
        thr = float(thresholds[i])
    elif np.isfinite(thresholds[i - 1]):
        thr = float(thresholds[i - 1])
    else:
        thr = 0.5
    return eer, thr


def compute_tpr_at_fpr(y_true, y_scores, fpr_targets=(0.10, 0.05, 0.01, 0.001)) -> Dict[str, float]:
    targets = [float(t) for t in fpr_targets]
    out = {}
    y, s = _clean_pairs(y_true, y_scores)
    y = (y >= 0.5).astype(np.int64)
    if y.shape[0] < 2 or np.unique(y).shape[0] < 2:
        for t in targets:
            out[_fpr_key(t)] = float("nan")
        return out
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    for t in targets:
        out[_fpr_key(t)] = _interp_tpr_at_fpr(fpr, tpr, t)
    return out


def compute_calibration_metrics(y_true, y_probs, n_bins=15) -> Dict[str, Any]:
    n_bins = max(1, int(n_bins))
    centers = (np.arange(n_bins, dtype=np.float64) + 0.5) / float(n_bins)
    bin_acc = np.zeros(n_bins, dtype=np.float64)
    bin_conf = np.zeros(n_bins, dtype=np.float64)
    bin_count = np.zeros(n_bins, dtype=np.float64)
    y, p = _clean_pairs(y_true, y_probs)
    if y.shape[0] == 0:
        return {
            "log_loss": float("nan"),
            "brier_score": float("nan"),
            "ece": float("nan"),
            "mce": float("nan"),
            "bin_centers": centers,
            "bin_acc": bin_acc,
            "bin_conf": bin_conf,
            "bin_count": bin_count,
        }
    p = np.clip(p, 0.0, 1.0)
    clipped = np.clip(p, 1e-7, 1.0 - 1e-7)
    log_loss = float(-np.mean(y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped)))
    brier = float(np.mean((p - y) ** 2))
    idx = np.clip(np.floor(p * n_bins).astype(np.int64), 0, n_bins - 1)
    counts = np.bincount(idx, minlength=n_bins).astype(np.float64)
    sum_y = np.bincount(idx, weights=y, minlength=n_bins)
    sum_p = np.bincount(idx, weights=p, minlength=n_bins)
    nonzero = counts > 0
    bin_acc[nonzero] = sum_y[nonzero] / counts[nonzero]
    bin_conf[nonzero] = sum_p[nonzero] / counts[nonzero]
    bin_count = counts
    gap = np.abs(bin_acc - bin_conf)
    ece = float(np.sum(counts * gap) / float(y.shape[0]))
    mce = float(np.max(gap[nonzero])) if np.any(nonzero) else 0.0
    return {
        "log_loss": log_loss,
        "brier_score": brier,
        "ece": ece,
        "mce": mce,
        "bin_centers": centers,
        "bin_acc": bin_acc,
        "bin_conf": bin_conf,
        "bin_count": bin_count,
    }


def fit_temperature_scaling(y_true, logits) -> float:
    y = _as_1d_float(y_true)
    z = _as_1d_float(logits)
    mask = np.isfinite(y) & np.isfinite(z)
    y = y[mask]
    z = z[mask]
    if y.shape[0] < 2 or np.all(z == z[0]):
        return 1.0

    def nll(temp):
        probs = np.clip(_sigmoid(z / max(float(temp), 1e-12)), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs)))

    try:
        result = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
        temp = float(result.x)
    except Exception:
        return 1.0
    if not math.isfinite(temp):
        return 1.0
    return float(np.clip(temp, 0.05, 10.0))


def find_val_thresholds(y_true, y_probs) -> Dict[str, float]:
    out = {"youden_thresh": 0.5, "eer_thresh": 0.5, "f1_opt_thresh": 0.5}
    y, p = _clean_pairs(y_true, y_probs)
    y = (y >= 0.5).astype(np.int64)
    if y.shape[0] < 2 or np.unique(y).shape[0] < 2:
        return out
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    j = tpr - fpr
    valid = np.isfinite(thresholds)
    if np.any(valid):
        youden = float(thresholds[valid][int(np.argmax(j[valid]))])
    else:
        youden = 0.5
    out["youden_thresh"] = float(np.clip(np.nan_to_num(youden, nan=0.5, posinf=0.95, neginf=0.05), 0.05, 0.95))
    eer_thr = compute_eer(y, p)[1]
    out["eer_thresh"] = float(np.clip(np.nan_to_num(eer_thr, nan=0.5, posinf=0.95, neginf=0.05), 0.05, 0.95))
    prec, rec, thr = precision_recall_curve(y, p)
    if thr.shape[0] > 0:
        f1 = np.zeros(prec.shape[0], dtype=np.float64)
        denom = prec + rec
        ok = denom > 0
        f1[ok] = 2.0 * prec[ok] * rec[ok] / denom[ok]
        k = int(np.argmax(f1[: thr.shape[0]]))
        f1_thr = float(thr[k])
    else:
        f1_thr = 0.5
    out["f1_opt_thresh"] = float(np.clip(np.nan_to_num(f1_thr, nan=0.5, posinf=0.95, neginf=0.05), 0.05, 0.95))
    return out


def compute_binary_metrics(
    y_true,
    y_probs,
    logits=None,
    val_thresh=0.5,
    eer_thresh=None,
    temperature=None,
    return_curves=False,
) -> Dict[str, Any]:
    y = _as_1d_float(y_true)
    p = _as_1d_float(y_probs)
    if logits is not None:
        lg = _as_1d_float(logits)
        if lg.shape[0] != y.shape[0]:
            raise ValueError("logits length mismatch")
    else:
        lg = None
    if lg is None:
        mask = np.isfinite(y) & np.isfinite(p)
    else:
        mask = np.isfinite(y) & np.isfinite(p) & np.isfinite(lg)
    y = y[mask]
    p = p[mask]
    if lg is not None:
        lg = lg[mask]
    yint = (y >= 0.5).astype(np.int64)
    n = int(yint.shape[0])
    n_fake = int(np.count_nonzero(yint == 1))
    n_real = n - n_fake
    both_classes = n_fake > 0 and n_real > 0
    metrics = {
        "n_samples": n,
        "n_real": n_real,
        "n_fake": n_fake,
        "real_ratio": float(n_real / n) if n > 0 else float("nan"),
    }
    if both_classes:
        metrics["auc"] = float(roc_auc_score(yint, p))
        metrics["ap"] = float(average_precision_score(yint, p))
    else:
        metrics["auc"] = float("nan")
        metrics["ap"] = float("nan")
    eer, eer_thr = compute_eer(yint, p)
    metrics["eer"] = eer
    metrics["eer_threshold_internal"] = eer_thr
    metrics["tpr_at_fpr"] = compute_tpr_at_fpr(yint, p)
    cal = compute_calibration_metrics(yint, p)
    calibration = {
        "log_loss": cal["log_loss"],
        "brier_score": cal["brier_score"],
        "ece": cal["ece"],
        "mce": cal["mce"],
    }
    if lg is not None and temperature is not None and float(temperature) > 0.0 and lg.shape[0] == n:
        p_cal = _sigmoid(lg / float(temperature))
        cal_cal = compute_calibration_metrics(yint, p_cal)
        calibration["calibrated_log_loss"] = cal_cal["log_loss"]
        calibration["calibrated_ece"] = cal_cal["ece"]
    metrics["calibration"] = calibration
    metrics["at_0.50"] = _threshold_metrics(yint, p, 0.5)
    at_val = {"threshold": float(val_thresh)}
    at_val.update(_threshold_metrics(yint, p, val_thresh))
    metrics["at_val_thresh"] = at_val
    if eer_thresh is not None:
        at_eer = {"threshold": float(eer_thresh)}
        at_eer.update(_threshold_metrics(yint, p, eer_thresh))
        metrics["at_eer_thresh"] = at_eer
    if return_curves:
        empty_keys = ("roc_fpr", "roc_tpr", "roc_thresholds", "pr_precision", "pr_recall")
        if not both_classes:
            metrics["curves"] = {k: np.zeros(0, dtype=np.float32) for k in empty_keys}
        else:
            fpr, tpr, thr = roc_curve(yint, p, drop_intermediate=False)
            prec, rec, _ = precision_recall_curve(yint, p)
            metrics["curves"] = {
                "roc_fpr": _subsample_curve(fpr),
                "roc_tpr": _subsample_curve(tpr),
                "roc_thresholds": _subsample_curve(thr),
                "pr_precision": _subsample_curve(prec),
                "pr_recall": _subsample_curve(rec),
            }
    return metrics


def _group_max(values, group_inv, n_groups):
    values = np.asarray(values, dtype=np.float64)
    group_inv = np.asarray(group_inv, dtype=np.int64)
    order = np.lexsort((values, group_inv))
    sv = values[order]
    sg = group_inv[order]
    counts = np.bincount(group_inv, minlength=n_groups)
    ends = np.cumsum(counts) - 1
    valid = counts > 0
    out = np.zeros(n_groups, dtype=np.float64)
    out[sg[ends[valid]]] = sv[ends[valid]]
    return out


def _group_median(values, group_inv, n_groups):
    values = np.asarray(values, dtype=np.float64)
    group_inv = np.asarray(group_inv, dtype=np.int64)
    order = np.lexsort((values, group_inv))
    sv = values[order]
    sg = group_inv[order]
    counts = np.bincount(group_inv, minlength=n_groups).astype(np.int64)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    mid = starts + counts // 2
    out = np.zeros(n_groups, dtype=np.float64)
    odd = (counts % 2) == 1
    valid = counts > 0
    sel_odd = odd & valid
    out[sg[mid[sel_odd]]] = sv[mid[sel_odd]]
    sel_even = (~odd) & valid
    lo = mid[sel_even] - 1
    out[sg[lo]] = 0.5 * (sv[lo] + sv[mid[sel_even]])
    return out


def aggregate_video_scores(
    video_ids,
    y_true,
    y_probs,
    logits=None,
    frame_indices=None,
    multi_face_max=False,
) -> Dict[str, Any]:
    vid = np.asarray(video_ids).ravel()
    y = _as_1d_float(y_true)
    p = _as_1d_float(y_probs)
    if logits is not None:
        lg = _as_1d_float(logits)
        if lg.shape[0] != y.shape[0]:
            raise ValueError("logits length mismatch")
    else:
        lg = None
    if vid.shape[0] != y.shape[0]:
        raise ValueError("video_ids length mismatch")
    if frame_indices is not None:
        fr = np.asarray(frame_indices).ravel()
        if fr.shape[0] != y.shape[0]:
            raise ValueError("frame_indices length mismatch")
        if fr.dtype.kind in "fc":
            fr = np.nan_to_num(fr.astype(np.float64), nan=-1.0)
            fr = np.rint(fr).astype(np.int64)
        else:
            fr = fr.astype(np.int64)
    else:
        fr = None
    if lg is None:
        mask = np.isfinite(y) & np.isfinite(p)
    else:
        mask = np.isfinite(y) & np.isfinite(p) & np.isfinite(lg)
    vid = vid[mask]
    y = y[mask]
    p = p[mask]
    if lg is not None:
        lg = lg[mask]
    if fr is not None:
        fr = fr[mask]
    if y.shape[0] == 0:
        return {
            "video_ids": np.empty(0, dtype=vid.dtype),
            "y_true": np.empty(0, dtype=np.int64),
            "probs_mean": np.empty(0, dtype=np.float64),
            "probs_median": np.empty(0, dtype=np.float64),
            "logits_mean": None if lg is None else np.empty(0, dtype=np.float64),
            "frames_per_video": np.empty(0, dtype=np.int64),
        }
    uniq, inv = np.unique(vid, return_inverse=True)
    inv = np.asarray(inv, dtype=np.int64).ravel()
    n_vid = int(uniq.shape[0])
    if multi_face_max and fr is not None:
        pair = np.stack([inv, fr], axis=1)
        pair_uniq, pair_inv = np.unique(pair, axis=0, return_inverse=True)
        pair_inv = np.asarray(pair_inv, dtype=np.int64).ravel()
        n_pairs = int(pair_uniq.shape[0])
        pair_vid = pair_uniq[:, 0].astype(np.int64)
        p_pair = _group_max(p, pair_inv, n_pairs)
        y_pair = _group_max(y, pair_inv, n_pairs)
        l_pair = _group_max(lg, pair_inv, n_pairs) if lg is not None else None
        y_vid = _group_max(y_pair, pair_vid, n_vid)
        frames = np.bincount(pair_vid, minlength=n_vid).astype(np.int64)
        probs_mean = np.bincount(pair_vid, weights=p_pair, minlength=n_vid) / np.maximum(frames, 1)
        probs_median = _group_median(p_pair, pair_vid, n_vid)
        logits_mean = None
        if l_pair is not None:
            logits_mean = np.bincount(pair_vid, weights=l_pair, minlength=n_vid) / np.maximum(frames, 1)
    else:
        y_vid = _group_max(y, inv, n_vid)
        frames = np.bincount(inv, minlength=n_vid).astype(np.int64)
        probs_mean = np.bincount(inv, weights=p, minlength=n_vid) / np.maximum(frames, 1)
        probs_median = _group_median(p, inv, n_vid)
        logits_mean = None
        if lg is not None:
            logits_mean = np.bincount(inv, weights=lg, minlength=n_vid) / np.maximum(frames, 1)
    return {
        "video_ids": uniq,
        "y_true": (y_vid > 0.0).astype(np.int64),
        "probs_mean": probs_mean,
        "probs_median": probs_median,
        "logits_mean": logits_mean,
        "frames_per_video": frames,
    }


def compute_video_metrics(
    video_ids,
    y_true,
    y_probs,
    logits=None,
    frame_indices=None,
    multi_face_max=False,
    val_thresh=0.5,
    eer_thresh=None,
    temperature=None,
    return_curves=False,
) -> Dict[str, Any]:
    agg = aggregate_video_scores(
        video_ids,
        y_true,
        y_probs,
        logits=logits,
        frame_indices=frame_indices,
        multi_face_max=multi_face_max,
    )
    yv = agg["y_true"]
    pmean = agg["probs_mean"]
    pmed = agg["probs_median"]
    lmean = agg["logits_mean"]
    frames = agg["frames_per_video"]
    n_videos = int(yv.shape[0])
    mean_frames = float(np.mean(frames)) if frames.shape[0] > 0 else float("nan")
    mean_pooling = compute_binary_metrics(
        yv,
        pmean,
        logits=lmean,
        val_thresh=val_thresh,
        eer_thresh=eer_thresh,
        temperature=temperature,
        return_curves=return_curves,
    )
    median_pooling = {}
    if n_videos > 0 and np.unique(yv).shape[0] > 1:
        median_pooling["auc"] = float(roc_auc_score(yv, pmed))
        median_pooling["eer"] = float(compute_eer(yv, pmed)[0])
        median_pooling["ap"] = float(average_precision_score(yv, pmed))
        tm = _threshold_metrics(yv, pmed, 0.5)
        median_pooling["acc_at_0.50"] = tm["acc"]
        median_pooling["f1_at_0.50"] = tm["f1"]
    else:
        median_pooling = {
            "auc": float("nan"),
            "eer": float("nan"),
            "ap": float("nan"),
            "acc_at_0.50": float("nan"),
            "f1_at_0.50": float("nan"),
        }
    return {
        "n_videos": n_videos,
        "mean_frames_per_video": mean_frames,
        "mean_pooling": mean_pooling,
        "median_pooling": median_pooling,
    }


def compute_ssim_2d(pred_map, target_map) -> float:
    a = np.asarray(pred_map, dtype=np.float64)
    b = np.asarray(target_map, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("pred_map and target_map must share the same shape")
    a = np.squeeze(a)
    b = np.squeeze(b)
    if a.ndim == 3:
        a = np.mean(a, axis=2)
        b = np.mean(b, axis=2)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        raise ValueError("compute_ssim_2d expects single 2D maps of equal shape")
    a = np.nan_to_num(np.clip(a, 0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)
    b = np.nan_to_num(np.clip(b, 0.0, 1.0), nan=0.0, posinf=1.0, neginf=0.0)
    if a.shape[0] < 1 or a.shape[1] < 1:
        return float("nan")
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    kernel_1d = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel_1d, kernel_1d)
    mu_a = cv2.filter2D(a, cv2.CV_64F, window, borderType=cv2.BORDER_REFLECT_101)
    mu_b = cv2.filter2D(b, cv2.CV_64F, window, borderType=cv2.BORDER_REFLECT_101)
    mu_a_sq = mu_a * mu_a
    mu_b_sq = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sigma_a_sq = cv2.filter2D(a * a, cv2.CV_64F, window, borderType=cv2.BORDER_REFLECT_101) - mu_a_sq
    sigma_b_sq = cv2.filter2D(b * b, cv2.CV_64F, window, borderType=cv2.BORDER_REFLECT_101) - mu_b_sq
    sigma_ab = cv2.filter2D(a * b, cv2.CV_64F, window, borderType=cv2.BORDER_REFLECT_101) - mu_ab
    numerator = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    denominator = (mu_a_sq + mu_b_sq + c1) * (sigma_a_sq + sigma_b_sq + c2)
    ssim_map = numerator / np.maximum(denominator, 1e-15)
    value = float(np.mean(ssim_map))
    return value if math.isfinite(value) else float("nan")


def compute_pixel_localization_metrics(
    pred_probs,
    target_masks,
    is_fake_flags=None,
    threshold=0.5,
) -> Dict[str, Any]:
    preds = np.asarray(pred_probs, dtype=np.float32)
    masks = np.asarray(target_masks)
    mb = masks if masks.dtype == bool else masks > 0
    if preds.ndim == 2:
        preds = preds[np.newaxis, :, :]
    if mb.ndim == 2:
        mb = mb[np.newaxis, :, :]
    if preds.ndim != 3 or mb.ndim != 3:
        raise ValueError("pred_probs and target_masks must have shape (N, H, W)")
    if preds.shape[0] != mb.shape[0] or preds.shape[1] != mb.shape[1] or preds.shape[2] != mb.shape[2]:
        raise ValueError("pred_probs and target_masks must share the same shape")
    preds = np.nan_to_num(preds, nan=0.0, posinf=1.0, neginf=0.0)
    n_images = int(mb.shape[0])
    n_h = int(mb.shape[1])
    n_w = int(mb.shape[2])
    flat_counts = np.count_nonzero(mb.reshape(n_images, -1), axis=1)
    if is_fake_flags is None:
        fake_flag = flat_counts > 0
    else:
        flags = np.asarray(is_fake_flags).ravel()
        flags = np.nan_to_num(flags.astype(np.float64), nan=0.0, posinf=1.0, neginf=0.0)
        if flags.shape[0] != n_images:
            raise ValueError("is_fake_flags must have one entry per image")
        fake_flag = flags > 0.0
    tampered_idx = np.nonzero(fake_flag & (flat_counts > 0))[0]
    authentic_idx = np.nonzero(~fake_flag)[0]
    result = {
        "n_images": n_images,
        "n_tampered": int(tampered_idx.shape[0]),
        "n_authentic": int(authentic_idx.shape[0]),
        "threshold": float(threshold),
    }
    tampered = {
        "n_tampered": int(tampered_idx.shape[0]),
        "dice_at_0.50": float("nan"),
        "iou_at_0.50": float("nan"),
        "miou_at_0.50": float("nan"),
        "pbca_at_0.50": float("nan"),
        "pa_at_0.50": float("nan"),
        "mpa_at_0.50": float("nan"),
        "boundary_f1_at_0.50": float("nan"),
        "pixel_auc": float("nan"),
        "best_f1": float("nan"),
        "best_f1_thresh": float("nan"),
        "dssim": float("nan"),
    }
    authentic = {
        "n_authentic": int(authentic_idx.shape[0]),
        "real_mask_mean_prob": float("nan"),
        "real_mask_fp_pixel_rate": float("nan"),
        "real_mask_max_prob_mean": float("nan"),
    }
    all_images = {
        "image_auc_from_mask_mean": float("nan"),
        "image_auc_from_mask_top5pct": float("nan"),
        "image_f1_from_mask_mean": float("nan"),
    }
    grid = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], dtype=np.float64)
    if tampered_idx.shape[0] > 0:
        kernel = np.ones((5, 5), dtype=np.uint8)
        thr = float(threshold)
        total_pixels = tampered_idx.shape[0] * n_h * n_w
        rate = 1.0 if total_pixels <= 2000000 else 2000000.0 / float(total_pixels)
        f1_sums = np.zeros(grid.shape[0], dtype=np.float64)
        correct_total = 0.0
        pixels_total = 0
        dice_vals = []
        iou_vals = []
        miou_vals = []
        acc_vals = []
        mpa_vals = []
        bf1_vals = []
        dssim_vals = []
        auc_prob_chunks = []
        auc_mask_chunks = []
        for i in tampered_idx:
            prob_map = np.asarray(preds[i], dtype=np.float64)
            gt = mb[i]
            pred_bin = prob_map >= thr
            tp = int(np.count_nonzero(pred_bin & gt))
            fp = int(np.count_nonzero(pred_bin & ~gt))
            tn = int(np.count_nonzero(~pred_bin & ~gt))
            fn = int(np.count_nonzero(~pred_bin & gt))
            pixels = int(gt.size)
            fg_union = tp + fp + fn
            iou_fg = (tp / fg_union) if fg_union > 0 else 0.0
            bg_union = pixels - tp
            iou_bg = (tn / bg_union) if bg_union > 0 else 1.0
            dice_den = 2 * tp + fp + fn
            dice = (2.0 * tp / dice_den) if dice_den > 0 else 0.0
            acc_i = (tp + tn) / pixels
            recall_fg = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            spec_bg = (tn / (tn + fp)) if (tn + fp) > 0 else 1.0
            dice_vals.append(dice)
            iou_vals.append(iou_fg)
            miou_vals.append(0.5 * (iou_fg + iou_bg))
            acc_vals.append(acc_i)
            mpa_vals.append(0.5 * (recall_fg + spec_bg))
            correct_total += tp + tn
            pixels_total += pixels
            prob_flat = prob_map.ravel()
            gt_flat = gt.ravel()
            for gi in range(grid.shape[0]):
                sel = prob_flat >= grid[gi]
                gtp = int(np.count_nonzero(sel & gt_flat))
                gfp = int(np.count_nonzero(sel & ~gt_flat))
                gfn = int(np.count_nonzero(~sel & gt_flat))
                gden = 2 * gtp + gfp + gfn
                f1_sums[gi] += (2.0 * gtp / gden) if gden > 0 else 0.0
            band_gt = cv2.morphologyEx(gt.astype(np.uint8), cv2.MORPH_GRADIENT, kernel) > 0
            band_pred = cv2.morphologyEx(pred_bin.astype(np.uint8), cv2.MORPH_GRADIENT, kernel) > 0
            band_gt_count = int(np.count_nonzero(band_gt))
            if band_gt_count > 0:
                band_pred_count = int(np.count_nonzero(band_pred))
                inter = int(np.count_nonzero(band_gt & band_pred))
                prec_b = (inter / band_pred_count) if band_pred_count > 0 else 0.0
                rec_b = inter / band_gt_count
                bf1 = (2.0 * prec_b * rec_b / (prec_b + rec_b)) if (prec_b + rec_b) > 0 else 0.0
                bf1_vals.append(bf1)
            dssim_vals.append((1.0 - compute_ssim_2d(prob_map, gt)) / 2.0)
            if rate >= 1.0:
                auc_prob_chunks.append(prob_flat)
                auc_mask_chunks.append(gt_flat)
            else:
                take = max(1, int(round(rate * prob_flat.shape[0])))
                sel_idx = np.linspace(0, prob_flat.shape[0] - 1, take).astype(np.int64)
                auc_prob_chunks.append(prob_flat[sel_idx])
                auc_mask_chunks.append(gt_flat[sel_idx])
        n_tampered = int(tampered_idx.shape[0])
        tampered["dice_at_0.50"] = float(np.mean(dice_vals))
        tampered["iou_at_0.50"] = float(np.mean(iou_vals))
        tampered["miou_at_0.50"] = float(np.mean(miou_vals))
        tampered["pbca_at_0.50"] = float(correct_total / pixels_total) if pixels_total > 0 else float("nan")
        tampered["pa_at_0.50"] = float(np.mean(acc_vals))
        tampered["mpa_at_0.50"] = float(np.mean(mpa_vals))
        tampered["boundary_f1_at_0.50"] = float(np.mean(bf1_vals)) if bf1_vals else 0.0
        tampered["dssim"] = float(np.mean(dssim_vals))
        f1_means = f1_sums / float(n_tampered)
        best_gi = int(np.argmax(f1_means))
        tampered["best_f1"] = float(f1_means[best_gi])
        tampered["best_f1_thresh"] = float(grid[best_gi])
        if auc_prob_chunks:
            auc_probs = np.concatenate(auc_prob_chunks)
            auc_masks = np.concatenate(auc_mask_chunks).astype(np.int64)
            if np.unique(auc_masks).shape[0] == 2:
                tampered["pixel_auc"] = float(roc_auc_score(auc_masks, auc_probs))
    if authentic_idx.shape[0] > 0:
        prob_sum = 0.0
        pixel_count = 0
        fp_pixels = 0
        max_vals = []
        for i in authentic_idx:
            prob_flat = np.asarray(preds[i], dtype=np.float64).ravel()
            prob_sum += float(np.sum(prob_flat))
            pixel_count += int(prob_flat.shape[0])
            fp_pixels += int(np.count_nonzero(prob_flat >= float(threshold)))
            max_vals.append(float(np.max(prob_flat)))
        authentic["real_mask_mean_prob"] = float(prob_sum / pixel_count) if pixel_count > 0 else float("nan")
        authentic["real_mask_fp_pixel_rate"] = float(fp_pixels / pixel_count) if pixel_count > 0 else float("nan")
        authentic["real_mask_max_prob_mean"] = float(np.mean(max_vals)) if max_vals else float("nan")
    if tampered_idx.shape[0] > 0 and authentic_idx.shape[0] > 0:
        flat_preds = preds.reshape(n_images, -1).astype(np.float64)
        scores_mean = np.mean(flat_preds, axis=1)
        top_k = max(1, int(math.ceil(0.05 * flat_preds.shape[1])))
        part = np.partition(flat_preds, flat_preds.shape[1] - top_k, axis=1)
        scores_top = np.mean(part[:, -top_k:], axis=1)
        labels = fake_flag.astype(np.int64)
        all_images["image_auc_from_mask_mean"] = float(roc_auc_score(labels, scores_mean))
        all_images["image_auc_from_mask_top5pct"] = float(roc_auc_score(labels, scores_top))
        prec, rec, thr_pr = precision_recall_curve(labels, scores_mean)
        f1_vals = np.zeros(prec.shape[0], dtype=np.float64)
        denom = prec + rec
        ok = denom > 0
        f1_vals[ok] = 2.0 * prec[ok] * rec[ok] / denom[ok]
        all_images["image_f1_from_mask_mean"] = float(np.max(f1_vals[: thr_pr.shape[0]]))
    result["tampered_only"] = tampered
    result["authentic_only"] = authentic
    result["all_images"] = all_images
    return result


def _midrank(x):
    x = np.asarray(x, dtype=np.float64)
    n = int(x.shape[0])
    t = np.empty(n, dtype=np.float64)
    if n == 0:
        return t
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    change = np.empty(n, dtype=bool)
    change[0] = True
    if n > 1:
        change[1:] = z[1:] != z[:-1]
    block = np.cumsum(change) - 1
    counts = np.bincount(block)
    ends = np.cumsum(counts)
    starts = ends - counts
    mids = starts + (counts - 1) / 2.0 + 1.0
    t[order] = mids[block]
    return t


def delong_roc_test(y_true, scores_a, scores_b) -> Dict[str, float]:
    keys = [
        "auc_a",
        "auc_b",
        "auc_diff",
        "var_a",
        "var_b",
        "cov_ab",
        "z_stat",
        "p_value",
        "ci95_a_low",
        "ci95_a_high",
        "ci95_b_low",
        "ci95_b_high",
    ]
    out = {k: float("nan") for k in keys}
    y = _as_1d_float(y_true)
    a = _as_1d_float(scores_a)
    b = _as_1d_float(scores_b)
    if a.shape[0] != y.shape[0] or b.shape[0] != y.shape[0]:
        raise ValueError("y_true, scores_a and scores_b must have equal length")
    mask = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    y = y[mask]
    a = a[mask]
    b = b[mask]
    yint = (y >= 0.5).astype(np.int64)
    pos = yint == 1
    neg = yint == 0
    m = int(np.count_nonzero(pos))
    n = int(np.count_nonzero(neg))
    if m < 2 or n < 2 or yint.shape[0] < 4:
        return out
    scores = [np.concatenate([a[pos], a[neg]]), np.concatenate([b[pos], b[neg]])]
    v_pos = np.empty((2, m), dtype=np.float64)
    v_neg = np.empty((2, n), dtype=np.float64)
    aucs = np.empty(2, dtype=np.float64)
    for r in range(2):
        s = scores[r]
        tx = _midrank(s[:m])
        ty = _midrank(s[m:])
        tz = _midrank(s)
        aucs[r] = (float(np.sum(tz[:m])) - m * (m + 1) / 2.0) / (m * n)
        v_pos[r] = (tz[:m] - tx) / n
        v_neg[r] = 1.0 - (tz[m:] - ty) / m
    cov_pos = np.cov(v_pos)
    cov_neg = np.cov(v_neg)
    cov_mat = cov_pos / float(m) + cov_neg / float(n)
    var_a = float(cov_mat[0, 0])
    var_b = float(cov_mat[1, 1])
    cov_ab = float(cov_mat[0, 1])
    auc_a = float(aucs[0])
    auc_b = float(aucs[1])
    diff = auc_a - auc_b
    denom = var_a + var_b - 2.0 * cov_ab
    z_stat = float(diff / math.sqrt(denom)) if denom > 0.0 else 0.0
    p_value = float(2.0 * norm.sf(abs(z_stat)))
    se_a = math.sqrt(max(var_a, 0.0))
    se_b = math.sqrt(max(var_b, 0.0))
    out = {
        "auc_a": auc_a,
        "auc_b": auc_b,
        "auc_diff": float(diff),
        "var_a": var_a,
        "var_b": var_b,
        "cov_ab": cov_ab,
        "z_stat": z_stat,
        "p_value": p_value,
        "ci95_a_low": float(auc_a - 1.96 * se_a),
        "ci95_a_high": float(auc_a + 1.96 * se_a),
        "ci95_b_low": float(auc_b - 1.96 * se_b),
        "ci95_b_high": float(auc_b + 1.96 * se_b),
    }
    return out


def paired_bootstrap_ci(
    y_true,
    scores_a,
    scores_b=None,
    metric="auc",
    n_boot=1000,
    seed=42,
) -> Dict[str, Any]:
    y = _as_1d_float(y_true)
    a = _as_1d_float(scores_a)
    b = None if scores_b is None else _as_1d_float(scores_b)
    if a.shape[0] != y.shape[0] or (b is not None and b.shape[0] != y.shape[0]):
        raise ValueError("inputs must have equal length")
    if b is None:
        mask = np.isfinite(y) & np.isfinite(a)
    else:
        mask = np.isfinite(y) & np.isfinite(a) & np.isfinite(b)
    y = y[mask]
    a = a[mask]
    if b is not None:
        b = b[mask]
    yint = (y >= 0.5).astype(np.int64)
    n_total = int(yint.shape[0])
    pos = np.nonzero(yint == 1)[0]
    neg = np.nonzero(yint == 0)[0]
    m_count = int(pos.shape[0])
    n_count = int(neg.shape[0])
    n_boot = int(n_boot)
    out = {
        "metric": str(metric),
        "n_boot": n_boot,
        "n_samples": n_total,
        "mean": float("nan"),
        "std": float("nan"),
        "ci95_low": float("nan"),
        "ci95_high": float("nan"),
    }

    def metric_at(idx, s):
        if metric == "auc":
            return float(roc_auc_score(yint[idx], s[idx]))
        if metric == "eer":
            return float(compute_eer(yint[idx], s[idx])[0])
        if metric == "ap":
            return float(average_precision_score(yint[idx], s[idx]))
        if metric == "brier":
            return float(np.mean((s[idx] - yint[idx]) ** 2))
        if metric == "error":
            return float(np.mean((s[idx] >= 0.5).astype(np.float64) != yint[idx]))
        raise ValueError("unsupported metric: " + str(metric))

    if metric in ("auc", "eer", "ap") and (m_count == 0 or n_count == 0):
        if b is not None:
            out["diff_mean"] = float("nan")
            out["diff_ci95_low"] = float("nan")
            out["diff_ci95_high"] = float("nan")
            out["p_value"] = float("nan")
        return out
    rng = np.random.default_rng(int(seed))
    reps_a = np.full(max(n_boot, 0), np.nan, dtype=np.float64)
    reps_b = np.full(max(n_boot, 0), np.nan, dtype=np.float64) if b is not None else None
    if n_boot > 0 and (m_count + n_count) > 0:
        for r in range(n_boot):
            pick_pos = pos[rng.integers(0, m_count, m_count)] if m_count > 0 else np.empty(0, dtype=np.int64)
            pick_neg = neg[rng.integers(0, n_count, n_count)] if n_count > 0 else np.empty(0, dtype=np.int64)
            idx = np.concatenate([pick_pos, pick_neg])
            reps_a[r] = metric_at(idx, a)
            if b is not None:
                reps_b[r] = metric_at(idx, b)
    if n_total > 0:
        out["observed"] = metric_at(np.arange(n_total), a)
    valid_a = reps_a[np.isfinite(reps_a)]
    if valid_a.shape[0] > 0:
        out["mean"] = float(np.mean(valid_a))
        out["std"] = float(np.std(valid_a))
        out["ci95_low"] = float(np.percentile(valid_a, 2.5))
        out["ci95_high"] = float(np.percentile(valid_a, 97.5))
    if b is not None:
        if n_total > 0:
            out["observed_b"] = metric_at(np.arange(n_total), b)
        diffs = reps_a - reps_b
        diffs = diffs[np.isfinite(diffs)]
        if diffs.shape[0] > 0:
            out["diff_mean"] = float(np.mean(diffs))
            out["diff_ci95_low"] = float(np.percentile(diffs, 2.5))
            out["diff_ci95_high"] = float(np.percentile(diffs, 97.5))
            p_left = float(np.mean(diffs <= 0.0))
            p_right = float(np.mean(diffs >= 0.0))
            out["p_value"] = float(min(1.0, 2.0 * min(p_left, p_right)))
        else:
            out["diff_mean"] = float("nan")
            out["diff_ci95_low"] = float("nan")
            out["diff_ci95_high"] = float("nan")
            out["p_value"] = float("nan")
        if metric in ("brier", "error"):
            if metric == "brier":
                loss_a = (a - yint) ** 2
                loss_b = (b - yint) ** 2
            else:
                loss_a = ((a >= 0.5).astype(np.float64) != yint).astype(np.float64)
                loss_b = ((b >= 0.5).astype(np.float64) != yint).astype(np.float64)
            delta = loss_a - loss_b
            if delta.shape[0] > 0 and np.any(delta != 0.0):
                try:
                    wres = wilcoxon(loss_a, loss_b)
                    out["wilcoxon_p_value"] = float(wres.pvalue)
                except Exception:
                    out["wilcoxon_p_value"] = float("nan")
            elif delta.shape[0] > 0:
                out["wilcoxon_p_value"] = 1.0
            else:
                out["wilcoxon_p_value"] = float("nan")
    return out


def _safe_float(fn):
    try:
        value = float(fn())
        return value if math.isfinite(value) else float("nan")
    except Exception:
        return float("nan")


def _pair_cos_moments(x):
    n = int(x.shape[0])
    if n < 2:
        return float("nan"), float("nan")
    s = np.sum(x, axis=0)
    if x.shape[1] <= n:
        g = x.T @ x
    else:
        g = x @ x.T
    m1 = (float(np.dot(s, s)) - float(n)) / (n * (n - 1.0))
    m2 = (float(np.sum(g * g)) - float(n)) / (n * (n - 1.0))
    var = max(m2 - m1 * m1, 0.0)
    return float(m1), float(math.sqrt(var))


def compute_embedding_geometry(
    embeddings,
    labels,
    manipulations=None,
    max_samples=4000,
    seed=42,
) -> Dict[str, Any]:
    x = np.asarray(embeddings, dtype=np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if x.ndim != 2:
        raise ValueError("embeddings must have shape (N, D)")
    y = np.asarray(labels).ravel()
    if y.shape[0] != x.shape[0]:
        raise ValueError("labels length mismatch")
    man = None
    if manipulations is not None:
        man = np.asarray(manipulations).ravel()
        if man.shape[0] != x.shape[0]:
            raise ValueError("manipulations length mismatch")
    xmask = np.all(np.isfinite(x), axis=1)
    ymask = _finite_mask(y)
    mask = xmask & ymask
    x = x[mask]
    y = y[mask]
    if man is not None:
        man = man[mask]
    out = {
        "n_samples": int(x.shape[0]),
        "n_used": int(x.shape[0]),
        "n_real": 0,
        "n_fake": 0,
        "silhouette_binary": float("nan"),
        "davies_bouldin_binary": float("nan"),
        "calinski_harabasz_binary": float("nan"),
        "real_real_cos_mean": float("nan"),
        "real_real_cos_std": float("nan"),
        "fake_fake_cos_mean": float("nan"),
        "real_fake_cos_mean": float("nan"),
        "cosine_separation_gap": float("nan"),
    }
    if man is not None:
        out["silhouette_multiclass"] = float("nan")
        out["davies_bouldin_multiclass"] = float("nan")
        out["n_manipulation_classes"] = 0
    if x.shape[0] == 0:
        return out
    norms = np.linalg.norm(x, axis=1)
    xn = x / np.maximum(norms, 1e-12)[:, None]
    yint = (y >= 0.5).astype(np.int64)
    rng = np.random.default_rng(int(seed))
    cap = int(max_samples)
    if xn.shape[0] > cap > 0:
        if man is not None:
            man_uniq, man_inv = np.unique(man, return_inverse=True)
            man_inv = np.asarray(man_inv).ravel().astype(np.int64)
            key = yint * int(man_uniq.shape[0]) + man_inv
        else:
            key = yint
        key_uniq, key_inv = np.unique(key, return_inverse=True)
        key_inv = np.asarray(key_inv).ravel().astype(np.int64)
        counts = np.bincount(key_inv, minlength=key_uniq.shape[0]).astype(np.int64)
        quota = counts.astype(np.float64) * (cap / float(counts.sum()))
        targets = np.floor(quota).astype(np.int64)
        remaining = cap - int(targets.sum())
        if remaining > 0:
            frac = quota - targets
            order = np.argsort(-frac, kind="stable")
            for j in order[:remaining]:
                targets[int(j)] += 1
        guard = 0
        while int(targets.sum()) > cap and guard < 1000000:
            biggest = int(np.argmax(targets))
            if targets[biggest] <= 1:
                break
            targets[biggest] -= 1
            guard += 1
        sort_order = np.argsort(key_inv, kind="stable")
        starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
        picked = []
        for g in range(int(key_uniq.shape[0])):
            want = int(targets[g])
            if want <= 0:
                continue
            seg = sort_order[int(starts[g]): int(starts[g]) + int(counts[g])]
            if seg.shape[0] == 0:
                continue
            take = rng.choice(seg.shape[0], size=min(want, seg.shape[0]), replace=False)
            picked.append(seg[take])
        if picked:
            idx = np.sort(np.concatenate(picked))
            xn = xn[idx]
            yint = yint[idx]
            if man is not None:
                man = man[idx]
        else:
            xn = xn[:0]
            yint = yint[:0]
            if man is not None:
                man = man[:0]
    out["n_used"] = int(xn.shape[0])
    real_rows = xn[yint == 0]
    fake_rows = xn[yint == 1]
    out["n_real"] = int(real_rows.shape[0])
    out["n_fake"] = int(fake_rows.shape[0])
    rr_mean, rr_std = _pair_cos_moments(real_rows)
    ff_mean, _ff_std = _pair_cos_moments(fake_rows)
    rf_mean = float("nan")
    if real_rows.shape[0] > 0 and fake_rows.shape[0] > 0:
        rf_mean = float(
            np.dot(np.sum(real_rows, axis=0), np.sum(fake_rows, axis=0))
            / (real_rows.shape[0] * fake_rows.shape[0])
        )
    out["real_real_cos_mean"] = rr_mean
    out["real_real_cos_std"] = rr_std
    out["fake_fake_cos_mean"] = ff_mean
    out["real_fake_cos_mean"] = rf_mean
    if math.isfinite(rr_mean) and math.isfinite(ff_mean) and math.isfinite(rf_mean):
        out["cosine_separation_gap"] = 0.5 * (rr_mean + ff_mean) - rf_mean
    classes, _class_counts = np.unique(yint, return_counts=True)
    if classes.shape[0] >= 2 and xn.shape[0] > classes.shape[0]:
        out["silhouette_binary"] = _safe_float(lambda: silhouette_score(xn, yint, metric="cosine"))
        out["davies_bouldin_binary"] = _safe_float(lambda: davies_bouldin_score(xn, yint))
        out["calinski_harabasz_binary"] = _safe_float(lambda: calinski_harabasz_score(xn, yint))
    if man is not None:
        man_valid = _finite_mask(man)
        man_vals = man[man_valid]
        x_vals = xn[man_valid]
        man_classes, _man_counts = np.unique(man_vals, return_counts=True)
        out["n_manipulation_classes"] = int(man_classes.shape[0])
        if man_classes.shape[0] >= 2 and man_vals.shape[0] > man_classes.shape[0]:
            out["silhouette_multiclass"] = _safe_float(
                lambda: silhouette_score(x_vals, man_vals, metric="cosine")
            )
            out["davies_bouldin_multiclass"] = _safe_float(
                lambda: davies_bouldin_score(x_vals, man_vals)
            )
    return out


def compute_cohens_d(vals_a, vals_b) -> float:
    a = _as_1d_float(vals_a)
    b = _as_1d_float(vals_b)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.shape[0] == 0 or b.shape[0] == 0:
        return float("nan")
    na = float(a.shape[0])
    nb = float(b.shape[0])
    if na + nb < 3.0:
        return float("nan")
    va = float(np.var(a, ddof=1)) if na > 1 else 0.0
    vb = float(np.var(b, ddof=1)) if nb > 1 else 0.0
    pooled = math.sqrt(((na - 1.0) * va + (nb - 1.0) * vb) / (na + nb - 2.0))
    if pooled <= 0.0:
        return 0.0
    return float((float(np.mean(a)) - float(np.mean(b))) / pooled)


def _r2_score(y_true, y_pred):
    y = _as_1d_float(y_true)
    yhat = _as_1d_float(y_pred)
    if y.shape[0] != yhat.shape[0]:
        raise ValueError("inputs must have equal length")
    mask = np.isfinite(y) & np.isfinite(yhat)
    y = y[mask]
    yhat = yhat[mask]
    if y.shape[0] < 2:
        return float("nan")
    return _safe_float(lambda: float(r2_score(y, yhat)))


def compute_fairness_metrics(y_true, y_probs, group_ids, threshold=0.5) -> Dict[str, Any]:
    y = _as_1d_float(y_true)
    p = _as_1d_float(y_probs)
    g = np.asarray(group_ids).ravel()
    if y.shape[0] != p.shape[0] or g.shape[0] != y.shape[0]:
        raise ValueError("y_true, y_probs and group_ids must have equal length")
    mask = np.isfinite(y) & np.isfinite(p) & _finite_mask(g)
    y = y[mask]
    p = p[mask]
    g = g[mask]
    yint = (y >= 0.5).astype(np.int64)
    groups, group_inv = np.unique(g, return_inverse=True)
    group_inv = np.asarray(group_inv).ravel().astype(np.int64)
    out = {
        "n_samples": int(yint.shape[0]),
        "n_groups": int(groups.shape[0]),
        "threshold": float(threshold),
        "dpd": float("nan"),
        "deo": float("nan"),
        "deodds": float("nan"),
        "auc_std": float("nan"),
        "acc_std": float("nan"),
        "r2_group_on_probs": float("nan"),
        "per_group": {},
    }
    if yint.shape[0] == 0 or groups.shape[0] == 0:
        return out
    per_group = {}
    selection_rates = []
    tpr_vals = []
    fpr_vals = []
    auc_vals = []
    acc_vals = []
    group_pred = np.zeros(yint.shape[0], dtype=np.float64)
    for gi in range(int(groups.shape[0])):
        sel = group_inv == gi
        yg = yint[sel]
        pg = p[sel]
        tm = _threshold_metrics(yg, pg, threshold)
        auc_g = float("nan")
        if yg.shape[0] > 0 and int(np.sum(yg)) > 0 and int(np.sum(yg)) < yg.shape[0]:
            auc_g = float(roc_auc_score(yg, pg))
        n_fake_g = int(np.sum(yg))
        n_real_g = int(yg.shape[0] - n_fake_g)
        entry = {
            "n": int(yg.shape[0]),
            "n_real": n_real_g,
            "n_fake": n_fake_g,
            "real_ratio": float(n_real_g / yg.shape[0]) if yg.shape[0] > 0 else float("nan"),
            "auc": auc_g,
            "acc": tm["acc"],
            "balanced_acc": tm["balanced_acc"],
            "f1": tm["f1"],
            "precision": tm["precision"],
            "recall": tm["recall"],
            "specificity": tm["specificity"],
            "tpr": tm["recall"],
            "tnr": tm["specificity"],
            "fpr": float(1.0 - tm["specificity"]),
            "fnr": float(1.0 - tm["recall"]),
            "mcc": tm["mcc"],
            "selection_rate": float(np.mean(pg >= float(threshold))) if pg.shape[0] > 0 else float("nan"),
            "mean_prob": float(np.mean(pg)) if pg.shape[0] > 0 else float("nan"),
            "mean_prob_real": float(np.mean(pg[yg == 0])) if n_real_g > 0 else float("nan"),
            "mean_prob_fake": float(np.mean(pg[yg == 1])) if n_fake_g > 0 else float("nan"),
        }
        gkey = groups[gi].item() if isinstance(groups[gi], np.generic) else groups[gi]
        per_group[gkey] = entry
        if pg.shape[0] > 0:
            group_pred[sel] = float(np.mean(pg))
            selection_rates.append(entry["selection_rate"])
            acc_vals.append(tm["acc"])
        if n_fake_g > 0:
            tpr_vals.append(tm["recall"])
        if n_real_g > 0:
            fpr_vals.append(entry["fpr"])
        if math.isfinite(auc_g):
            auc_vals.append(auc_g)
    out["per_group"] = per_group
    if selection_rates:
        out["dpd"] = float(max(selection_rates) - min(selection_rates))
    if tpr_vals:
        out["deo"] = float(max(tpr_vals) - min(tpr_vals))
    if fpr_vals:
        fpr_spread = float(max(fpr_vals) - min(fpr_vals))
        deo = out["deo"]
        if math.isfinite(deo):
            out["deodds"] = float(max(deo, fpr_spread))
        else:
            out["deodds"] = fpr_spread
    if auc_vals:
        out["auc_std"] = float(np.std(np.asarray(auc_vals, dtype=np.float64)))
    if acc_vals:
        out["acc_std"] = float(np.std(np.asarray(acc_vals, dtype=np.float64)))
    out["r2_group_on_probs"] = _r2_score(p, group_pred)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(12345)
    n_main = 6000
    y_main = (rng.random(n_main) < 0.45).astype(np.float64)
    s_main = 1.9 * y_main - 0.95 + rng.normal(0.0, 1.0, n_main)
    p_main = _sigmoid(s_main)

    y_nan = y_main.copy()
    y_nan[3::977] = np.nan
    s_nan = s_main.copy()
    s_nan[5::1231] = np.nan
    p_nan = p_main.copy()
    p_nan[7::1523] = np.nan

    eer_val, eer_thr = compute_eer(y_nan, s_nan)
    assert np.isfinite(eer_val) and np.isfinite(eer_thr)
    assert 0.02 < eer_val < 0.25
    s_fin = s_nan[np.isfinite(s_nan)]
    assert s_fin.min() <= eer_thr <= s_fin.max()

    tpr_map = compute_tpr_at_fpr(y_main, s_main)
    expected_keys = {"tpr_at_fpr_1e-1", "tpr_at_fpr_5e-2", "tpr_at_fpr_1e-2", "tpr_at_fpr_1e-3"}
    assert set(tpr_map.keys()) == expected_keys
    assert tpr_map["tpr_at_fpr_1e-1"] >= tpr_map["tpr_at_fpr_5e-2"]
    assert tpr_map["tpr_at_fpr_5e-2"] >= tpr_map["tpr_at_fpr_1e-2"]
    assert tpr_map["tpr_at_fpr_1e-2"] >= tpr_map["tpr_at_fpr_1e-3"]
    assert tpr_map["tpr_at_fpr_1e-1"] > 0.5
    assert tpr_map["tpr_at_fpr_1e-3"] > 0.01

    n_cal = 20000
    p_true = 0.3 + 0.4 * rng.random(n_cal)
    y_cal = (rng.random(n_cal) < p_true).astype(np.float64)
    cal_good = compute_calibration_metrics(y_cal, p_true)
    p_bad = np.clip(1.1 * np.power(p_true, 1.8), 0.02, 0.98)
    cal_bad = compute_calibration_metrics(y_cal, p_bad)
    manual_ll = float(-np.mean(y_cal * np.log(p_true) + (1.0 - y_cal) * np.log(1.0 - p_true)))
    assert abs(cal_good["log_loss"] - manual_ll) < 1e-10
    assert cal_good["ece"] < 0.02
    assert cal_bad["ece"] > cal_good["ece"]
    assert cal_bad["brier_score"] > cal_good["brier_score"]
    assert cal_bad["log_loss"] > cal_good["log_loss"]
    assert cal_good["mce"] >= cal_good["ece"]
    assert float(np.sum(cal_good["bin_count"])) == n_cal
    for name in ("bin_centers", "bin_acc", "bin_conf", "bin_count"):
        assert cal_good[name].shape == (15,)

    n_temp = 20000
    z_true = rng.normal(0.0, 2.2, n_temp)
    y_temp = (rng.random(n_temp) < _sigmoid(z_true)).astype(np.float64)
    logits_obs = 2.6 * z_true
    temp_fit = fit_temperature_scaling(y_temp, logits_obs)
    assert 2.25 < temp_fit < 2.95

    def _nll_at(temp_value):
        probs = np.clip(_sigmoid(logits_obs / temp_value), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_temp * np.log(probs) + (1.0 - y_temp) * np.log(1.0 - probs)))

    assert _nll_at(temp_fit) < _nll_at(1.0)
    y_temp_nan = y_temp.copy()
    y_temp_nan[7::1013] = np.nan
    lg_temp_nan = logits_obs.copy()
    lg_temp_nan[11::1517] = np.nan
    temp_fit_nan = fit_temperature_scaling(y_temp_nan, lg_temp_nan)
    assert 2.1 < temp_fit_nan < 3.1

    vt = find_val_thresholds(y_main, p_main)
    assert set(vt.keys()) == {"youden_thresh", "eer_thresh", "f1_opt_thresh"}
    for key in vt:
        assert np.isfinite(vt[key])
        assert 0.05 <= vt[key] <= 0.95

    bm = compute_binary_metrics(
        y_nan,
        p_nan,
        logits=s_nan,
        val_thresh=0.37,
        eer_thresh=0.42,
        temperature=None,
        return_curves=True,
    )
    mask_exp = np.isfinite(y_nan) & np.isfinite(p_nan) & np.isfinite(s_nan)
    assert bm["n_samples"] == int(np.sum(mask_exp))
    assert bm["n_fake"] == int(np.sum(y_nan[mask_exp] >= 0.5))
    assert bm["n_real"] == bm["n_samples"] - bm["n_fake"]
    assert abs(bm["real_ratio"] - bm["n_real"] / bm["n_samples"]) < 1e-12
    assert 0.85 < bm["auc"] < 0.97
    assert 0.85 < bm["ap"] < 0.98
    assert abs(bm["eer"] - compute_eer(y_nan[mask_exp], p_nan[mask_exp])[0]) < 1e-12
    assert np.isfinite(bm["eer_threshold_internal"])
    assert set(bm["tpr_at_fpr"].keys()) == expected_keys
    assert set(bm["at_0.50"].keys()) == {
        "acc",
        "balanced_acc",
        "f1",
        "precision",
        "recall",
        "specificity",
        "mcc",
        "tp",
        "fp",
        "tn",
        "fn",
    }
    at50 = bm["at_0.50"]
    assert at50["tp"] + at50["fn"] == bm["n_fake"]
    assert at50["tn"] + at50["fp"] == bm["n_real"]
    assert abs(at50["acc"] - (at50["tp"] + at50["tn"]) / bm["n_samples"]) < 1e-12
    assert abs(at50["balanced_acc"] - 0.5 * (at50["recall"] + at50["specificity"])) < 1e-12
    assert bm["at_val_thresh"]["threshold"] == 0.37
    assert bm["at_eer_thresh"]["threshold"] == 0.42
    assert set(bm["calibration"].keys()) == {"log_loss", "brier_score", "ece", "mce"}
    curves = bm["curves"]
    assert set(curves.keys()) == {"roc_fpr", "roc_tpr", "roc_thresholds", "pr_precision", "pr_recall"}
    for key in curves:
        assert curves[key].dtype == np.float32
        assert curves[key].shape[0] <= 512
    assert curves["roc_fpr"][0] == 0.0 and curves["roc_fpr"][-1] == 1.0
    assert curves["roc_tpr"][0] == 0.0 and curves["roc_tpr"][-1] == 1.0
    assert np.all(np.diff(curves["roc_fpr"]) >= 0.0)
    bm2 = compute_binary_metrics(y_main, p_main)
    assert "at_eer_thresh" not in bm2
    assert "curves" not in bm2

    bm_temp = compute_binary_metrics(
        y_temp,
        _sigmoid(logits_obs),
        logits=logits_obs,
        temperature=temp_fit,
    )
    assert "calibrated_log_loss" in bm_temp["calibration"]
    assert "calibrated_ece" in bm_temp["calibration"]
    assert bm_temp["calibration"]["calibrated_log_loss"] < bm_temp["calibration"]["log_loss"]
    assert bm_temp["calibration"]["calibrated_ece"] < bm_temp["calibration"]["ece"]

    vids_t = np.asarray(["v1", "v1", "v1", "v2", "v2"])
    y_t = np.asarray([1.0, 1.0, 1.0, 0.0, 0.0])
    p_t = np.asarray([0.4, 0.9, 0.2, 0.3, 0.7])
    l_t = np.asarray([1.0, 3.0, -1.0, 0.5, 1.5])
    f_t = np.asarray([0, 0, 1, 0, 1])
    agg_mf = aggregate_video_scores(vids_t, y_t, p_t, logits=l_t, frame_indices=f_t, multi_face_max=True)
    assert list(agg_mf["video_ids"]) == ["v1", "v2"]
    assert agg_mf["y_true"].tolist() == [1, 0]
    assert np.allclose(agg_mf["probs_mean"], [0.55, 0.5], atol=1e-12)
    assert np.allclose(agg_mf["probs_median"], [0.55, 0.5], atol=1e-12)
    assert np.allclose(agg_mf["logits_mean"], [1.0, 1.0], atol=1e-12)
    assert agg_mf["frames_per_video"].tolist() == [2, 2]
    agg_flat = aggregate_video_scores(vids_t, y_t, p_t, logits=l_t, frame_indices=f_t, multi_face_max=False)
    assert np.allclose(agg_flat["probs_mean"], [0.5, 0.5], atol=1e-12)
    assert np.allclose(agg_flat["probs_median"], [0.4, 0.5], atol=1e-12)
    assert np.allclose(agg_flat["logits_mean"], [1.0, 1.0], atol=1e-12)
    assert agg_flat["frames_per_video"].tolist() == [3, 2]
    agg_nan = aggregate_video_scores(
        np.asarray(["a", "a", "a"]),
        np.asarray([1.0, 1.0, 1.0]),
        np.asarray([np.nan, 0.8, 0.2]),
        frame_indices=np.asarray([0, 0, 1]),
        multi_face_max=True,
    )
    assert np.allclose(agg_nan["probs_mean"], [0.5], atol=1e-12)
    assert agg_nan["frames_per_video"].tolist() == [2]
    agg_nan2 = aggregate_video_scores(
        np.asarray(["a", "a", "a"]),
        np.asarray([1.0, np.nan, 1.0]),
        np.asarray([np.nan, np.nan, 0.6]),
        frame_indices=np.asarray([0, 0, 1]),
        multi_face_max=True,
    )
    assert np.allclose(agg_nan2["probs_mean"], [0.6], atol=1e-12)
    assert agg_nan2["frames_per_video"].tolist() == [1]

    video_labels = np.asarray([1, 0, 1, 1, 0, 0, 1, 0, 1, 0], dtype=np.int64)
    vid_list = []
    yv_list = []
    pv_list = []
    lv_list = []
    fr_list = []
    for vi in range(10):
        center = 0.72 if video_labels[vi] == 1 else 0.27
        for fi in range(30):
            faces = int(rng.integers(1, 4))
            for _ in range(faces):
                prob = float(np.clip(center + rng.normal(0.0, 0.10), 1e-6, 1.0 - 1e-6))
                vid_list.append("vid_" + str(vi))
                yv_list.append(float(video_labels[vi]))
                pv_list.append(prob)
                lv_list.append(float(math.log(prob / (1.0 - prob))))
                fr_list.append(fi)
    vid_arr = np.asarray(vid_list)
    yv_arr = np.asarray(yv_list)
    pv_arr = np.asarray(pv_list)
    lv_arr = np.asarray(lv_list)
    fr_arr = np.asarray(fr_list, dtype=np.int64)
    vm = compute_video_metrics(
        vid_arr,
        yv_arr,
        pv_arr,
        logits=lv_arr,
        frame_indices=fr_arr,
        multi_face_max=True,
        val_thresh=0.5,
        eer_thresh=0.45,
        temperature=None,
        return_curves=True,
    )
    assert vm["n_videos"] == 10
    assert vm["mean_frames_per_video"] == 30.0
    assert vm["mean_pooling"]["n_samples"] == 10
    assert vm["mean_pooling"]["auc"] >= 0.99
    assert "at_eer_thresh" in vm["mean_pooling"]
    assert "curves" in vm["mean_pooling"]
    assert set(vm["median_pooling"].keys()) == {"auc", "eer", "ap", "acc_at_0.50", "f1_at_0.50"}
    assert vm["median_pooling"]["auc"] >= 0.9
    agg_v = aggregate_video_scores(
        vid_arr,
        yv_arr,
        pv_arr,
        logits=lv_arr,
        frame_indices=fr_arr,
        multi_face_max=True,
    )
    assert agg_v["y_true"].tolist() == video_labels.tolist()
    assert agg_v["frames_per_video"].tolist() == [30] * 10
    assert agg_v["logits_mean"].shape == (10,)

    grid_x, grid_y = np.meshgrid(np.linspace(0.0, 1.0, 32), np.linspace(0.0, 1.0, 32))
    smooth = 0.5 + 0.5 * np.sin(4.0 * grid_x) * np.cos(3.0 * grid_y)
    assert compute_ssim_2d(smooth, smooth) > 0.9999
    assert compute_ssim_2d(smooth, 1.0 - smooth) < 0.1
    noisy = np.clip(smooth + rng.normal(0.0, 0.05, smooth.shape), 0.0, 1.0)
    ssim_noise = compute_ssim_2d(smooth, noisy)
    assert 0.0 < ssim_noise < 1.0

    hh_px, ww_px = 28, 28
    n_px = 30
    masks_px = np.zeros((n_px, hh_px, ww_px), dtype=np.float32)
    preds_px = np.zeros((n_px, hh_px, ww_px), dtype=np.float32)
    flags_px = np.zeros(n_px, dtype=np.int64)
    for i in range(18):
        flags_px[i] = 1
        n_blobs = 1 + int(rng.integers(0, 2))
        for _ in range(n_blobs):
            r0 = int(rng.integers(0, hh_px - 16))
            c0 = int(rng.integers(0, ww_px - 16))
            rh = 10 + int(rng.integers(0, 10))
            cw = 10 + int(rng.integers(0, 10))
            masks_px[i, r0:min(r0 + rh, hh_px), c0:min(c0 + cw, ww_px)] = 1.0
        preds_px[i] = np.clip(0.01 + 0.98 * masks_px[i] + rng.normal(0.0, 0.03, (hh_px, ww_px)), 0.0, 1.0)
        flat_pred = preds_px[i].reshape(-1)
        flat_mask = masks_px[i].reshape(-1)
        flip_idx = rng.integers(0, flat_pred.shape[0], 12)
        flat_pred[flip_idx] = np.where(flat_mask[flip_idx] > 0.0, 0.02, 0.98)
    for i in range(18, 28):
        preds_px[i] = np.clip(0.06 + rng.normal(0.0, 0.05, (hh_px, ww_px)), 0.0, 1.0)
    flags_px[28] = 1
    flags_px[29] = 1
    preds_px[28] = np.clip(0.1 + rng.normal(0.0, 0.05, (hh_px, ww_px)), 0.0, 1.0)
    preds_px[29] = np.clip(0.1 + rng.normal(0.0, 0.05, (hh_px, ww_px)), 0.0, 1.0)
    loc = compute_pixel_localization_metrics(preds_px, masks_px, is_fake_flags=flags_px, threshold=0.5)
    assert loc["n_tampered"] == 18
    assert loc["n_authentic"] == 10
    assert set(loc["tampered_only"].keys()) == {
        "n_tampered",
        "dice_at_0.50",
        "iou_at_0.50",
        "miou_at_0.50",
        "pbca_at_0.50",
        "pa_at_0.50",
        "mpa_at_0.50",
        "boundary_f1_at_0.50",
        "pixel_auc",
        "best_f1",
        "best_f1_thresh",
        "dssim",
    }
    tam = loc["tampered_only"]
    assert 0.3 < tam["dice_at_0.50"] < 1.0
    assert tam["dice_at_0.50"] >= tam["iou_at_0.50"] - 1e-12
    assert tam["miou_at_0.50"] >= tam["iou_at_0.50"] - 1e-12
    assert 0.7 < tam["pbca_at_0.50"] <= 1.0
    assert 0.7 < tam["pa_at_0.50"] <= 1.0
    assert 0.0 <= tam["mpa_at_0.50"] <= 1.0
    assert tam["boundary_f1_at_0.50"] > 0.05
    assert tam["pixel_auc"] > 0.9
    assert tam["best_f1"] >= 0.3
    assert tam["best_f1_thresh"] in {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9}
    assert 0.0 < tam["dssim"] < 0.5
    assert set(loc["authentic_only"].keys()) == {
        "n_authentic",
        "real_mask_mean_prob",
        "real_mask_fp_pixel_rate",
        "real_mask_max_prob_mean",
    }
    auth = loc["authentic_only"]
    assert auth["real_mask_mean_prob"] < 0.25
    assert auth["real_mask_fp_pixel_rate"] < 0.02
    assert auth["real_mask_max_prob_mean"] < 0.5
    assert set(loc["all_images"].keys()) == {
        "image_auc_from_mask_mean",
        "image_auc_from_mask_top5pct",
        "image_f1_from_mask_mean",
    }
    allim = loc["all_images"]
    assert allim["image_auc_from_mask_mean"] > 0.95
    assert allim["image_auc_from_mask_top5pct"] > 0.95
    assert allim["image_f1_from_mask_mean"] > 0.9
    loc_noflags = compute_pixel_localization_metrics(preds_px, masks_px, is_fake_flags=None, threshold=0.5)
    assert loc_noflags["n_tampered"] == 18
    assert loc_noflags["n_authentic"] == 12

    m_del, n_del = 40, 40
    pos_a = rng.normal(1.0, 1.0, m_del)
    neg_a = rng.normal(0.0, 1.0, n_del)
    y_del = np.concatenate([np.ones(m_del), np.zeros(n_del)])
    s_a = np.concatenate([pos_a, neg_a])
    s_b = s_a.copy()
    s_b[:m_del] += 0.45
    dl = delong_roc_test(y_del, s_a, s_b)
    assert abs(dl["auc_a"] - roc_auc_score(y_del, s_a)) < 1e-12
    assert abs(dl["auc_b"] - roc_auc_score(y_del, s_b)) < 1e-12
    v10_bf = np.asarray(
        [((neg_a < x).sum() + 0.5 * (neg_a == x).sum()) / n_del for x in pos_a],
        dtype=np.float64,
    )
    v01_bf = np.asarray(
        [((pos_a > v).sum() + 0.5 * (pos_a == v).sum()) / m_del for v in neg_a],
        dtype=np.float64,
    )
    var_bf = float(v10_bf.var(ddof=1) / m_del + v01_bf.var(ddof=1) / n_del)
    assert abs(dl["var_a"] - var_bf) < 1e-9
    dl_same = delong_roc_test(y_del, s_a, s_a)
    assert abs(dl_same["cov_ab"] - dl_same["var_a"]) < 1e-12
    assert dl_same["z_stat"] == 0.0
    assert dl_same["p_value"] == 1.0
    assert dl["auc_b"] > dl["auc_a"]
    assert dl["auc_diff"] == dl["auc_a"] - dl["auc_b"]
    assert dl["z_stat"] < 0.0
    assert 0.0 <= dl["p_value"] <= 1.0
    assert dl["ci95_a_low"] < dl["auc_a"] < dl["ci95_a_high"]
    assert dl["ci95_b_low"] < dl["auc_b"] < dl["ci95_b_high"]
    s_a_tied = np.round(s_a, 1)
    dl_tied = delong_roc_test(y_del, s_a_tied, s_a_tied)
    pos_t = np.round(pos_a, 1)
    neg_t = np.round(neg_a, 1)
    v10_t = np.asarray(
        [((neg_t < x).sum() + 0.5 * (neg_t == x).sum()) / n_del for x in pos_t],
        dtype=np.float64,
    )
    v01_t = np.asarray(
        [((pos_t > v).sum() + 0.5 * (pos_t == v).sum()) / m_del for v in neg_t],
        dtype=np.float64,
    )
    var_t = float(v10_t.var(ddof=1) / m_del + v01_t.var(ddof=1) / n_del)
    assert abs(dl_tied["var_a"] - var_t) < 1e-9
    assert abs(dl_tied["auc_a"] - roc_auc_score(y_del, s_a_tied)) < 1e-12

    y_bs = y_main[:1500]
    a_bs = p_main[:1500]
    b_bs = np.clip(p_main[:1500] + 0.45 * y_bs, 1e-6, 1.0 - 1e-6)
    pb = paired_bootstrap_ci(y_bs, a_bs, b_bs, metric="auc", n_boot=300, seed=7)
    for key in (
        "mean",
        "std",
        "ci95_low",
        "ci95_high",
        "diff_mean",
        "diff_ci95_low",
        "diff_ci95_high",
        "p_value",
    ):
        assert key in pb
    assert pb["ci95_low"] <= pb["mean"] + 1e-12
    assert pb["mean"] <= pb["ci95_high"] + 1e-12
    assert pb["diff_mean"] < 0.0
    assert pb["p_value"] < 0.05
    pb_rep = paired_bootstrap_ci(y_bs, a_bs, b_bs, metric="auc", n_boot=300, seed=7)
    assert pb_rep["mean"] == pb["mean"]
    assert pb_rep["p_value"] == pb["p_value"]
    pb_one = paired_bootstrap_ci(y_bs, a_bs, metric="eer", n_boot=150, seed=3)
    assert "p_value" not in pb_one
    assert "wilcoxon_p_value" not in pb_one
    assert pb_one["ci95_low"] <= pb_one["ci95_high"]
    p_a_bs = p_main[:2000]
    p_b_bs = np.clip(y_main[:2000], 1e-6, 1.0 - 1e-6)
    pb_br = paired_bootstrap_ci(y_main[:2000], p_a_bs, p_b_bs, metric="brier", n_boot=200, seed=11)
    assert "wilcoxon_p_value" in pb_br
    assert 0.0 <= pb_br["wilcoxon_p_value"] <= 1.0
    assert pb_br["wilcoxon_p_value"] < 0.01
    assert pb_br["diff_mean"] > 0.0

    n_emb, d_emb = 5000, 24
    base_real = rng.normal(0.0, 1.0, d_emb)
    base_fake = rng.normal(0.0, 1.0, d_emb)
    subs = rng.normal(0.0, 1.0, (3, d_emb))
    y_emb = (rng.random(n_emb) < 0.5).astype(np.int64)
    man_emb = np.zeros(n_emb, dtype=np.int64)
    e_mat = np.zeros((n_emb, d_emb), dtype=np.float64)
    for i in range(n_emb):
        if y_emb[i] == 0:
            e_mat[i] = base_real + 0.4 * rng.normal(0.0, 1.0, d_emb)
        else:
            mk = int(rng.integers(0, 3))
            man_emb[i] = mk + 1
            e_mat[i] = base_fake + 0.6 * subs[mk] + 0.4 * rng.normal(0.0, 1.0, d_emb)
    geo = compute_embedding_geometry(e_mat, y_emb, manipulations=man_emb, max_samples=800, seed=5)
    assert geo["n_used"] == 800
    assert geo["n_manipulation_classes"] == 4
    assert geo["silhouette_binary"] > 0.2
    assert geo["davies_bouldin_binary"] > 0.0
    assert geo["calinski_harabasz_binary"] > 0.0
    assert geo["real_real_cos_mean"] > geo["real_fake_cos_mean"]
    assert geo["fake_fake_cos_mean"] > geo["real_fake_cos_mean"]
    assert geo["cosine_separation_gap"] > 0.1
    assert geo["real_real_cos_std"] >= 0.0
    assert geo["silhouette_multiclass"] > 0.0
    assert geo["davies_bouldin_multiclass"] > 0.0

    a_d = rng.normal(10.0, 2.0, 500)
    b_d = rng.normal(7.0, 2.0, 500)
    d_val = compute_cohens_d(a_d, b_d)
    assert 1.0 < d_val < 2.0
    assert compute_cohens_d(b_d, a_d) < -1.0
    assert abs(compute_cohens_d(a_d, a_d.copy())) < 1e-12

    n_fair = 3000
    y_fair = y_main[:n_fair]
    g_fair = np.asarray(["g0", "g1", "g2"])[rng.integers(0, 3, n_fair)]
    bias = np.where(g_fair == "g2", 0.28, np.where(g_fair == "g1", 0.10, 0.0))
    p_fair = np.clip(p_main[:n_fair] + bias, 1e-6, 1.0 - 1e-6)
    fm = compute_fairness_metrics(y_fair, p_fair, g_fair, threshold=0.5)
    assert fm["n_groups"] == 3
    assert set(fm["per_group"].keys()) == {"g0", "g1", "g2"}
    assert fm["dpd"] > 0.05
    assert fm["deo"] >= 0.0
    assert fm["deodds"] >= fm["deo"] - 1e-12
    assert fm["auc_std"] >= 0.0
    assert fm["acc_std"] >= 0.0
    assert 0.0 < fm["r2_group_on_probs"] < 1.0
    for gk in fm["per_group"]:
        entry = fm["per_group"][gk]
        for field in (
            "n",
            "n_real",
            "n_fake",
            "auc",
            "acc",
            "tpr",
            "fpr",
            "fnr",
            "selection_rate",
            "mean_prob",
        ):
            assert field in entry
    assert fm["per_group"]["g2"]["selection_rate"] > fm["per_group"]["g0"]["selection_rate"]

    print("OK")
