import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sps

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#F0E442"]
LINESTYLES = ["-", "--", "-.", ":"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia", "serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "figure.dpi": 110,
        "savefig.dpi": 300,
    }
)

try:
    from src_v3.metrics_v3 import delong_roc_test, paired_bootstrap_ci, compute_embedding_geometry
except Exception:
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from src_v3.metrics_v3 import delong_roc_test, paired_bootstrap_ci, compute_embedding_geometry
    except Exception:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from metrics_v3 import delong_roc_test, paired_bootstrap_ci, compute_embedding_geometry
        except Exception:
            delong_roc_test = None
            paired_bootstrap_ci = None
            compute_embedding_geometry = None


def _is_num(value):
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)


def _rank_auc(y, s):
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    n_pos = float((y > 0.5).sum())
    n_neg = float(len(y) - n_pos)
    if n_pos <= 0 or n_neg <= 0:
        return float("nan")
    ranks = sps.rankdata(s)
    return float((ranks[y > 0.5].sum() - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def _roc_curve_local(y, s):
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    fp = np.cumsum(1.0 - ys)
    tpr = np.concatenate([[0.0], tp / max(tp[-1], 1e-12)])
    fpr = np.concatenate([[0.0], fp / max(fp[-1], 1e-12)])
    return fpr, tpr


def _auc_from_curve(fpr, tpr):
    fpr = np.asarray(fpr, dtype=float)
    tpr = np.asarray(tpr, dtype=float)
    if len(fpr) < 2:
        return float("nan")
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))


def _delong_local(y, s1, s2):
    y = np.asarray(y, dtype=float)
    s1 = np.asarray(s1, dtype=float)
    s2 = np.asarray(s2, dtype=float)
    a1 = _rank_auc(y, s1)
    a2 = _rank_auc(y, s2)
    pos, neg = y > 0.5, y <= 0.5
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos < 2 or n_neg < 2:
        return a1, a2, float("nan")
    m1 = (s1[pos][:, None] > s1[neg][None, :]).astype(float) + 0.5 * (s1[pos][:, None] == s1[neg][None, :]).astype(float)
    m2 = (s2[pos][:, None] > s2[neg][None, :]).astype(float) + 0.5 * (s2[pos][:, None] == s2[neg][None, :]).astype(float)
    v10_1, v01_1 = m1.mean(axis=1), m1.mean(axis=0)
    v10_2, v01_2 = m2.mean(axis=1), m2.mean(axis=0)
    var1 = v10_1.var(ddof=1) / n_pos + v01_1.var(ddof=1) / n_neg
    var2 = v10_2.var(ddof=1) / n_pos + v01_2.var(ddof=1) / n_neg
    cov = np.cov(v10_1, v10_2, ddof=1)[0, 1] / n_pos + np.cov(v01_1, v01_2, ddof=1)[0, 1] / n_neg
    var_d = float(var1 + var2 - 2.0 * cov)
    if var_d <= 0:
        return a1, a2, float("nan")
    z = (a1 - a2) / math.sqrt(var_d)
    return a1, a2, float(2.0 * sps.norm.sf(abs(z)))


def _paired_bootstrap_local(y, p1, p2, n_bootstrap, seed):
    y = np.asarray(y, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    n = min(len(y), len(p1), len(p2))
    if n < 5:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    diffs = np.empty(int(n_bootstrap))
    for b in range(int(n_bootstrap)):
        j = idx[b]
        diffs[b] = _rank_auc(y[j], p1[j]) - _rank_auc(y[j], p2[j])
    diffs = diffs[np.isfinite(diffs)]
    if diffs.size == 0:
        return float("nan"), float("nan")
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def _pairwise_dists(X):
    d = X[:, None, :] - X[None, :, :]
    return np.sqrt((d * d).sum(-1))


def _silhouette_local(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    uniq = sorted(set(y.tolist()))
    n = len(y)
    if n < 3 or len(uniq) < 2:
        return float("nan")
    D = _pairwise_dists(X)
    vals = np.zeros(n)
    for i in range(n):
        same = y == y[i]
        cnt = int(same.sum())
        a = float(D[i, same].sum() / (cnt - 1)) if cnt > 1 else 0.0
        b = float("inf")
        for c in uniq:
            if c != y[i]:
                b = min(b, float(D[i, y == c].mean()))
        m = max(a, b)
        vals[i] = 0.0 if not m > 0 else (b - a) / m
    return float(vals.mean())


def _dbi_local(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    uniq = sorted(set(y.tolist()))
    if len(uniq) < 2:
        return float("nan")
    cents, scat = {}, {}
    for c in uniq:
        pts = X[y == c]
        cen = pts.mean(axis=0)
        cents[c] = cen
        scat[c] = float(np.sqrt(((pts - cen) ** 2).sum(axis=1).mean()))
    vals = []
    for ci in uniq:
        best = 0.0
        for cj in uniq:
            if ci == cj:
                continue
            d = float(np.linalg.norm(cents[ci] - cents[cj]))
            if d > 0:
                best = max(best, (scat[ci] + scat[cj]) / d)
        vals.append(best)
    return float(np.mean(vals))


def _pick_float(node, keys):
    for k in keys:
        if isinstance(node, dict) and k in node:
            try:
                v = float(node[k])
                if np.isfinite(v):
                    return v
            except Exception:
                continue
    return float("nan")


def _call_delong(y, p1, p2):
    a1 = _rank_auc(y, p1)
    a2 = _rank_auc(y, p2)
    p = float("nan")
    if delong_roc_test is not None:
        try:
            res = delong_roc_test(np.asarray(y), np.asarray(p1), np.asarray(p2))
        except Exception:
            res = None
        if isinstance(res, dict):
            p = _pick_float(res, ("p", "p_value", "pvalue", "pval"))
        elif isinstance(res, (tuple, list)):
            nums = [float(v) for v in reversed(list(res)) if _is_num(v)]
            p = nums[0] if nums else float("nan")
        elif _is_num(res):
            p = float(res)
    if not np.isfinite(p):
        _, _, p = _delong_local(y, p1, p2)
    return a1, a2, p


def _call_bootstrap(y, p1, p2, n_bootstrap, seed):
    lo = hi = float("nan")
    if paired_bootstrap_ci is not None:
        res = None
        try:
            try:
                res = paired_bootstrap_ci(np.asarray(y), np.asarray(p1), np.asarray(p2), n_bootstrap=int(n_bootstrap), seed=int(seed))
            except TypeError:
                res = paired_bootstrap_ci(np.asarray(y), np.asarray(p1), np.asarray(p2), int(n_bootstrap), int(seed))
        except Exception:
            res = None
        if isinstance(res, dict):
            lo = _pick_float(res, ("low", "lo", "ci_low", "lower", "ci_lo"))
            hi = _pick_float(res, ("high", "hi", "ci_high", "upper", "ci_hi"))
        elif isinstance(res, (tuple, list)) and len(res) >= 2:
            lo, hi = float(res[0]), float(res[1])
    if not (np.isfinite(lo) and np.isfinite(hi)):
        lo, hi = _paired_bootstrap_local(y, p1, p2, n_bootstrap, seed)
    return lo, hi


def _geometry(X, ids):
    sil = dbi = float("nan")
    if compute_embedding_geometry is not None:
        try:
            res = compute_embedding_geometry(np.asarray(X, dtype=float), np.asarray(ids))
        except Exception:
            res = None
        if isinstance(res, dict):
            sil = _pick_float(res, ("silhouette", "sil", "silhouette_score"))
            dbi = _pick_float(res, ("davies_bouldin", "dbi", "davies_bouldin_index"))
    if not np.isfinite(sil):
        sil = _silhouette_local(X, ids)
    if not np.isfinite(dbi):
        dbi = _dbi_local(X, ids)
    return sil, dbi


def load_json_safe(path):
    try:
        with open(str(path), "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_json(obj, path):
    os.makedirs(os.path.dirname(str(path)) or ".", exist_ok=True)
    with open(str(path), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    return str(path)


def parse_named_inputs(items):
    runs = []
    for item in items or []:
        text = str(item).strip()
        if not text:
            continue
        if "=" in text:
            name, path = text.split("=", 1)
            name, path = name.strip(), path.strip()
            if not name:
                name = Path(path).stem
        else:
            name, path = Path(text).stem, text
        runs.append({"name": name, "path": path})
    return runs


def slug(text):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_") or "data"


def pct(value):
    try:
        v = float(value)
    except Exception:
        return float("nan")
    return v * 100.0 if 0.0 <= v <= 1.0 else v


def _first(node, *keys):
    for k in keys:
        if isinstance(node, dict) and k in node and _is_num(node[k]):
            return float(node[k])
    return float("nan")


_EVAL_CACHE = {}


def load_eval_run(run):
    if isinstance(run, dict) and "path" in run:
        name, path = str(run.get("name") or Path(str(run["path"])).stem), str(run["path"])
    else:
        path = str(run)
        name = Path(path).stem
    key = name + "::" + path
    if key in _EVAL_CACHE:
        return _EVAL_CACHE[key]
    entry = {"name": name, "path": path, "benchmark": None, "summary": None, "calibration": None, "perturbations": None, "preds": {}}
    if not os.path.isdir(path):
        print(f"[skip] eval dir not found: {path}")
        _EVAL_CACHE[key] = entry
        return entry
    entry["summary"] = load_json_safe(os.path.join(path, "summary.json"))
    entry["calibration"] = load_json_safe(os.path.join(path, "calibration.json"))
    entry["perturbations"] = load_json_safe(os.path.join(path, "perturbations.json"))
    pred_dir = os.path.join(path, "predictions")
    if os.path.isdir(pred_dir):
        for fname in sorted(os.listdir(pred_dir)):
            if fname.endswith(".npz"):
                try:
                    bundle = np.load(os.path.join(pred_dir, fname), allow_pickle=True)
                    entry["preds"][Path(fname).stem] = {k: bundle[k] for k in bundle.files}
                    bundle.close()
                except Exception:
                    print(f"[skip] unreadable predictions file: {fname}")
    if not entry["benchmark"] and isinstance(entry["summary"], dict) and entry["summary"].get("benchmark"):
        entry["benchmark"] = str(entry["summary"]["benchmark"])
    _EVAL_CACHE[key] = entry
    return entry


def select_pred(entry, benchmark_name=None):
    if not entry["preds"]:
        return None, None
    if benchmark_name:
        want = slug(benchmark_name).lower()
        for stem in sorted(entry["preds"]):
            if slug(stem).lower() == want:
                return stem, entry["preds"][stem]
        for stem in sorted(entry["preds"]):
            low = slug(stem).lower()
            if want in low or low in want:
                return stem, entry["preds"][stem]
        return None, None
    if len(entry["preds"]) == 1:
        stem = next(iter(entry["preds"]))
        return stem, entry["preds"][stem]
    return None, None


def _fmt_cell(value):
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if _is_num(value):
        v = float(value)
        if math.isnan(v):
            return "--"
        if v != 0.0 and abs(v) < 0.0001:
            return "<0.0001"
        if v != 0.0 and abs(v) < 0.01:
            return f"{v:.4f}"
        if abs(v) >= 1000.0:
            return f"{v:.1f}"
        return f"{v:.2f}"
    return str(value)


def _latex_escape(text):
    text = str(text)
    for ch, rep in (("&", r"\&"), ("%", r"\%"), ("_", r"\_")):
        text = text.replace(ch, rep)
    return text


def _best_indices(rows, col):
    vals, idxs = [], []
    for i, row in enumerate(rows):
        if col < len(row) and _is_num(row[col]) and math.isfinite(float(row[col])):
            vals.append(float(row[col]))
            idxs.append(i)
    order_max = sorted(range(len(idxs)), key=lambda k: (-vals[k], idxs[k]))
    order_min = sorted(range(len(idxs)), key=lambda k: (vals[k], idxs[k]))
    return [idxs[k] for k in order_max], [idxs[k] for k in order_min]


def _decorate(cells, rows, bold_max_cols, bold_min_cols, wrap):
    if not cells:
        return cells
    for col in range(len(cells[0])):
        idx_max, idx_min = _best_indices(rows, col)
        for rank, idx in enumerate(idx_max[:2]):
            if col in bold_max_cols:
                cells[idx][col] = wrap(cells[idx][col], rank)
        for rank, idx in enumerate(idx_min[:2]):
            if col in bold_min_cols:
                cells[idx][col] = wrap(cells[idx][col], rank)
    return cells


def _latex_rank(cell, rank):
    if rank == 0:
        return r"\textbf{" + cell + "}"
    if rank == 1:
        return r"\underline{" + cell + "}"
    return cell


def _md_rank(cell, rank):
    if rank == 0:
        return f"**{cell}**"
    if rank == 1:
        return f"*{cell}*"
    return cell


def format_latex_booktabs(headers, rows, caption, label, bold_max_cols=None, bold_min_cols=None):
    headers = [str(h) for h in headers]
    bmax, bmin = set(bold_max_cols or []), set(bold_min_cols or [])
    cells = [[_fmt_cell(v) for v in row] for row in rows]
    _decorate(cells, rows, bmax, bmin, _latex_rank)
    if not label:
        label = "tab:" + slug(caption or "table")
    align = "l" + "c" * max(len(headers) - 1, 0)
    out = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{" + _latex_escape(caption or "") + "}",
        r"\label{" + str(label) + "}",
        r"\begin{tabular}{" + align + "}",
        r"\toprule",
        " & ".join(_latex_escape(h) for h in headers) + r" \\",
        r"\midrule",
    ]
    for row in cells:
        out.append(" & ".join(_latex_escape(c) for c in row) + r" \\")
    out.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(out) + "\n"


def format_markdown_table(headers, rows, bold_max_cols=None, bold_min_cols=None):
    headers = [str(h) for h in headers]
    bmax, bmin = set(bold_max_cols or []), set(bold_min_cols or [])
    cells = [[_fmt_cell(v) for v in row] for row in rows]
    _decorate(cells, rows, bmax, bmin, _md_rank)
    widths = [len(h) for h in headers]
    for row in cells:
        for c, cell in enumerate(row):
            widths[c] = max(widths[c], len(cell))
    lines = ["| " + " | ".join(headers[c].ljust(widths[c]) for c in range(len(headers))) + " |"]
    lines.append("|" + "|".join("-" * (widths[c] + 2) for c in range(len(headers))) + "|")
    for row in cells:
        lines.append("| " + " | ".join(row[c].ljust(widths[c]) for c in range(len(headers))) + " |")
    return "\n".join(lines) + "\n"


def save_table_bundle(out_dir, stem, headers, rows, caption, label, bold_max_cols=None, bold_min_cols=None):
    os.makedirs(str(out_dir), exist_ok=True)
    tex = os.path.join(str(out_dir), stem + ".tex")
    md = os.path.join(str(out_dir), stem + ".md")
    csvp = os.path.join(str(out_dir), stem + ".csv")
    with open(tex, "w", encoding="utf-8") as f:
        f.write(format_latex_booktabs(headers, rows, caption, label, bold_max_cols, bold_min_cols))
    with open(md, "w", encoding="utf-8") as f:
        f.write(format_markdown_table(headers, rows, bold_max_cols, bold_min_cols))
    with open(csvp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([str(h) for h in headers])
        for row in rows:
            w.writerow([_fmt_cell(v) for v in row])
    print(f"[table] {stem} -> .tex/.md/.csv in {out_dir}")
    return {"tex": tex, "md": md, "csv": csvp}


def save_figure(fig, out_dir, stem, formats):
    os.makedirs(str(out_dir), exist_ok=True)
    paths = []
    for ext in list(formats or ["pdf", "png"]):
        path = os.path.join(str(out_dir), f"{stem}.{ext}")
        try:
            fig.savefig(path, dpi=300, bbox_inches="tight", format=ext)
            paths.append(path)
        except Exception as exc:
            print(f"[warn] failed to save {path}: {exc}")
    plt.close(fig)
    if paths:
        print(f"[figure] {stem} -> {', '.join(paths)}")
    return paths


def _pred_video_keys(pred, n):
    """Video keys for aggregation. evaluate_v3 writes "<manipulation>/<compression>/<id>"; for older
    npz files with bare ids, rebuild that key so the four FF++ fakes of one source pair stay apart."""
    ids = [str(v) for v in np.asarray(pred["video_ids"]).reshape(-1)[:n]]
    if "raw_video_ids" in pred or "manipulations" not in pred:
        return ids
    manips = [str(m) for m in np.asarray(pred["manipulations"]).reshape(-1)[:n]]
    comps = [str(c) for c in np.asarray(pred["compressions"]).reshape(-1)[:n]] if "compressions" in pred else [""] * len(ids)
    return ["/".join(part for part in (m, c, v) if part) for m, c, v in zip(manips, comps, ids)]


def _video_level(labels, probs, video_ids):
    labels = np.asarray(labels, dtype=float).reshape(-1)
    probs = np.asarray(probs, dtype=float).reshape(-1)
    ids = np.asarray([str(v) for v in np.asarray(video_ids).reshape(-1)])
    n = min(len(labels), len(probs), len(ids))
    if n == 0:
        return np.zeros(0), np.zeros(0), []
    sums, counts, vlab = {}, {}, {}
    for i in range(n):
        key = ids[i]
        sums[key] = sums.get(key, 0.0) + probs[i]
        counts[key] = counts.get(key, 0) + 1
        vlab[key] = labels[i]
    keys = sorted(sums)
    return np.array([vlab[k] for k in keys]), np.array([sums[k] / counts[k] for k in keys]), keys


def _stars(p):
    if p is None or not np.isfinite(p):
        return "--"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def _fmt_ci(lo, hi):
    if np.isfinite(lo) and np.isfinite(hi):
        return f"[{lo * 100:.2f}, {hi * 100:.2f}]"
    return "--"


def run_pairwise_stat_tests(eval_runs, baseline_name="Baseline_ResNet", n_bootstrap=2000, seed=42, out_dir="tables"):
    runs = [load_eval_run(r) for r in (eval_runs or [])]
    runs = [r for r in runs if r["preds"]]
    if not runs:
        print("[skip] statistical tests: no predictions/*.npz found")
        return {"results": [], "paths": {}}
    base_by_stem = {}
    for r in runs:
        if r["name"] == baseline_name:
            for stem in r["preds"]:
                base_by_stem.setdefault(stem, r)
    if not base_by_stem:
        print(f"[skip] statistical tests: baseline '{baseline_name}' has no predictions")
        return {"results": [], "paths": {}}
    rows, records = [], []
    for run in runs:
        if run["name"] == baseline_name:
            continue
        for stem in sorted(run["preds"]):
            base = base_by_stem.get(stem)
            pred = run["preds"][stem]
            if base is None or "labels" not in pred or "probs" not in pred:
                continue
            bpred = base["preds"][stem]
            if "labels" not in bpred or "probs" not in bpred:
                continue
            n = min(len(pred["labels"]), len(pred["probs"]), len(bpred["labels"]), len(bpred["probs"]))
            if n < 10:
                continue
            y = np.asarray(pred["labels"][:n], dtype=float)
            p1 = np.asarray(bpred["probs"][:n], dtype=float)
            p2 = np.asarray(pred["probs"][:n], dtype=float)
            if "video_ids" in pred and "video_ids" in bpred:
                vlab, vp1, _ = _video_level(pred["labels"][:n], bpred["probs"][:n], _pred_video_keys(bpred, n))
                _, vp2, _ = _video_level(pred["labels"][:n], pred["probs"][:n], _pred_video_keys(pred, n))
            else:
                vlab, vp1, vp2 = y, p1, p2
            m = min(len(vlab), len(vp1), len(vp2))
            vlab, vp1, vp2 = vlab[:m], vp1[:m], vp2[:m]
            a1, a2, p_dl = _call_delong(y, p1, p2)
            lo, hi = _call_bootstrap(vlab, vp1, vp2, n_bootstrap, seed)
            p_wx = float("nan")
            if m >= 10 and float(np.max(np.abs(vp1 - vp2))) > 1e-12:
                try:
                    p_wx = float(sps.wilcoxon(vp1, vp2).pvalue)
                except Exception:
                    p_wx = float("nan")
            rows.append([stem, f"{run['name']} vs {baseline_name}", a1 * 100.0, a2 * 100.0, (a2 - a1) * 100.0, p_dl, _fmt_ci(lo, hi), p_wx, _stars(p_dl)])
            records.append({"dataset": stem, "model": run["name"], "baseline": baseline_name, "auc_baseline": a1, "auc_model": a2, "delta_auc": a2 - a1, "delong_p": p_dl, "bootstrap_ci95": [lo, hi], "wilcoxon_p": p_wx, "significance": _stars(p_dl), "n_frames": int(n), "n_videos": int(m)})
    if not rows:
        print("[skip] statistical tests: no comparable model/dataset pairs")
        return {"results": [], "paths": {}}
    headers = ["Dataset", "Comparison", "Baseline AUC (%)", "Model AUC (%)", "Delta AUC (%)", "DeLong p", "Delta AUC 95% CI (%)", "Wilcoxon p", "Sig."]
    paths = save_table_bundle(out_dir, "statistical_tests_table", headers, rows, f"Pairwise statistical comparison against {baseline_name} (DeLong, paired bootstrap, Wilcoxon).", "tab:statistical_tests", bold_max_cols={3, 4})
    paths["json"] = save_json({"baseline": baseline_name, "n_bootstrap": int(n_bootstrap), "seed": int(seed), "comparisons": records}, os.path.join(str(out_dir), "statistical_tests_table.json"))
    return {"results": records, "paths": paths}


def _normalize_seed_groups(seed_groups):
    groups = []
    if seed_groups is None:
        return groups
    if isinstance(seed_groups, dict):
        for name, dirs in seed_groups.items():
            lst = list(dirs) if isinstance(dirs, (list, tuple)) else [dirs]
            groups.append((str(name), lst))
        return groups
    items = seed_groups if isinstance(seed_groups, (list, tuple)) else [seed_groups]
    for item in items:
        if isinstance(item, dict) and ("dirs" in item or "paths" in item):
            groups.append((str(item.get("name", "group")), list(item.get("dirs") or item.get("paths"))))
        elif isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str):
            lst = list(item[1]) if isinstance(item[1], (list, tuple)) else [item[1]]
            groups.append((str(item[0]), lst))
        else:
            groups.append(("all", [str(item)]))
    return groups


_METRIC_EXCLUDE = {"seed", "epoch", "run_id", "fold", "trial"}
_METRIC_PREF = ["video_auc", "frame_auc", "video_ap", "frame_ap", "accuracy", "f1", "video_f1", "ece"]


def aggregate_multiseed(seed_groups, out_dir="tables"):
    cleaned = []
    for name, dirs in _normalize_seed_groups(seed_groups):
        sums = [load_json_safe(os.path.join(str(d), "summary.json")) for d in dirs]
        sums = [s for s in sums if isinstance(s, dict)]
        if sums:
            cleaned.append((str(name), sums))
    if not cleaned:
        print("[skip] multiseed aggregation: no seed summaries found")
        return {"results": [], "paths": {}}
    keys = []
    for _, sums in cleaned:
        for s in sums:
            for k, v in s.items():
                if k not in _METRIC_EXCLUDE and _is_num(v) and k not in keys:
                    keys.append(k)
    ordered = [k for k in _METRIC_PREF if k in keys] + sorted(k for k in keys if k not in _METRIC_PREF)
    rows, records = [], []
    for key in ordered:
        row = [key]
        for name, sums in cleaned:
            vals = np.array([float(s[key]) for s in sums if key in s], dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                row.extend(["--", "--"])
                continue
            mean = float(vals.mean())
            std = float(vals.std(ddof=1)) if vals.size > 1 else 0.0
            half = float(sps.t.ppf(0.975, vals.size - 1)) * std / math.sqrt(vals.size) if vals.size > 1 else 0.0
            row.append(f"{mean:.4f} ({std:.4f})")
            row.append(f"[{mean - half:.4f}, {mean + half:.4f}]")
            records.append({"group": name, "metric": key, "mean": mean, "std": std, "ci95_low": mean - half, "ci95_high": mean + half, "n_seeds": int(vals.size)})
        rows.append(row)
    headers = ["Metric"]
    for name, _ in cleaned:
        headers.extend([f"{name} mean (sd)", f"{name} 95% t-CI"])
    paths = save_table_bundle(out_dir, "multiseed_summary_table", headers, rows, "Multi-seed aggregation: mean (sd) and 95% t-CI per metric.", "tab:multiseed")
    paths["json"] = save_json({"groups": [n for n, _ in cleaned], "records": records}, os.path.join(str(out_dir), "multiseed_summary_table.json"))
    return {"results": records, "paths": paths}


def _load_report(item):
    if isinstance(item, dict) and ("path" in item or "json" in item or "file" in item):
        path = str(item.get("path") or item.get("json") or item.get("file"))
        return str(item.get("name") or Path(path).stem), load_json_safe(path)
    if isinstance(item, dict):
        name = str(item.get("name") or item.get("model") or "model")
        if any(k in item for k in ("gflops", "params_m", "fps", "faithfulness", "deletion_auc", "sanity")):
            return name, item
        return name, item.get("summary") if isinstance(item.get("summary"), dict) else None
    parsed = parse_named_inputs([item])[0] if str(item).strip() else None
    if parsed is None:
        return "model", None
    return parsed["name"], load_json_safe(parsed["path"])


_LOC_ORDER = ["CS", "CC", "BW", "GNC", "GB", "JPEG", "VC", "Avg-3", "Avg-4", "Blind_Center_Mask"]


def _localization_rows(runs):
    per_run, keys = [], []
    for r in runs:
        loc = r["summary"].get("localization") if isinstance(r["summary"], dict) else None
        loc = loc if isinstance(loc, dict) else {}
        per_run.append({str(k): float(v) for k, v in loc.items() if _is_num(v)})
        for k in per_run[-1]:
            if k not in keys:
                keys.append(k)
    if not keys:
        return [], []
    ordered = [k for k in _LOC_ORDER if k in keys] + sorted(k for k in keys if k not in _LOC_ORDER)
    headers = ["Model", "Benchmark"] + ordered
    rows = []
    for r, loc in zip(runs, per_run):
        bench = str((r["summary"] or {}).get("benchmark") or r["benchmark"] or "--")
        rows.append([r["name"], bench] + [pct(loc.get(k, float("nan"))) for k in ordered])
    return rows, headers


def _hardware_rows(hardware_runs):
    entries = []
    for item in hardware_runs or []:
        name, data = _load_report(item)
        if isinstance(data, dict) and any(k in data for k in ("params_m", "params", "gflops", "fps", "latency_ms")):
            entries.append((str(name), data))
    if not entries:
        return [], []
    headers = ["Model", "Params (M)", "GFLOPs", "FPS", "Latency (ms)", "Peak Mem (MB)"]
    rows = [[name, _first(d, "params_m", "params", "parameters_m"), _first(d, "gflops", "flops_g", "gmacs"), _first(d, "fps", "throughput_fps"), _first(d, "latency_ms", "inference_ms"), _first(d, "peak_memory_mb", "memory_mb", "mem_mb")] for name, d in entries]
    return rows, headers


def _flatten_numeric(data, prefix=""):
    out = {}
    if not isinstance(data, dict):
        return out
    for k, v in data.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, bool):
            continue
        if _is_num(v):
            out[key] = float(v)
        elif isinstance(v, dict):
            out.update(_flatten_numeric(v, key))
    return out


def _xai_rows(xai_runs):
    entries = []
    for item in xai_runs or []:
        name, data = _load_report(item)
        if isinstance(data, dict):
            entries.append((str(name), data))
    if not entries:
        return [], [], set(), set()
    flat = {name: _flatten_numeric(data) for name, data in entries}
    keys = []
    for f in flat.values():
        for k in f:
            if k not in keys:
                keys.append(k)
    if not keys:
        return [], [], set(), set()
    pref = ["deletion", "insertion", "pointing", "sufficiency", "completeness", "sanity", "stability", "infidelity"]
    ordered = []
    for p in pref:
        for k in keys:
            if p in k.lower() and k not in ordered:
                ordered.append(k)
    ordered += sorted(k for k in keys if k not in ordered)
    headers = ["Model"] + ordered
    rows = [[name] + [flat[name].get(k, float("nan")) for k in ordered] for name in flat]
    bmax, bmin = set(), set()
    for c, k in enumerate(ordered, start=1):
        if any(t in k.lower() for t in ("infidelity", "ssim", "error", "randomization", "entropy")):
            bmin.add(c)
        else:
            bmax.add(c)
    return rows, headers, bmax, bmin


def build_summary_tables(eval_runs, hardware_runs=None, xai_runs=None, out_dir="tables"):
    paths = {}
    runs = [load_eval_run(r) for r in (eval_runs or [])]
    runs = [r for r in runs if isinstance(r["summary"], dict)]
    if runs:
        headers = ["Model", "Benchmark", "Video AUC (%)", "Frame AUC (%)", "Video AP (%)", "Video F1 (%)"]
        rows = [[r["name"], str(r["summary"].get("benchmark") or r["benchmark"] or "--"), pct(_first(r["summary"], "video_auc", "auc")), pct(_first(r["summary"], "frame_auc")), pct(_first(r["summary"], "video_ap", "video_auprc")), pct(_first(r["summary"], "video_f1", "f1"))] for r in runs]
        paths["detection_main_table"] = save_table_bundle(out_dir, "detection_main_table", headers, rows, "Main detection performance across benchmarks.", "tab:detection_main", bold_max_cols=set(range(2, len(headers))))
        loc_rows, loc_headers = _localization_rows(runs)
        if loc_rows:
            paths["localization_table"] = save_table_bundle(out_dir, "localization_table", loc_headers, loc_rows, "Manipulation localization AUC (percent) by family.", "tab:localization", bold_max_cols=set(range(2, len(loc_headers))))
        else:
            print("[skip] localization_table: no localization metrics in summaries")
    else:
        print("[skip] detection_main_table/localization_table: no summary.json metrics found")
    hw_rows, hw_headers = _hardware_rows(hardware_runs)
    if hw_rows:
        paths["hardware_efficiency_table"] = save_table_bundle(out_dir, "hardware_efficiency_table", hw_headers, hw_rows, "Hardware efficiency report.", "tab:hardware", bold_min_cols={1, 2, 4, 5}, bold_max_cols={3})
    else:
        print("[skip] hardware_efficiency_table: no hardware reports found")
    xai_rows, xai_headers, bmax, bmin = _xai_rows(xai_runs)
    if xai_rows:
        paths["xai_summary_table"] = save_table_bundle(out_dir, "xai_summary_table", xai_headers, xai_rows, "Explainability (XAI) summary.", "tab:xai", bold_max_cols=bmax, bold_min_cols=bmin)
    else:
        print("[skip] xai_summary_table: no XAI reports found")
    return paths


def _roc_from(pred):
    fpr, tpr = pred.get("roc_fpr"), pred.get("roc_tpr")
    if fpr is not None and tpr is not None and len(fpr) == len(tpr) and len(fpr) > 1:
        fpr, tpr = np.asarray(fpr, dtype=float), np.asarray(tpr, dtype=float)
        if fpr[0] > fpr[-1]:
            fpr, tpr = fpr[::-1], tpr[::-1]
        return fpr, tpr
    if "labels" in pred and "probs" in pred and len(pred["labels"]) == len(pred["probs"]) and len(pred["labels"]) > 1:
        return _roc_curve_local(pred["labels"], pred["probs"])
    return None, None


def plot_roc_with_lowfpr_inset(eval_runs, benchmark_name="FaceForensics++", out_dir="figures", formats=("pdf", "png")):
    curves = []
    for r in [load_eval_run(x) for x in (eval_runs or [])]:
        _, pred = select_pred(r, benchmark_name)
        if pred is None:
            continue
        fpr, tpr = _roc_from(pred)
        if fpr is not None:
            curves.append((r["name"], fpr, tpr))
    if not curves:
        print(f"[skip] ROC figure: no predictions for benchmark '{benchmark_name}'")
        return []
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    for i, (name, fpr, tpr) in enumerate(curves):
        auc = _auc_from_curve(fpr, tpr) * 100.0
        tpr1 = float(np.interp(0.01, fpr, tpr)) * 100.0
        ax.plot(fpr * 100.0, tpr * 100.0, color=OKABE_ITO[i % 8], lw=1.6, linestyle=LINESTYLES[i % 4], label=f"{name}: AUC {auc:.1f}, TPR@1%FPR {tpr1:.1f}")
    ax.plot([0, 100], [0, 100], color="#999999", lw=0.9, linestyle=":")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xlabel("False Positive Rate (%)")
    ax.set_ylabel("True Positive Rate (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=max(1, len(curves) // 2), fontsize=7)
    child = ax.inset_axes([0.44, 0.04, 0.50, 0.42])
    for i, (name, fpr, tpr) in enumerate(curves):
        child.plot(fpr * 100.0, tpr * 100.0, color=OKABE_ITO[i % 8], lw=1.3, linestyle=LINESTYLES[i % 4])
    child.set_xlim(0.0, 15.0)
    child.set_ylim(60.0, 100.0)
    child.set_title("zoom: FPR 0-15 (%)", fontsize=7)
    child.tick_params(labelsize=6)
    for sp in child.spines.values():
        sp.set_visible(True)
    ax.indicate_inset_zoom(child, edgecolor="#666666", alpha=0.7)
    return save_figure(fig, out_dir, f"roc_lowfpr_{slug(benchmark_name)}", formats)


_PERT_NAMES = ["CS", "CC", "BW", "GNC", "GB", "JPEG", "VC"]


def _pert_levels(pert, name, aliases=()):
    node = None
    for key in (name,) + tuple(aliases):
        if isinstance(pert, dict) and isinstance(pert.get(key), dict):
            node = pert[key]
            break
    if node is None and isinstance(pert, dict):
        for key, val in pert.items():
            if isinstance(val, dict) and str(name).lower() in str(key).lower():
                node = val
                break
    out = {}
    for k, v in (node or {}).items():
        try:
            out[float(str(k).split("_")[-1])] = float(v)
        except Exception:
            continue
    return out


def _clean_auc(pert):
    for k in ("clean_video_auc", "clean_auc", "clean"):
        if k in pert:
            v = pert[k]
            v = _first(v, "video_auc", "auc") if isinstance(v, dict) else (float(v) if _is_num(v) else float("nan"))
            if np.isfinite(v):
                return pct(v)
    return float("nan")


def plot_perturbation_robustness(eval_runs, out_dir="figures", formats=("pdf", "png")):
    runs, seen = [], set()
    for r in [load_eval_run(x) for x in (eval_runs or [])]:
        if r["perturbations"] and r["name"] not in seen:
            seen.add(r["name"])
            runs.append(r)
    if not runs:
        print("[skip] perturbation figure: no perturbations.json found")
        return []
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6.2))
    axes = np.asarray(axes).reshape(-1)
    for i, r in enumerate(runs[:8]):
        color, ls, mk = OKABE_ITO[i % 8], LINESTYLES[i % 4], MARKERS[i % 8]
        pert = r["perturbations"]
        clean = _clean_auc(pert)
        for j, name in enumerate(_PERT_NAMES):
            ax = axes[j]
            if np.isfinite(clean):
                ax.axhline(clean, color=color, linestyle=":", lw=1.0, alpha=0.55)
            series = _pert_levels(pert, name)
            if series:
                xs = sorted(series)
                ax.plot(xs, [pct(series[x]) for x in xs], color=color, linestyle=ls, marker=mk, ms=4, lw=1.5, label=(r["name"] if j == 0 else None))
                if set(xs) == {1.0, 2.0, 3.0, 4.0, 5.0}:
                    ax.set_xticks([1, 2, 3, 4, 5])
        ax = axes[7]
        if np.isfinite(clean):
            ax.axhline(clean, color=color, linestyle=":", lw=1.0, alpha=0.55)
        h264 = _pert_levels(pert, "H264", ("H.264", "h264_crf", "H264_CRF", "h264"))
        if h264:
            xs = sorted(h264)
            ax.plot(xs, [pct(h264[x]) for x in xs], color=color, linestyle=ls, marker=mk, ms=4, lw=1.5)
    titles = _PERT_NAMES + ["H.264"]
    for j, ax in enumerate(axes):
        ax.set_ylim(50.0, 100.0)
        ax.set_title(titles[j])
        ax.set_xlabel("CRF" if j == 7 else "Level")
    axes[0].set_ylabel("Video AUC (%)")
    axes[4].set_ylabel("Video AUC (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(4, len(handles)), fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return save_figure(fig, out_dir, "perturbation_robustness", formats)


def _curve(hist, *keys):
    for k in keys:
        v = hist.get(k) if isinstance(hist, dict) else None
        if isinstance(v, list) and v:
            try:
                return [float(x) for x in v]
            except Exception:
                continue
    return []


def _hist_epochs(hist, n):
    for k in ("epochs", "epoch_idx"):
        v = hist.get(k)
        if isinstance(v, list) and len(v) == n:
            return [float(x) for x in v]
    return list(range(1, n + 1))


def _load_history(item):
    if isinstance(item, dict) and ("path" in item or "history" in item):
        path = str(item.get("path") or item.get("history"))
        return str(item.get("name") or Path(path).stem), (load_json_safe(path) or item)
    if isinstance(item, dict) and ("train_loss" in item or "gates" in item):
        return str(item.get("name") or "model"), item
    parsed = parse_named_inputs([item])[0]
    return parsed["name"], load_json_safe(parsed["path"])


def plot_training_and_gates(train_runs, out_dir="figures", formats=("pdf", "png")):
    hists = [(n, h) for n, h in (_load_history(x) for x in (train_runs or [])) if isinstance(h, dict)]
    if not hists:
        print("[skip] training figure: no train_history.json found")
        return []
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.8, 4.6))
    ax_l2 = ax_l.twinx()
    ax_l2.grid(False)
    ax_l2.spines["top"].set_visible(False)
    stage_x = None
    for i, (name, h) in enumerate(hists):
        color = OKABE_ITO[i % 8]
        tr = _curve(h, "train_loss", "loss_train")
        vl = _curve(h, "val_loss", "loss_val")
        auc = _curve(h, "val_video_auc", "val_auc")
        n = max(len(tr), len(vl), len(auc))
        if n == 0:
            continue
        xs = _hist_epochs(h, n)
        if tr:
            ax_l.plot(xs[: len(tr)], tr, color=color, lw=1.6, label=f"{name} train loss")
        if vl:
            ax_l.plot(xs[: len(vl)], vl, color=color, lw=1.4, linestyle="--", label=f"{name} val loss")
        if auc:
            ax_l2.plot(xs[: len(auc)], auc, color=color, lw=1.2, linestyle=":", marker=MARKERS[i % 8], ms=3, label=f"{name} val video AUC")
        if stage_x is None:
            for k in ("stage2_start", "stage2_start_epoch", "stage2_epoch", "stage_2_start"):
                if _is_num(h.get(k)):
                    stage_x = float(h[k])
                    break
    ax_l.set_ylim(bottom=0.0)
    ax_l.set_xlabel("Epoch")
    ax_l.set_ylabel("Loss")
    ax_l2.set_ylabel("Val Video-AUC")
    ax_l.set_title("Training dynamics")
    if stage_x is not None:
        ax_l.axvline(stage_x, color="#666666", lw=1.0, linestyle="--")
        ax_l.text(stage_x * 1.03, 0.03, "Stage-2", rotation=90, fontsize=7, color="#666666", va="bottom")
    h1, l1 = ax_l.get_legend_handles_labels()
    h2, l2 = ax_l2.get_legend_handles_labels()
    if h1 or h2:
        ax_l.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=max(1, (len(h1) + len(h2)) // max(len(hists), 1)), fontsize=7)
    ax_r.set_title("Intrinsic PHD-Net gates")
    ax_r.set_xlabel("Epoch")
    gate_hist = next((h for _, h in hists if isinstance(h.get("gates"), dict) and h["gates"]), None)
    if gate_hist is None:
        ax_r.text(0.5, 0.5, "gate trajectories unavailable", ha="center", va="center", transform=ax_r.transAxes, fontsize=9)
        return save_figure(fig, out_dir, "training_and_gates", formats)
    g = gate_hist["gates"]
    gate_labels = {"alpha": r"$\alpha$", "gamma_s": r"$\gamma_s$", "gamma_f": r"$\gamma_f$", "eta": r"$\eta$", "tau": r"$\tau$"}
    n_gate = max([len(_curve(g, k)) for k in gate_labels] + [0])
    bands = g.get("band_scales")
    band_series = []
    if isinstance(bands, list) and bands and isinstance(bands[0], list):
        if n_gate and len(bands) == n_gate:
            band_series = [list(map(float, b)) for b in zip(*bands)]
        else:
            band_series = [[float(x) for x in b] for b in bands]
        n_gate = max([n_gate] + [len(b) for b in band_series])
    xs = _hist_epochs(gate_hist, max(n_gate, 1))
    for j, key in enumerate(("alpha", "gamma_s", "gamma_f", "eta", "tau")):
        vals = _curve(g, key)
        if vals:
            ax_r.plot(xs[: len(vals)], vals, color=OKABE_ITO[j % 8], lw=1.6, label=gate_labels.get(key, key))
    for j, band in enumerate(band_series):
        ax_r.plot(xs[: len(band)], band, color=OKABE_ITO[(4 + j) % 8], lw=1.2, linestyle=LINESTYLES[(1 + j) % 4], label=f"band scale {j + 1}")
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, fontsize=7)
    return save_figure(fig, out_dir, "training_and_gates", formats)


def _pca2(X):
    A = np.asarray(X, dtype=float)
    Xc = A - A.mean(axis=0)
    try:
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        return Xc @ Vt[:2].T
    except Exception:
        return Xc[:, :2] if Xc.shape[1] >= 2 else np.zeros((len(Xc), 2))


def _embed_2d(X, seed):
    n = len(X)
    if n >= 10:
        try:
            from sklearn.manifold import TSNE

            perp = float(min(30.0, max(2.0, (n - 1) / 3.0)))
            pts = TSNE(n_components=2, perplexity=perp, init="pca", random_state=int(seed)).fit_transform(np.asarray(X, dtype=float))
            return np.asarray(pts, dtype=float), "t-SNE"
        except Exception:
            pass
    return _pca2(X), "PCA"


def plot_tsne_embeddings(eval_runs, benchmark_name="FaceForensics++", out_dir="figures", formats=("pdf", "png"), seed=42):
    data = []
    for r in [load_eval_run(x) for x in (eval_runs or [])]:
        _, pred = select_pred(r, benchmark_name)
        z, lab = (pred or {}).get("z_ccm_embeddings"), (pred or {}).get("emb_labels")
        if z is not None and lab is not None and len(z) >= 4 and len(z) == len(lab):
            data.append((r["name"], np.asarray(z, dtype=float), np.asarray(lab).astype(str)))
    if not data:
        print(f"[skip] embedding figure: no z_ccm_embeddings for benchmark '{benchmark_name}'")
        return []
    ncols = min(len(data), 3)
    nrows = math.ceil(len(data) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 4.0 * nrows), squeeze=False)
    fam_palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    for i, (name, X, labs) in enumerate(data):
        ax = axes[i // ncols][i % ncols]
        pts, method = _embed_2d(X, seed)
        uniq = sorted(set(labs.tolist()))
        real = {k for k in uniq if k.strip().lower() in ("real", "genuine", "authentic", "live", "0")}
        fams = [k for k in uniq if k not in real]
        cmap = {k: fam_palette[j % len(fam_palette)] for j, k in enumerate(fams)}
        cmap.update({k: "#000000" for k in real})
        cluster_keys = fams + sorted(real)
        ids = np.zeros(len(labs), dtype=int)
        for j, k in enumerate(cluster_keys):
            ids[labs == k] = j
            mask = labs == k
            ax.scatter(pts[mask, 0], pts[mask, 1], s=12, c=cmap[k], marker=MARKERS[(j + 1) % 8], alpha=0.8, linewidths=0.0, label=k)
            if int(mask.sum()) >= 3:
                try:
                    C = np.cov(pts[mask].T)
                    evals, evecs = np.linalg.eigh(C)
                    order = np.argsort(evals)[::-1]
                    vec = evecs[:, order[0]]
                    angle = math.degrees(math.atan2(vec[1], vec[0]))
                    mu = pts[mask].mean(axis=0)
                    ax.add_patch(Ellipse(mu, 2.0 * math.sqrt(max(evals[order[0]], 0.0)), 2.0 * math.sqrt(max(evals[order[1]], 0.0)), angle=angle, fill=False, edgecolor=cmap[k], lw=0.9, linestyle="--", alpha=0.85))
                except Exception:
                    pass
        sil, dbi = _geometry(pts, ids)
        ax.set_title(f"{name} ({method})", fontsize=9)
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.text(0.02, 0.02, f"Silhouette = {sil:.3f}\nDavies-Bouldin = {dbi:.3f}", transform=ax.transAxes, fontsize=7, va="bottom", ha="left", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#AAAAAA", alpha=0.85))
        ax.legend(loc="upper right", fontsize=6, frameon=True, framealpha=0.75, handletextpad=0.2, borderpad=0.3)
    for j in range(len(data), nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig.tight_layout()
    return save_figure(fig, out_dir, f"tsne_embeddings_{slug(benchmark_name)}", formats)


def plot_pareto_efficiency(eval_runs, hardware_runs, out_dir="figures", formats=("pdf", "png")):
    aucs = {}
    for r in [load_eval_run(x) for x in (eval_runs or [])]:
        if isinstance(r["summary"], dict):
            v = _first(r["summary"], "video_auc", "auc")
            if np.isfinite(v):
                aucs.setdefault(r["name"], []).append(pct(v))
    hw_rows, _ = _hardware_rows(hardware_runs)
    pts = []
    for i, row in enumerate(hw_rows):
        name, params, gflops = row[0], row[1], row[2]
        mean_auc = float(np.mean(aucs[name])) if name in aucs else float("nan")
        if not (np.isfinite(params) and np.isfinite(gflops) and np.isfinite(mean_auc)):
            continue
        pts.append((float(gflops), mean_auc, float(params), name, i))
    if len(pts) < 2:
        print("[skip] pareto figure: fewer than two complete (GFLOPs, AUC) points")
        return []
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for gflops, auc, params, name, i in pts:
        ax.scatter(gflops, auc, s=max(params, 0.05) * 60.0, c=OKABE_ITO[i % 8], alpha=0.75, edgecolors="#333333", linewidths=0.8, zorder=3)
        ax.annotate(name, (gflops, auc), textcoords="offset points", xytext=(8, 6), fontsize=8)
    frontier, best = [], -float("inf")
    for gflops, auc, params, name, i in sorted(pts, key=lambda t: (t[0], -t[1])):
        if auc > best:
            frontier.append((gflops, auc))
            best = auc
    fx, fy = zip(*frontier)
    ax.plot(fx, fy, linestyle="--", color="#666666", lw=1.2, zorder=2, label="Pareto frontier")
    ax.set_xscale("log")
    ax.set_xlabel("GFLOPs (log scale)")
    ax.set_ylabel("Mean cross-dataset Video-AUC (%)")
    ax.legend(loc="lower right")
    return save_figure(fig, out_dir, "pareto_efficiency", formats)


def _first_list(node, *names):
    for k in names:
        v = node.get(k) if isinstance(node, dict) else None
        if isinstance(v, (list, tuple)) and v:
            try:
                arr = np.asarray(v, dtype=float)
                if np.all(np.isfinite(arr)):
                    return arr
            except Exception:
                continue
    return None


def _apply_temperature(p, temp):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return 1.0 / (1.0 + np.exp(-np.log(p / (1.0 - p)) / float(temp)))


def _bin_reliability(p, y, bins=15):
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    confs, accs = [], []
    for b in range(bins):
        mask = idx == b
        if mask.any():
            confs.append(float(p[mask].mean()))
            accs.append(float(y[mask].mean()))
    return np.asarray(confs), np.asarray(accs)


def _reliability(cal, pred, tag, bins=15):
    node = cal.get("reliability") if isinstance(cal.get("reliability"), dict) else cal
    for key in (f"reliability_{tag}", f"{tag}_ts", f"{tag}_reliability", tag):
        for holder in (cal, node):
            cand = holder.get(key) if isinstance(holder, dict) else None
            if isinstance(cand, dict):
                conf = _first_list(cand, "conf", "bin_conf", "mean_conf", "confidence")
                acc = _first_list(cand, "acc", "bin_acc", "mean_acc", "accuracy")
                if conf is not None and acc is not None and len(conf) == len(acc) and len(conf) > 0:
                    return conf, acc
    y = np.asarray(pred.get("labels", []), dtype=float)
    p = np.asarray(pred.get("probs", []), dtype=float)
    if len(y) == 0 or len(y) != len(p):
        return None, None
    temp = _first(cal, "temperature", "temp")
    if tag == "post" and np.isfinite(temp) and temp > 0:
        p = _apply_temperature(p, temp)
    return _bin_reliability(p, y, bins)


def _ece_local(conf, acc):
    if conf is None or len(conf) == 0:
        return float("nan")
    return float(np.mean(np.abs(np.asarray(acc) - np.asarray(conf))))


def plot_calibration_and_ror(eval_runs, benchmark_name="FaceForensics++", out_dir="figures", formats=("pdf", "png")):
    picked = None
    for r in [load_eval_run(x) for x in (eval_runs or [])]:
        _, pred = select_pred(r, benchmark_name)
        if pred is not None and "labels" in pred and "probs" in pred:
            picked = (r, pred)
            break
    if picked is None:
        print(f"[skip] calibration figure: no predictions for benchmark '{benchmark_name}'")
        return []
    run, pred = picked
    cal = run["calibration"] if isinstance(run["calibration"], dict) else {}
    y = np.asarray(pred["labels"], dtype=float)
    p = np.asarray(pred["probs"], dtype=float)
    fig, (ax_c, ax_h) = plt.subplots(1, 2, figsize=(10.0, 4.4))
    conf_pre, acc_pre = _reliability(cal, pred, "pre")
    conf_post, acc_post = _reliability(cal, pred, "post")
    ece_pre = _pick_float(cal, ("ece_pre", "pre_ece", "ece"))
    ece_post = _pick_float(cal, ("ece_post", "post_ece"))
    if not np.isfinite(ece_pre):
        ece_pre = _ece_local(conf_pre, acc_pre)
    if not np.isfinite(ece_post):
        ece_post = _ece_local(conf_post, acc_post)
    ax_c.plot([0, 1], [0, 1], color="#333333", lw=1.0, linestyle="--", label="Perfect calibration")
    if conf_pre is not None and len(conf_pre):
        ax_c.bar(np.asarray(conf_pre) - 0.016, np.asarray(acc_pre), width=0.03, color="#56B4E9", alpha=0.85, label=f"Pre-TS (ECE {ece_pre * 100:.1f}%)")
    if conf_post is not None and len(conf_post):
        ax_c.bar(np.asarray(conf_post) + 0.016, np.asarray(acc_post), width=0.03, color="#0072B2", alpha=0.95, label=f"Post-TS (ECE {ece_post * 100:.1f}%)")
    ax_c.set_xlabel("Predicted probability")
    ax_c.set_ylabel("Empirical accuracy")
    ax_c.set_xlim(0, 1)
    ax_c.set_ylim(0, 1)
    ax_c.legend(loc="upper left", fontsize=7)
    ax_c.set_title(f"Reliability diagram (15 bins): {run['name']}")
    bins = np.linspace(0.0, 1.0, 31)
    ax_h.hist(p[y <= 0.5], bins=bins, color="#0072B2", alpha=0.65, density=True, label="Real")
    ax_h.hist(p[y > 0.5], bins=bins, color="#D55E00", alpha=0.65, density=True, label="Fake")
    ror = None
    for key in ("ror_probs", "real_on_real_probs", "rr_probs"):
        if key in pred:
            ror = np.asarray(pred[key], dtype=float)
            break
    if ror is None and isinstance(cal.get("ror"), dict):
        ror = _first_list(cal["ror"], "probs", "scores")
    if ror is not None and len(ror):
        ax_h.hist(ror, bins=bins, histtype="step", color="#000000", lw=1.6, linestyle="--", density=True, label="Real-on-Real control")
    ax_h.set_xlabel("Manipulation score")
    ax_h.set_ylabel("Density")
    ax_h.legend(loc="upper center")
    ax_h.set_title("Score distributions")
    fig.tight_layout()
    return save_figure(fig, out_dir, f"calibration_ror_{slug(benchmark_name)}", formats)


def run_smoke_test(out_dir="smoke_analysis", formats=("pdf", "png")):
    rng = np.random.default_rng(2026)
    root = os.path.join(str(out_dir), "_smoke_inputs")
    models = ["PHD-Net_Full", "Baseline_ResNet"]
    benchmarks = ["FFpp", "CelebDF"]
    families = ["Real", "CS", "CC", "BW", "GNC", "GB"]
    eval_runs, hardware_runs, xai_runs, train_runs, seed_groups = [], [], [], [], []
    for mi, model in enumerate(models):
        strong = mi == 0
        for bi, bench in enumerate(benchmarks):
            brng = np.random.default_rng(abs(hash((bench, "ids"))) % (2 ** 31))
            mrng = np.random.default_rng(1000 + 17 * mi + bi)
            erng = np.random.default_rng(500 + 31 * mi + bi)
            n_videos, n_frames = 30, 12
            n = n_videos * n_frames
            vlab = np.array([float(i % 2) for i in range(n_videos)])
            labels = np.repeat(vlab, n_frames)
            vids = np.repeat(np.array([f"{bench}_v{i:03d}" for i in range(n_videos)]), n_frames)
            spread = 0.09 if strong else 0.16
            vprob = np.where(vlab > 0, np.clip(brng.normal(0.86, spread, n_videos), 0.4, 0.99), np.clip(brng.normal(0.16, spread, n_videos), 0.01, 0.6))
            probs = np.clip(np.repeat(vprob, n_frames) + mrng.normal(0.0, 0.05, n), 0.001, 0.999)
            fpr, tpr = _roc_curve_local(labels, probs)
            vauc = _auc_from_curve(fpr, tpr)
            fam_ids = np.repeat(np.array(["Real" if i % 2 == 0 else families[1 + (i // 2) % 5] for i in range(n_videos)]), n_frames)
            sep = 2.2 if strong else 0.9
            centers = erng.normal(0.0, 1.0, (len(families), 16)) * sep
            emb = np.zeros((n, 16))
            for fi, fam in enumerate(families):
                mask = fam_ids == fam
                emb[mask] = centers[fi] + erng.normal(0.0, 0.55, (int(mask.sum()), 16))
            base_dir = os.path.join(root, "eval", f"{slug(model)}_{slug(bench)}")
            os.makedirs(os.path.join(base_dir, "predictions"), exist_ok=True)
            np.savez(os.path.join(base_dir, "predictions", f"{slug(bench)}.npz"), labels=labels, probs=probs, video_ids=vids, roc_fpr=fpr, roc_tpr=tpr, z_ccm_embeddings=emb, emb_labels=fam_ids, ror_probs=np.clip(erng.normal(0.24, 0.10, 120), 0.001, 0.999))
            temp = 1.7 if strong else 1.3
            post = _apply_temperature(probs, temp)
            cp, ap = _bin_reliability(probs, labels)
            cq, aq = _bin_reliability(post, labels)
            cal = {"temperature": temp, "ece_pre": _ece_local(cp, ap), "ece_post": _ece_local(cq, aq), "reliability_pre": {"conf": cp.tolist(), "acc": ap.tolist()}, "reliability_post": {"conf": cq.tolist(), "acc": aq.tolist()}}
            save_json(cal, os.path.join(base_dir, "calibration.json"))
            pert = {"clean_video_auc": vauc}
            drop = 0.016 if strong else 0.032
            for pname in ["CS", "CC", "BW", "GNC", "GB", "JPEG", "VC"]:
                pert[pname] = {str(k + 1): max(vauc - drop * (k + 1) - abs(float(mrng.normal(0.0, 0.004))), 0.55) for k in range(5)}
            pert["H264"] = {str(crf): max(vauc - (0.003 if strong else 0.008) * (crf - 18) - abs(float(mrng.normal(0.0, 0.002))), 0.58) for crf in [18, 23, 28, 33, 38, 43]}
            save_json(pert, os.path.join(base_dir, "perturbations.json"))
            loc_keys = ["CS", "CC", "BW", "GNC", "GB", "Avg-3", "Avg-4"] + (["Blind_Center_Mask"] if strong else [])
            loc = {k: (0.89 if strong else 0.78) - 0.012 * idx - 0.01 * bi for idx, k in enumerate(loc_keys)}
            summary = {"model": model, "benchmark": bench, "video_auc": vauc, "frame_auc": vauc - 0.02, "video_ap": min(vauc + 0.006, 0.999), "video_f1": vauc - 0.012, "accuracy": vauc - 0.015, "f1": vauc - 0.012, "localization": loc}
            save_json(summary, os.path.join(base_dir, "summary.json"))
            eval_runs.append({"name": model, "path": base_dir})
        hw = {"model": model, "params_m": 23.4 if strong else 25.6, "gflops": 61.2 if strong else 8.6, "fps": 42.5 if strong else 96.3, "latency_ms": 23.6 if strong else 10.4, "peak_memory_mb": 3100.0 if strong else 2450.0, "train_hours": 6.2 if strong else 3.1}
        hpath = os.path.join(root, "hardware", slug(model), "hardware_v3_report.json")
        save_json(hw, hpath)
        hardware_runs.append({"name": model, "path": hpath})
        xai = {"model": model, "faithfulness": {"deletion_auc": 0.318 if strong else 0.412, "insertion_auc": 0.902 if strong else 0.844, "infidelity": 0.021 if strong else 0.048}, "sanity": {"ssim_drop": 0.61 if strong else 0.38}, "pointing_game": 0.884 if strong else 0.793, "stability_kendall": 0.72 if strong else 0.55}
        xpath = os.path.join(root, "xai", slug(model), "xai_report_v3.json")
        save_json(xai, xpath)
        xai_runs.append({"name": model, "path": xpath})
        epochs = 30
        ep = np.arange(1, epochs + 1)
        tr = (0.85 * np.exp(-ep / 8.0) + 0.04 + 0.02 * (0 if strong else 1)).tolist()
        vl = (np.asarray(tr) + 0.02 + 0.008 * np.sin(ep / 2.0)).tolist()
        vh = (np.linspace(0.62, 0.96 if strong else 0.88, epochs) + 0.006 * np.sin(ep)).tolist()
        hist = {"model": model, "epochs": ep.tolist(), "train_loss": tr, "val_loss": vl, "val_video_auc": vh, "stage2_start": 12 if strong else 20}
        if strong:
            hist["gates"] = {"alpha": (0.25 + 0.55 / (1 + np.exp(-(ep - 10) / 3.0))).tolist(), "gamma_s": (0.35 + 0.45 / (1 + np.exp(-(ep - 14) / 4.0))).tolist(), "gamma_f": (0.30 + 0.50 / (1 + np.exp(-(ep - 16) / 4.0))).tolist(), "band_scales": [(0.8 + 0.15 * b + 0.08 * np.sin(ep / 5.0 + b)).tolist() for b in range(3)]}
        tpath = os.path.join(root, "train", slug(model), "train_history.json")
        save_json(hist, tpath)
        train_runs.append({"name": model, "path": tpath})
        base_auc = 0.960 if strong else 0.883
        sdirs = []
        for s in (1, 2):
            sd = os.path.join(root, "seeds", slug(model), f"seed_{s}")
            ssum = {"model": model, "seed": s, "video_auc": base_auc + 0.004 * (s - 1.5), "frame_auc": base_auc - 0.02 + 0.003 * (s - 1.5), "f1": base_auc - 0.012 + 0.002 * (s - 1.5), "ece": 0.014 if strong else 0.051}
            save_json(ssum, os.path.join(sd, "summary.json"))
            sdirs.append(sd)
        seed_groups.append({"name": model, "dirs": sdirs})
    expected = []
    stat = run_pairwise_stat_tests(eval_runs, baseline_name="Baseline_ResNet", n_bootstrap=400, seed=7, out_dir=out_dir)
    expected.extend((stat.get("paths") or {}).values())
    ms = aggregate_multiseed(seed_groups, out_dir=out_dir)
    expected.extend((ms.get("paths") or {}).values())
    tables = build_summary_tables(eval_runs, hardware_runs, xai_runs, out_dir)
    for bundle in tables.values():
        expected.extend(bundle.values())
    for bench in benchmarks:
        expected.extend(plot_roc_with_lowfpr_inset(eval_runs, bench, out_dir, formats))
        expected.extend(plot_tsne_embeddings(eval_runs, bench, out_dir, formats, seed=7))
        expected.extend(plot_calibration_and_ror(eval_runs, bench, out_dir, formats))
    expected.extend(plot_perturbation_robustness(eval_runs, out_dir, formats))
    expected.extend(plot_training_and_gates(train_runs, out_dir, formats))
    expected.extend(plot_pareto_efficiency(eval_runs, hardware_runs, out_dir, formats))
    assert expected, "smoke test produced no outputs"
    for path in expected:
        assert os.path.isfile(str(path)) and os.path.getsize(str(path)) > 0, f"missing or empty output: {path}"
    exts = {os.path.splitext(str(p))[1].lower() for p in expected}
    assert {".tex", ".md", ".csv", ".pdf", ".png"} <= exts, "smoke test missed an expected output type"
    print("OK")
    return expected


def parse_args(argv=None):
    ap = argparse.ArgumentParser(prog="stats_and_plots_v3")
    ap.add_argument("--eval_dirs", nargs="+", default=[])
    ap.add_argument("--train_histories", nargs="+", default=[])
    ap.add_argument("--hardware_jsons", nargs="+", default=[])
    ap.add_argument("--xai_jsons", nargs="+", default=[])
    ap.add_argument("--seed_dirs", nargs="+", default=[])
    ap.add_argument("--baseline_name", default="Baseline_ResNet")
    ap.add_argument("--benchmark_name", default="FaceForensics++")
    ap.add_argument("--out_dir", default="analysis_out")
    ap.add_argument("--formats", nargs="+", default=["pdf", "png"], choices=["pdf", "png"])
    ap.add_argument("--n_bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke_test", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    formats = list(args.formats) or ["pdf", "png"]
    if args.smoke_test:
        run_smoke_test(args.out_dir, formats)
        return
    eval_runs = parse_named_inputs(args.eval_dirs)
    if not eval_runs:
        print("[hint] provide --eval_dirs (name=path or path) or run with --smoke_test")
        return
    run_pairwise_stat_tests(eval_runs, baseline_name=args.baseline_name, n_bootstrap=args.n_bootstrap, seed=args.seed, out_dir=args.out_dir)
    if args.seed_dirs:
        groups = {}
        for item in parse_named_inputs(args.seed_dirs):
            groups.setdefault(item["name"], []).append(item["path"])
        aggregate_multiseed(groups, out_dir=args.out_dir)
    hardware_runs = parse_named_inputs(args.hardware_jsons)
    xai_runs = parse_named_inputs(args.xai_jsons)
    train_runs = parse_named_inputs(args.train_histories)
    build_summary_tables(eval_runs, hardware_runs, xai_runs, args.out_dir)
    plot_roc_with_lowfpr_inset(eval_runs, args.benchmark_name, args.out_dir, formats)
    plot_perturbation_robustness(eval_runs, args.out_dir, formats)
    plot_training_and_gates(train_runs, args.out_dir, formats)
    plot_tsne_embeddings(eval_runs, args.benchmark_name, args.out_dir, formats, seed=args.seed)
    plot_pareto_efficiency(eval_runs, hardware_runs, args.out_dir, formats)
    plot_calibration_and_ror(eval_runs, args.benchmark_name, args.out_dir, formats)


if __name__ == "__main__":
    main()
