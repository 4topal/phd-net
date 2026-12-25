"""Rakip ölçümlerinin iki kontrolü; yalnızca numpy, host'ta çalışır.

    PYTHONIOENCODING=utf8 python benchmarks/rivals/kontrol.py

1) DGX'in kendi raporladığı FF++ skorlarıyla fark (benzer kırpım, farklı dedektör: küçük fark beklenir).
2) Veri bölmesi: resmi test kimliklerinin bir kısmı PHD-Net'in ESKİ bölmesinde eğitimdeydi. Bir rakip o bölmeyle eğitildiyse bu
   kimliklerde, diğer test kimliklerine göre belirgin yüksek skor alır. Kimliklerin zorluk farkı için PHD-Net'e bakılır (doğru bölme).
"""
import csv, json
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
DGX = Path.home() / "Downloads/results/results/benchmarks/h12_trained_sota_test_eval.csv"
MODELS = ["mdlnet_c23", "mdlnet_c40", "sbi_c23", "laanet_c23"]
SEEDS = [f"00_full_seed{s}" for s in (42, 123, 456, 789, 1024)]

def auc(y, s):
    u, inv, n = np.unique(s, return_inverse=True, return_counts=True); r = (np.cumsum(n) - (n - 1) / 2)[inv]
    p = y == 1; a, b = p.sum(), (~p).sum()
    return (r[p].sum() - a * (a + 1) / 2) / (a * b) if a and b else np.nan

def load(folder):
    z = np.load(folder / "predictions.npz", allow_pickle=False)
    p = 1 / (1 + np.exp(-np.clip(z["logit"].astype(float), -60, 60)))
    k, first, inv = np.unique(z["video_key"], return_index=True, return_inverse=True)
    v = np.bincount(inv, p) / np.bincount(inv)
    return dict(frame=(z["label"], p), y=z["label"][first], s=v, id=z["video_id"][first], m=z["manipulation"][first])

old = json.loads((R / "outputs/splits/ffpp_splits.json").read_text(encoding="utf8"))
# base_ids: kimlik listesi
old_train = set(old["train"]["base_ids"])

if __name__ == "__main__":
    dgx = {(r["run_id"], r["eval_compression"], r["subset"]): r for r in csv.DictReader(open(DGX, encoding="utf8"))} if DGX.exists() else {}
    print("1) FF++ video AUC: bizim ölçüm / DGX raporu / fark")
    root = R / "outputs_v3/measurements_rivals/test"
    for m in MODELS:
        for c in ("c23", "c40"):
            f = root / m / f"ffpp_{c}"
            if not (f / "metrics.json").exists(): print(m, c, "henüz yok"); continue
            d = load(f); row = []
            for g in ("Overall", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"):
                q = (d["y"] == 0) | (d["m"] == g) | (g == "Overall"); a = auc(d["y"][q], d["s"][q]); b = float(dgx[m, c, g]["video_auc"]) if dgx else np.nan
                row.append(f"{g[:4]} {a:.3f}/{b:.3f}/{a-b:+.3f}")
            print(f"{m:11s} {c} n={len(d['y'])} kare {auc(*d['frame']):.3f}/{float(dgx[m, c, 'Overall']['frame_auc']) if dgx else np.nan:.3f} | " + " | ".join(row))
    print("\n2) Bölme kontrolü, FF++ c23 video AUC: eski eğitimdeki kimlikler / diğerleri / fark [95% kimlik bootstrap]")
    rng = np.random.default_rng(0)
    for m, f in [(m, R / "outputs_v3/measurements/test" / m / "ffpp_c23") for m in SEEDS] + [(m, root / m / "ffpp_c23") for m in MODELS]:
        if not (f / "metrics.json").exists(): continue
        d = load(f); src = np.array([i.split("_")[0] for i in d["id"]]); inold = np.array([all(x in old_train for x in i.split("_")) for i in d["id"]]); none = np.array([not any(x in old_train for x in i.split("_")) for i in d["id"]])
        def split(w): return auc(d["y"][w][inold[w]], d["s"][w][inold[w]]) - auc(d["y"][w][none[w]], d["s"][w][none[w]])
        U = np.unique(src); W = [np.where(src == u)[0] for u in U]
        b = [split(np.concatenate([W[j] for j in rng.integers(0, len(U), len(U))])) for _ in range(500)]
        lo, hi = np.nanpercentile(b, [2.5, 97.5]); real = d["y"] == 0
        print(f"{m:18s} {auc(d['y'][inold], d['s'][inold]):.3f} ({inold[real].sum()} gerçek) / {auc(d['y'][none], d['s'][none]):.3f} ({none[real].sum()} gerçek) / {split(np.arange(len(src))):+.3f} [{lo:+.3f}; {hi:+.3f}]"
              f" | gerçeklerin ort. P: {d['s'][real & inold].mean():.3f} / {d['s'][real & none].mean():.3f}")
