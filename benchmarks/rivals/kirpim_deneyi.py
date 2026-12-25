"""Yüz dedektörünün rakip skorlarına etkisi: FF++ c23 testinin aynı kareleri RetinaFace (bizim) ve YuNet (DGX) ile kırpılır.

700 videonun her birinden 32 karenin 8'i alınır; kırpma kodu, çerçeveleme ve model aynıdır, yalnızca dedektör değişir.
sota-bench konteynerinde çalışır (run.ps1'deki podman satırıyla, rivals.py yerine bu dosya).
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("/workspace"); OUT = ROOT / "outputs_v3/measurements_rivals/kirpim_deneyi.json"
M = ROOT / "outputs_v3/measurements_rivals/test"
MODELS = {"sbi_c23": "sbi", "mdlnet_c23": "mdlnet", "laanet_c23": "laanet"}
STEP = 4


def crop(job):
    video, frames = job
    from phdnet.extract.align import align_crop
    from phdnet.extract.config import ExtractConfig
    from phdnet.extract.detect import YUNET_MODEL, YunetDetector
    from phdnet.extract.select import LargestSelector
    from phdnet.extract.video import read_frames_at
    cv2.setNumThreads(1)
    det, cfg, sel = YunetDetector(ROOT / "models" / YUNET_MODEL), ExtractConfig(), LargestSelector()
    got = read_frames_at(cv2.VideoCapture(str(video)), frames); out = {}
    for i, im in got.items():
        s = sel.select(det.detect(im), None)
        if s and s[0].detection.kps is not None:
            out[i] = cv2.cvtColor(align_crop(im, s[0].detection.kps, (256, 256), cfg.crop_scale)[0], cv2.COLOR_BGR2RGB)
    return out


def auc(y, s):
    u, inv, n = np.unique(s, return_inverse=True, return_counts=True); r = (np.cumsum(n) - (n - 1) / 2)[inv]
    a, b = (y == 1).sum(), (y == 0).sum()
    return float((r[y == 1].sum() - a * (a + 1) / 2) / (a * b))


if __name__ == "__main__":
    t0 = time.time()
    z = np.load(M / "sbi_c23/ffpp_c23/predictions.npz", allow_pickle=False)
    keep = np.zeros(len(z["label"]), bool); jobs = []
    for k in np.unique(z["video_key"]):
        i = np.flatnonzero(z["video_key"] == k); i = i[np.argsort(z["frame_index"][i])][::STEP]; keep[i] = True
        man, vid = str(z["manipulation"][i[0]]), str(z["video_id"][i[0]])
        base = "original_sequences/youtube" if man == "youtube" else f"manipulated_sequences/{man}"
        jobs.append((k, man, i, (Path("/datasets/FF_Dataset") / base / f"c23/videos/{vid}.mp4", [int(x) for x in z["frame_index"][i]])))
    idx, yun = [], []
    with ProcessPoolExecutor(8) as ex:
        for (k, man, i, (_, fr)), got in zip(jobs, ex.map(crop, [j[3] for j in jobs], chunksize=4)):
            for a, f in zip(i, fr):
                if f in got: idx.append(a); yun.append(got[f])
    idx = np.array(idx); print(f"{keep.sum()} kareden {len(idx)} tanesinde YuNet yüz buldu; {time.time() - t0:.0f} sn", flush=True)
    import torch
    sys.path.insert(0, str(ROOT / "benchmarks/rivals"))
    import rivals
    from phdnet.paths import ProjectPaths
    y, key, man = z["label"][idx], z["video_key"][idx], z["manipulation"][idx]
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    res = {"kare": len(idx), "istenen_kare": int(keep.sum()), "video": len(first)}
    for m, arch in MODELS.items():
        state = torch.load(f"/sota/weights/dgx/{m}_s42_best.pt", map_location="cpu", weights_only=True)["model_state_dict"]
        sc = rivals.RivalScorer(arch, state, torch.device("cuda"), "fp32", {})
        new = np.concatenate([np.asarray(sc.score(torch.from_numpy(np.stack(yun[j:j + 32]).transpose(0, 3, 1, 2).astype(np.float32) / 255), False).logit) for j in range(0, len(yun), 32)])
        old = np.load(M / m / "ffpp_c23/predictions.npz", allow_pickle=False)["logit"][idx]; r = {}
        for name, lo in (("retinaface", old), ("yunet", new)):
            p = 1 / (1 + np.exp(-lo.astype(float))); v = np.bincount(inv, p) / np.bincount(inv); vy, vm = y[first], man[first]
            r[name] = {"kare": auc(y, p), "video": auc(vy, v), **{g: auc(vy[q], v[q]) for g in ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures") for q in [(vy == 0) | (vm == g)]},
                       "ort_P_gercek": float(p[y == 0].mean()), "ort_P_sahte": float(p[y == 1].mean())}
        res[m] = r; print(m, json.dumps({a: {k: round(v, 3) for k, v in b.items()} for a, b in r.items()}), f"{time.time() - t0:.0f} sn", flush=True)
        del sc; torch.cuda.empty_cache()
    OUT.write_text(json.dumps(res, indent=1), encoding="utf8")
