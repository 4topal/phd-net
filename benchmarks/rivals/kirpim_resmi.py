"""Yazarların kendi yüz kırpımı, resmi SBI ve LAA-Net ağırlıklarının skorunu bizim kırpıma göre değiştiriyor mu?

    .\\benchmarks\\rivals\\run.ps1 -Script kirpim_resmi.py ffpp_c23        (ya da celebdf_v2; sonuna sbi ya da laanet yazılırsa yalnızca o)

Her videodan aynı 8 kare iki biçimde kırpılır:
  bizim  : ArcFace şablonuna hizalı, 1,3 pay, 256 px (kayıtlı kırpımlar)
  resmi  : RetinaFace kutusu, döndürme yok. SBI: her yandan %12,5 pay, 380 px (src/inference/preprocess.py).
           LAA-Net: %25 pay, 256 px, sonra her yandan 5 px kesilir (images_crop.py, face_forensic_sbi.py).
           LAA-Net ayrıca yatay çevrilmiş görüntüyle ortalanır (TEST.flip_test).
Kutular bizim manifestten: dedektör ve ağırlık yazarlarınkiyle aynı (RetinaFace resnet50_2020-07-20), en büyük kenar farklı (640 / 2048).
"""
import json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

import rivals
from phdnet.extract.video import read_frames_at

ROOT = Path("/workspace"); RES = ROOT / "outputs_v3/measurements_rivals_official"
STEP = 4
SETS = {"ffpp_c23": ("ffpp", lambda m, v: ("original_sequences/youtube" if m == "youtube" else f"manipulated_sequences/{m}") + f"/c23/videos/{v}.mp4", "FF_Dataset"),
        "celebdf_v2": ("celebdf", lambda m, v: f"{m}/{v}.mp4", "celebdf_v2")}


def box_crop(im, box, pad, size):
    x, y, w, h = box; H, W = im.shape[:2]
    c = im[max(0, int(y - h * pad)):min(H, int(y + h + h * pad) + 1), max(0, int(x - w * pad)):min(W, int(x + w + w * pad) + 1)]
    return cv2.cvtColor(cv2.resize(c, (size, size), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)


def auc(y, s):
    _, inv, n = np.unique(s, return_inverse=True, return_counts=True); r = (np.cumsum(n) - (n - 1) / 2)[inv]
    a, b = (y == 1).sum(), (y == 0).sum()
    return float((r[y == 1].sum() - a * (a + 1) / 2) / (a * b))


if __name__ == "__main__":
    name = sys.argv[1]; ds, video, folder = SETS[name]; t0 = time.time()
    z = np.load(ROOT / f"outputs_v3/measurements_rivals/test/sbi_c23/{name}/predictions.npz", allow_pickle=False)
    comp = "c23" if ds == "ffpp" else None
    boxes = {(e["manipulation"], e["video_id"], e["frame_index"]): e["bbox_xywh"]
             for e in json.loads((ROOT / f"data/processed_v3/manifest_{ds}_v3.json").read_text())["entries"] if e["compression"] == comp and e["face_idx"] == 0}
    key, fi = z["video_key"], z["frame_index"]; order = np.lexsort((fi, key))
    jobs = [i[::STEP] for i in np.split(order, np.flatnonzero(np.diff(np.unique(key[order], return_inverse=True)[1])) + 1)]

    def work(i):
        m, v = str(z["manipulation"][i[0]]), str(z["video_id"][i[0]]); fr = [int(x) for x in fi[i]]
        cap = cv2.VideoCapture(str(Path("/datasets") / folder / video(m, v))); got = read_frames_at(cap, fr); cap.release()
        out = []
        for a, f in zip(i, fr):
            if f not in got: continue
            b = boxes[m, v, f]
            ours = cv2.cvtColor(cv2.imread(str(ROOT / "data/processed_v3" / str(z["face_file"][a]).split(":", 1)[1])), cv2.COLOR_BGR2RGB)
            out.append((a, ours, box_crop(got[f], b, 0.125, 380), box_crop(got[f], b, 0.25, 256)[5:-5, 5:-5]))
        return out

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(12) as ex: rows = [r for x in ex.map(work, jobs) for r in x]
    idx = np.array([r[0] for r in rows]); y, k = z["label"][idx], key[idx]
    _, first, inv = np.unique(k, return_index=True, return_inverse=True)
    print(f"{name}: {len(jobs)} video, {len(idx)} kare (istenen {sum(map(len, jobs))}); {time.time() - t0:.0f} sn", flush=True)
    lost = np.setdiff1d(np.concatenate(jobs), idx)
    if len(lost): print("videodan okunamayan kareler:", [(str(key[a]), int(fi[a])) for a in lost], flush=True)
    cfg = yaml.safe_load((ROOT / "benchmarks/rivals/official.yaml").read_text())["models"]
    res = {"video": len(first), "kare": len(idx)}

    def logits(sc, crops, flip):
        out = []
        for j in range(0, len(crops), 32):
            x = torch.from_numpy(np.stack(crops[j:j + 32]).transpose(0, 3, 1, 2).astype(np.float32) / 255)
            out.append(np.asarray(sc.score(x.flip(3) if flip else x, False).logit, dtype=float))
        return np.concatenate(out)

    def stats(l):
        p = 1 / (1 + np.exp(-l)); v = np.bincount(inv, p) / np.bincount(inv)
        return {"video_auc": auc(y[first], v), "kare_auc": auc(y, p), "P_gercek": float(p[y == 0].mean()), "P_sahte": float(p[y == 1].mean())}

    for model, official, flip in (("sbi_official_c23", 2, False), ("laanet_official_sbi", 3, True)):
        if len(sys.argv) > 2 and not model.startswith(sys.argv[2]): continue
        s = cfg[model]["scorer"]
        sc = rivals.RivalScorerConfig(**s).build(torch.device("cuda"), rivals.ProjectPaths.from_env(), 256)
        res[model] = {}
        for n, q in (("bizim", 1), ("resmi", official)):
            l = logits(sc, [r[q] for r in rows], False); res[model][n] = stats(l)
            if flip: res[model][n + "+cevirme"] = stats((l + logits(sc, [r[q] for r in rows], True)) / 2)
        print(model, json.dumps({a: {x: round(w, 3) for x, w in b.items()} for a, b in res[model].items()}), f"{time.time() - t0:.0f} sn", flush=True)
        (RES / f"kirpim_{name}_{model}.json").write_text(json.dumps({**{a: res[a] for a in ("video", "kare")}, **res[model]}, indent=1), encoding="utf8")
