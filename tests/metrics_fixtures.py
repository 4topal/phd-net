"""Synthetic prediction sets for the tests of the metrics side of evaluation."""

from __future__ import annotations

import numpy as np

from phdnet.eval.predictions import PixelStats, Predictions

SHA = "a" * 64


def meta(catalog: str = "ffpp_c23", *, sha: str = SHA, perturbation: dict | None = None, split: str = "test",
         scorer: str = "checkpoint", max_frames: int | None = None) -> dict:
    perturbation = perturbation or {"kind": "none"}
    return {
        "catalog": catalog,
        "perturbation": perturbation,
        "checkpoint": None if scorer == "constant_mask" else {"path": "best.pt", "sha256": sha},
        "config": {
            "catalog": catalog,
            "catalog_entry": {"parts": [{"manifest": "ffpp", "split": split}]},
            "filters": {},
            "scorer": {"kind": scorer},
            "perturbation": perturbation,
            "max_frames": max_frames,
            "real_on_real": None,
        },
    }


def make_predictions(logit, label, video, *, manipulation=None, frame_index=None, real_group=None, category=None,
                     compression="c23", her=None, embedding=None, pixel: PixelStats | None = None,
                     info: dict | None = None) -> Predictions:
    n = len(label)
    label = np.asarray(label, dtype=np.int64)
    if manipulation is None:
        manipulation = np.where(label == 1, "Deepfakes", "Real")
    manipulation = np.asarray(manipulation, dtype=str)
    video_id = np.asarray(video, dtype=str)

    def text(value) -> np.ndarray:
        return np.full(n, "", dtype=str) if value is None else np.asarray(value, dtype=str)

    return Predictions(
        logit=np.asarray(logit, dtype=np.float32),
        label=label,
        video_key=np.array([f"ds/{m}/{compression}/{v}" for m, v in zip(manipulation, video_id)], dtype=str),
        dataset=np.full(n, "ds", dtype=str),
        manipulation=manipulation,
        compression=np.full(n, compression, dtype=str),
        video_id=video_id,
        frame_index=np.arange(n) if frame_index is None else np.asarray(frame_index, dtype=np.int64),
        face_idx=np.zeros(n, dtype=np.int64),
        face_file=np.array([f"processed:{i}.png" for i in range(n)], dtype=str),
        real_group=text(real_group),
        category=text(category),
        has_mask=label == 1,
        her=None if her is None else np.asarray(her, dtype=np.float32),
        embedding=None if embedding is None else np.asarray(embedding, dtype=np.float32),
        embedding_index=None if embedding is None else np.arange(len(embedding)),
        pixel=pixel,
        meta=info or meta(),
    )


def blob_masks(rng: np.random.Generator, labels: np.ndarray, size: int = 48, empty_fakes: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """(float32 probabilities, bool targets): noisy blobs, authentic frames, fakes without annotation, ties."""
    n = len(labels)
    target = np.zeros((n, size, size), dtype=bool)
    for i in range(n):
        if labels[i] == 1 and rng.random() > empty_fakes:
            for _ in range(int(rng.integers(1, 3))):
                top, left = rng.integers(0, size - 12, 2)
                height, width = rng.integers(6, 20, 2)
                target[i, top : top + height, left : left + width] = True
    noise = rng.normal(0.0, 0.25, (n, size, size))
    shift = np.roll(target, int(rng.integers(0, 4)), axis=2)
    prob = np.clip(0.12 + 0.7 * shift + noise, 0.0, 1.0).astype(np.float32)
    # Values exactly on the thresholds exercise the >= comparisons in float32 versus float64.
    for value in (0.1, 0.3, 0.5, 0.7, 0.9):
        prob[rng.random(prob.shape) < 0.02] = np.float32(value)
    return prob, target


def synthetic_set(seed: int, *, videos: int = 24, fake_share: float = 0.6, ties: bool = False, multi_face: bool = False):
    """Frame table with videos of unequal length; returns a dict of arrays."""
    rng = np.random.default_rng(seed)
    names = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
    rows = {k: [] for k in ("logit", "label", "video", "manipulation", "frame_index")}
    for v in range(videos):
        fake = rng.random() < fake_share if v > 8 else v % 2 == 0
        name = names[(v // 2) % 4] if fake else "Real"
        offset = rng.normal(1.2 if fake else -1.2, 1.0)
        for frame in range(int(rng.integers(1, 9))):
            for _ in range(int(rng.integers(1, 4)) if multi_face else 1):
                rows["logit"].append(offset + rng.normal(0.0, 1.5))
                rows["label"].append(int(fake))
                rows["video"].append(f"{v:03d}")
                rows["manipulation"].append(name)
                rows["frame_index"].append(frame)
    out = {k: np.asarray(v) for k, v in rows.items()}
    out["logit"] = out["logit"].astype(np.float32)
    if ties:
        out["logit"] = np.round(out["logit"] * 2.0).astype(np.float32) / 2.0
    return out
