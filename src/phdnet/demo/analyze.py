"""One video or image -> decision, per-frame scores and mask overlays.

The chain is that of the measurement: ``sample_video`` -> RetinaFace -> largest face -> ``align_crop``
(as ``phdnet extract``; its PNG crops are lossless, so no file round trip is needed) -> resize and
scoring as ``phdnet predict`` -> mean frame probability against the validation Youden threshold.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import URLError

import cv2
import numpy as np
import torch

from phdnet.config import ConfigError, load_config, validate_config
from phdnet.demo.config import DEFAULT_CONFIG, DemoConfig, load_demo_config, resolve
from phdnet.eval.calibrate import load_calibration

# _face_tensor is the preprocessing of a FrameDataset sample; a second copy of it could drift.
from phdnet.eval.scorer import ModelScorer, _face_tensor
from phdnet.extract.align import MASK_REDUCERS, align_crop
from phdnet.extract.config import ExtractConfig
from phdnet.extract.detect import Detector, FaceDetection, build_detector
from phdnet.extract.jobs import VIDEO_SUFFIXES
from phdnet.extract.select import SELECTORS
from phdnet.extract.video import read_mask_frames, sample_video
from phdnet.paths import ProjectPaths
from phdnet.utils.hashing import sha256_file

IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
MASK_THRESHOLD = 0.5  # the threshold of the reported pixel metrics
RETINAFACE_FILE = "retinaface_resnet50_2020-07-20-f168fae3c.zip"  # name in the torch hub cache
_MARK_BGR = (48, 114, 244)  # the region marked by the model
_TRUTH_BGR = (220, 130, 40)  # the region that was really changed

Progress = Callable[[str, int, int], None]


class AnalysisError(ValueError):
    """The file cannot be analysed; the message is for the user."""


@dataclass(frozen=True)
class Thresholds:
    video: float  # mean frame probability of a video
    frame: float  # a single image


def load_thresholds(path: Path, checkpoint_sha: str) -> Thresholds:
    """Youden thresholds of the validation calibration; they apply to the raw (unscaled) probability."""
    if not path.is_file():
        raise FileNotFoundError(f"Eşik dosyası bulunamadı: {path} (--calibration ile başka bir dosya verilebilir).")
    data = load_calibration(path)
    if data["checkpoint_sha256"] != checkpoint_sha:
        raise ValueError(f"Eşik dosyası başka bir model ağırlığı için hesaplanmış: {path}")
    return Thresholds(
        video=float(data["video"]["mean"]["thresholds"]["youden"]),
        frame=float(data["frame"]["thresholds"]["youden"]),
    )


def probability(logit: np.ndarray) -> np.ndarray:
    """As ``Predictions.prob``."""
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(logit, dtype=np.float64), -60.0, 60.0)))


def project_mask(mask_prob: np.ndarray, affine: np.ndarray, crop_size: int, frame_size: tuple[int, int]) -> np.ndarray:
    """Model mask (square, crop space) back onto a ``(height, width)`` frame; ``affine`` maps frame -> crop."""
    crop = cv2.resize(mask_prob.astype(np.float32), (crop_size, crop_size), interpolation=cv2.INTER_LINEAR)
    height, width = frame_size
    return cv2.warpAffine(
        crop, affine, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )


def mask_layer(mask_prob: np.ndarray, color: tuple[int, int, int] = _MARK_BGR) -> np.ndarray:
    """Transparent BGRA layer: the pixels at or above the threshold, filled and outlined."""
    marked = (mask_prob >= MASK_THRESHOLD).astype(np.uint8)
    layer = np.zeros((*marked.shape, 4), dtype=np.uint8)
    layer[..., :3] = color
    layer[..., 3] = marked * 120
    contours, _ = cv2.findContours(marked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(layer, contours, -1, (*color, 255), max(2, round(max(marked.shape) / 300)))
    return layer


def composite(image: np.ndarray, layer: np.ndarray) -> np.ndarray:
    alpha = layer[..., 3:].astype(np.float32) / 255.0
    return (image * (1.0 - alpha) + layer[..., :3] * alpha).round().astype(np.uint8)


@dataclass
class _Frame:
    index: int
    image: np.ndarray
    box: tuple[float, float, float, float] | None = None
    affine: np.ndarray | None = None
    crop_rgb: np.ndarray | None = None
    points: np.ndarray | None = None


class Analyzer:
    def __init__(
        self,
        detector: Detector,
        scorer: Any,
        thresholds: Thresholds,
        extract: ExtractConfig,
        config: DemoConfig,
    ) -> None:
        self.detector = detector
        self.scorer = scorer
        self.thresholds = thresholds
        self.extract = extract
        self.config = config
        self.selector = SELECTORS.get("largest").from_config(extract)

    @classmethod
    def from_config(cls, config: DemoConfig, paths: ProjectPaths) -> Analyzer:
        """Load thresholds, detector and model once; only the weight of the face detector is downloaded, once."""
        checkpoint = resolve(config.checkpoint, paths)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Model ağırlığı bulunamadı: {checkpoint}")
        thresholds = load_thresholds(resolve(config.calibration, paths), sha256_file(checkpoint))
        extract = validate_config(ExtractConfig, load_config(resolve(config.extract_config, paths)))
        device = config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device == "cuda" and not torch.cuda.is_available():
            raise ConfigError("device=cuda istendi ama CUDA yok (device=cpu kullanın).")
        if extract.detector == "retinaface":
            weights = Path(torch.hub.get_dir()) / "checkpoints" / RETINAFACE_FILE
            if not weights.is_file():
                print("Yüz bulucu ağırlığı indiriliyor (yaklaşık 100 MB, yalnızca ilk çalıştırmada)...", flush=True)
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")  # its import asks PyPI for the latest version
        try:
            detector = build_detector(extract, paths)
        except URLError as exc:
            raise FileNotFoundError(f"Yüz bulucu ağırlığı indirilemedi; ilk çalıştırma internet ister ({exc.reason}).") from exc
        scorer = ModelScorer.from_checkpoint(checkpoint, device, "fp32", config.input_size)
        return cls(detector, scorer, thresholds, extract, config)

    def warm_up(self) -> None:
        """One empty frame through detector and model: the first real analysis then runs at full speed."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.detector.detect(frame)
        self._score([_Frame(0, frame, crop_rgb=frame[:256, :256])] * self.config.batch_size, lambda stage, done, total: None)

    # --- input ---------------------------------------------------------------------------------

    def _read(self, source: Path) -> tuple[str, dict[int, np.ndarray], float]:
        """(kind, frames by index, frames per second or 0)."""
        suffix = source.suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            image = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if image is None:
                raise AnalysisError("Görüntü okunamadı; dosya bozuk olabilir.")
            return "image", {0: image}, 0.0
        if suffix not in VIDEO_SUFFIXES:
            raise AnalysisError(f"Desteklenmeyen dosya türü: {suffix or 'uzantısız'}")
        sampled = sample_video(source, self.extract.frames_per_video)
        if not sampled.readable or not sampled.frames:
            raise AnalysisError("Video okunamadı; dosya bozuk olabilir.")
        capture = cv2.VideoCapture(str(source))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        capture.release()
        return "video", sampled.frames, fps if np.isfinite(fps) and fps > 0 else 0.0

    def _face(self, frame: _Frame) -> None:
        """Detect, select and align the face of one frame; leaves the frame untouched without one."""
        selected = self.selector.select(self.detector.detect(frame.image), None)
        if not selected:
            return
        detection: FaceDetection = selected[0].detection
        if detection.kps is None:
            return
        points = np.asarray(detection.kps, dtype=np.float64).reshape(5, 2)
        if not np.all(np.isfinite(points)):
            return
        size = self.extract.img_size
        try:
            crop, _, affine = align_crop(frame.image, points, out_size=(size, size), scale=self.extract.crop_scale)
        except (ValueError, cv2.error):
            return
        frame.box, frame.affine, frame.points = detection.bbox_xywh, affine, points
        frame.crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

    # --- analysis ------------------------------------------------------------------------------

    def _score(self, faces: list[_Frame], progress: Progress) -> tuple[np.ndarray, np.ndarray]:
        logits: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        for start in range(0, len(faces), self.config.batch_size):
            progress("model", start, len(faces))
            part = faces[start : start + self.config.batch_size]
            batch = torch.cat([_face_tensor(frame.crop_rgb, self.config.input_size) for frame in part])
            out = self.scorer.score(batch, True)
            if out.mask_prob is None:
                raise AnalysisError("Bu model bölge haritası üretmiyor.")
            logits.append(out.logit)
            masks.append(out.mask_prob)
        return np.concatenate(logits), np.concatenate(masks)

    def _true_masks(self, mask_video: Path | None, faces: list[_Frame]) -> dict[int, np.ndarray]:
        """The dataset's mask of every face in crop space, read and warped as in ``phdnet extract``."""
        if mask_video is None or not faces:
            return {}
        reducer = MASK_REDUCERS.get("gray")
        size = self.extract.img_size
        raw = read_mask_frames(mask_video, [frame.index for frame in faces]) or {}
        masks = {}
        for frame in faces:
            if frame.index not in raw or frame.points is None:
                continue
            _, mask, _ = align_crop(
                frame.image, frame.points, mask=reducer.reduce(raw[frame.index]), out_size=(size, size), scale=self.extract.crop_scale
            )
            masks[frame.index] = mask
        return masks

    def analyze(
        self,
        source: Path,
        out_dir: Path,
        progress: Progress = lambda stage, done, total: None,
        mask_video: Path | None = None,
    ) -> dict[str, Any]:
        """Write the images of every sampled frame into ``out_dir`` and return the JSON-ready result.

        ``mask_video`` is only drawn next to the result; the model never sees it.
        """
        started = time.perf_counter()
        progress("read", 0, 1)
        kind, images, fps = self._read(Path(source))
        frames = [_Frame(index, images[index]) for index in sorted(images)]
        for number, frame in enumerate(frames):
            progress("face", number, len(frames))
            self._face(frame)
        faces = [frame for frame in frames if frame.crop_rgb is not None]

        threshold = self.thresholds.frame if kind == "image" else self.thresholds.video
        score: float | None = None
        decision: str | None = None
        scores: dict[int, float] = {}
        masks: dict[int, np.ndarray] = {}
        if faces:
            logits, mask_probs = self._score(faces, progress)
            probs = probability(logits)
            scores = {frame.index: float(p) for frame, p in zip(faces, probs)}
            masks = {frame.index: mask for frame, mask in zip(faces, mask_probs)}
            score = float(np.mean(probs))
            decision = "fake" if score >= threshold else "real"

        true_masks = self._true_masks(mask_video, faces)
        out_dir.mkdir(parents=True, exist_ok=True)
        records = []
        for number, frame in enumerate(frames):
            progress("write", number, len(frames))
            # the mask of a video judged real is not a manipulation finding, so it is not written
            mask = masks.get(frame.index) if decision == "fake" else None
            records.append(self._write(frame, out_dir, fps, scores.get(frame.index), mask, true_masks.get(frame.index)))
        return {
            "kind": kind,
            "file": Path(source).name,
            "decision": decision,
            "score": score,
            "threshold": threshold,
            "frames_sampled": len(frames),
            "frames_with_face": len(faces),
            "seconds": round(time.perf_counter() - started, 2),
            "message": None if faces else "Hiçbir karede yüz bulunamadı; karar verilemedi.",
            "frames": records,
        }

    def _write(
        self, frame: _Frame, out_dir: Path, fps: float, score: float | None, mask_prob: np.ndarray | None,
        true_mask: np.ndarray | None,
    ) -> dict[str, Any]:
        height, width = frame.image.shape[:2]
        scale = min(1.0, self.config.display_max_side / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        shown = frame.image if scale == 1.0 else cv2.resize(frame.image, size, interpolation=cv2.INTER_AREA)
        shown = shown.copy()
        box = None
        if frame.box is not None:
            box = [round(float(v) * scale, 1) for v in frame.box]
            x, y, w, h = (round(v) for v in box)
            cv2.rectangle(shown, (x, y), (x + w, y + h), (255, 255, 255), max(2, round(max(size) / 320)))
        record: dict[str, Any] = {
            "index": int(frame.index),
            "time_s": round(frame.index / fps, 2) if fps > 0 else None,
            "score": score,
            "box": box,
            "image": f"frame_{frame.index:05d}.jpg",
            "mask": None,
            "overlay": None,
            "marked_fraction": None,
            "face": None,  # the aligned crop the model sees, and the two regions on it
            "face_mask": None,
            "face_truth": None,
        }
        if frame.crop_rgb is not None:
            record["face"] = f"face_{frame.index:05d}.jpg"
            cv2.imwrite(str(out_dir / record["face"]), cv2.cvtColor(frame.crop_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        if true_mask is not None:
            record["face_truth"] = f"truth_{frame.index:05d}.png"
            cv2.imwrite(str(out_dir / record["face_truth"]), mask_layer(true_mask / 255.0, _TRUTH_BGR))
        cv2.imwrite(str(out_dir / record["image"]), shown, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if mask_prob is not None and frame.affine is not None:
            full = project_mask(mask_prob, frame.affine, self.extract.img_size, (height, width))
            full = full if scale == 1.0 else cv2.resize(full, size, interpolation=cv2.INTER_LINEAR)
            layer = mask_layer(full)
            crop = cv2.resize(mask_prob.astype(np.float32), (self.extract.img_size,) * 2, interpolation=cv2.INTER_LINEAR)
            record["face_mask"] = f"facemask_{frame.index:05d}.png"
            cv2.imwrite(str(out_dir / record["face_mask"]), mask_layer(crop))
            record["mask"] = f"mask_{frame.index:05d}.png"
            record["overlay"] = f"overlay_{frame.index:05d}.jpg"
            record["marked_fraction"] = float((mask_prob >= MASK_THRESHOLD).mean())  # of the face crop
            cv2.imwrite(str(out_dir / record["mask"]), layer)
            cv2.imwrite(str(out_dir / record["overlay"]), composite(shown, layer), [cv2.IMWRITE_JPEG_QUALITY, 92])
        return record


def summary(result: dict[str, Any]) -> str:
    if result["decision"] is None:
        return str(result["message"])
    decision = "Sahte" if result["decision"] == "fake" else "Gerçek"
    number = lambda value: f"{value:.4f}".replace(".", ",")  # noqa: E731
    return (
        f"Karar: {decision} (skor {number(result['score'])}, eşik {number(result['threshold'])}); "
        f"yüz bulunan kare: {result['frames_with_face']}/{result['frames_sampled']}; süre: {result['seconds']} s"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phdnet analyze", description=__doc__)
    parser.add_argument("input", help="video or image")
    parser.add_argument("--out", required=True, help="folder for result.json and the images")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--calibration", default=None, help="calibration.json of the checkpoint")
    parser.add_argument("overrides", nargs="*", help="a.b.c=value, e.g. device=cpu")
    args = parser.parse_intermixed_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    paths = ProjectPaths.from_env()
    overrides = list(args.overrides)
    if args.calibration:
        overrides.append(f"calibration={args.calibration}")
    try:
        source = Path(args.input)
        if not source.is_file():
            raise FileNotFoundError(f"Dosya bulunamadı: {source}")
        analyzer = Analyzer.from_config(load_demo_config(args.config, overrides, paths), paths)
        out = Path(args.out)
        result = analyzer.analyze(source, out)
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        sys.stderr.write(f"analyze: {exc}\n")
        return 1
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.stdout.write(f"{summary(result)}\nSonuç klasörü: {out}\n")
    return 0 if result["decision"] is not None else 2


if __name__ == "__main__":
    sys.exit(main())
