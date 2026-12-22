"""The metrics step: prediction files + calibration -> metrics.json. No GPU, no images."""

from __future__ import annotations

import argparse
import hashlib
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field, field_validator

from phdnet.config import ConfigError, StrictModel, load_config, validate_config
from phdnet.eval.calibrate import CalibrationError, load_calibration
from phdnet.eval.jsonio import write_json
from phdnet.eval.metrics.binary import binary_metrics, threshold_metrics
from phdnet.eval.metrics.common import NAN, undefined
from phdnet.eval.metrics.geometry import embedding_geometry
from phdnet.eval.metrics.her import her_stats
from phdnet.eval.metrics.pixel import pixel_metrics
from phdnet.eval.metrics.video import VIDEO_AGGREGATORS, aggregate_videos
from phdnet.eval.predictions import ARRAYS_FILE, PIXEL_THRESHOLDS, PredictionError, Predictions, load_predictions
from phdnet.utils.hashing import sha256_file

METRICS_FILE = "metrics.json"
METRICS_VERSION = 1
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "eval" / "metrics.yaml"
_REAL_NAMES = {"real", "youtube", "original", "real_on_real", ""}
# Not averaged over manipulations: counts, bookkeeping and point lists.
_NOT_AVERAGED = {"tp", "fp", "tn", "fn", "n_samples", "n_real", "n_fake", "threshold", "n_videos", "reasons", "curves"}


class MetricsConfig(StrictModel):
    video_agg: tuple[str, ...] = ("mean", "median", "max")
    multi_face_max: tuple[str, ...] = ("ffiw10k",)
    ffpp_summary_benchmarks: tuple[str, ...] = ("ffpp_c23", "ffpp_c40", "ffpp_c23_val", "ffpp_c40_val")
    ffpp_clean: tuple[str, ...] = ("Deepfakes", "Face2Face", "FaceSwap")
    ffpp_all: tuple[str, ...] = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
    real_on_real_benchmarks: tuple[str, ...] = ("real_on_real",)
    clusters: dict[str, str] = {}  # benchmark -> cluster unit of `phdnet compare`; others: each video on its own
    failure_cases: int = Field(15, ge=0)
    geometry_max_samples: int = Field(4000, gt=0)
    geometry_seed: int = 42

    @field_validator("video_agg", mode="before")
    @classmethod
    def _one_or_many(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value

    @field_validator("video_agg")
    @classmethod
    def _registered(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        unknown = [name for name in value if name not in VIDEO_AGGREGATORS]
        if unknown or not value:
            raise ValueError(f"unknown video aggregator {unknown}; available: {', '.join(VIDEO_AGGREGATORS.names())}")
        return value


class _Operating:
    """Thresholds and temperature of one level (frame, or one video aggregator)."""

    def __init__(self, entry: dict[str, Any] | None) -> None:
        self.val = 0.5 if entry is None else float(entry["thresholds"]["youden"])
        self.eer = None if entry is None else float(entry["thresholds"]["eer"])
        self.temperature = None if entry is None else float(entry["temperature"])

    def metrics(self, label: np.ndarray, prob: np.ndarray, logit: np.ndarray, curves: bool = False) -> dict[str, Any]:
        return binary_metrics(
            label, prob, logits=logit, val_threshold=self.val, eer_threshold=self.eer,
            temperature=self.temperature, with_curves=curves,
        )


class _Evaluation:
    def __init__(self, predictions: Predictions, calibration: dict[str, Any] | None, config: MetricsConfig) -> None:
        self.p = predictions
        self.config = config
        self.benchmark = predictions.meta.get("catalog")
        if not self.benchmark:
            raise PredictionError("the predictions do not say which catalog entry they were made from")
        self.prob = predictions.prob
        self.multi_face = self.benchmark in config.multi_face_max
        self.frame_point = _Operating(None if calibration is None else calibration["frame"])
        self.video_points = {}
        for name in config.video_agg:
            if calibration is not None and name not in calibration["video"]:
                raise CalibrationError(f"the calibration has no thresholds for video aggregator {name!r}; recalibrate")
            self.video_points[name] = _Operating(None if calibration is None else calibration["video"][name])

    def frame(self, index: np.ndarray, curves: bool = False) -> dict[str, Any]:
        return self.frame_point.metrics(self.p.label[index], self.prob[index], self.p.logit[index], curves)

    def video(self, index: np.ndarray, curves: bool = False) -> dict[str, Any]:
        out = {}
        for name, point in self.video_points.items():
            scores = aggregate_videos(
                self.p.video_key[index], self.p.label[index], self.prob[index], self.p.logit[index],
                self.p.frame_index[index], name, self.multi_face,
            )
            metrics = point.metrics(scores.label, scores.prob, scores.logit, curves)
            metrics["n_videos"] = int(scores.label.size)
            metrics["mean_frames_per_video"] = float(scores.n_frames.mean()) if scores.n_frames.size else NAN
            out[name] = metrics
        return out

    def manipulations(self) -> list[str]:
        """Fake manipulations in order of first appearance."""
        names = dict.fromkeys(self.p.manipulation[self.p.label == 1].tolist())
        return [name for name in names if name.lower() not in _REAL_NAMES]

    def against_reals(self, manipulation: str) -> tuple[np.ndarray, np.ndarray]:
        """(fakes of the manipulation, the reals they are compared with: their own group if there are groups)."""
        fake = (self.p.manipulation == manipulation) & (self.p.label == 1)
        real = self.p.label == 0
        if (self.p.real_group != "").any():
            real = real & np.isin(self.p.real_group, np.unique(self.p.real_group[fake]))
        return fake, real

    def per_manipulation(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in self.manipulations():
            fake, real = self.against_reals(name)
            index = fake | real
            entry: dict[str, Any] = {
                "n_fake_frames": int(fake.sum()),
                "n_real_frames": int(real.sum()),
                "frame": self.frame(index),
                "video": self.video(index),
            }
            if self.p.her is not None:
                entry["her"] = her_stats(self.p.her[index], self.p.label[index])
            if self.p.pixel is not None:
                own = self.p.manipulation == name
                entry["pixel"] = pixel_metrics(self.p.pixel.select(own), self.p.label[own])
            out[name] = entry
        return out

    def categories(self, per_manipulation: dict[str, Any]) -> dict[str, Any]:
        """Mean over the manipulations of each category (DF40); every method weighs the same."""
        members: dict[str, list[str]] = {}
        for name in per_manipulation:
            found = np.unique(self.p.category[(self.p.manipulation == name) & (self.p.label == 1)])
            if found.size != 1:
                raise PredictionError(f"manipulation {name!r} has several categories: {found.tolist()}")
            if found[0]:
                members.setdefault(str(found[0]), []).append(name)
        out = {}
        for category, names in members.items():
            entries = [per_manipulation[name] for name in names]
            mean = _mean_of([{k: e[k] for k in ("frame", "video")} for e in entries])
            out[category] = {"manipulations": names, **mean}
        return out

    def ffpp_pixel(self, per_manipulation: dict[str, Any]) -> dict[str, Any] | None:
        if self.p.pixel is None or self.benchmark not in self.config.ffpp_summary_benchmarks:
            return None
        out = {}
        for key, names in (("avg_3_clean", self.config.ffpp_clean), ("avg_4_all", self.config.ffpp_all)):
            usable = [n for n in names if per_manipulation.get(n, {}).get("pixel", {}).get("n_tampered", 0) > 0]
            entry: dict[str, Any] = {"manipulations": list(names)}
            if len(usable) == len(names):
                entry.update(_mean_of([per_manipulation[n]["pixel"]["tampered_only"] for n in names]))
                entry.pop("n_tampered", None)
                entry.pop("best_f1_thresh", None)
            else:
                missing = sorted(set(names) - set(usable))
                undefined(entry, f"no annotated fakes of {missing}", "dice_at_0.50", "iou_at_0.50", "best_f1", "pixel_auc")
            out[key] = entry
        return out

    def real_on_real(self) -> dict[str, Any]:
        real = self.p.label == 0
        prob = self.prob[real]
        result: dict[str, Any] = {"num_real_frames": int(real.sum()), "val_threshold": self.frame_point.val}
        if not prob.size:
            undefined(result, "no real frames", "fpr_at_0.50", "fpr_at_val_thresh", "mean_prob", "real_mask_fp_pixel_rate")
            return result
        label = np.zeros(prob.size, dtype=np.int64)
        for key, threshold in (("fpr_at_0.50", 0.5), ("fpr_at_val_thresh", self.frame_point.val)):
            result[key] = threshold_metrics(label, prob, threshold)["fp"] / prob.size
        result["mean_prob"] = float(np.mean(prob))
        if self.p.pixel is None:
            undefined(result, "the predictions have no mask statistics", "real_mask_fp_pixel_rate")
        else:
            flagged = self.p.pixel.predicted_positive[real, PIXEL_THRESHOLDS.index(0.5)]
            result["real_mask_fp_pixel_rate"] = int(flagged.sum(dtype=np.int64)) / int(
                self.p.pixel.n_pixels[real].sum(dtype=np.int64)
            )
        return result

    def failure_cases(self) -> dict[str, Any]:
        """The most confident errors: fakes with the lowest and reals with the highest fake probability."""
        out = {}
        for key, label, sign in (("false_negatives", 1, 1.0), ("false_positives", 0, -1.0)):
            rows = np.where(self.p.label == label)[0]
            rows = rows[np.argsort(sign * self.prob[rows])][: self.config.failure_cases]
            out[key] = [
                {
                    "index": int(i),
                    "label": label,
                    "prob": float(self.prob[i]),
                    "logit": float(self.p.logit[i]),
                    "video_key": str(self.p.video_key[i]),
                    "frame_index": int(self.p.frame_index[i]),
                    "face_idx": int(self.p.face_idx[i]),
                    "manipulation": str(self.p.manipulation[i]),
                    "compression": str(self.p.compression[i]),
                    "face_file": str(self.p.face_file[i]),
                }
                for i in rows
            ]
        return out

    def geometry(self) -> dict[str, Any] | None:
        if self.p.embedding is None:
            return None
        rows = self.p.embedding_index
        return embedding_geometry(
            self.p.embedding, self.p.label[rows], self.p.manipulation[rows],
            self.config.geometry_max_samples, self.config.geometry_seed,
        )


def _mean_of(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Key-wise mean of equally shaped metric dicts; NaN values are left out of their mean."""
    out: dict[str, Any] = {}
    for key in dict.fromkeys(k for e in entries for k in e):
        if key in _NOT_AVERAGED:
            continue
        values = [e[key] for e in entries if key in e]
        if all(isinstance(v, dict) for v in values):
            out[key] = _mean_of(values)
        elif all(isinstance(v, (int, float)) for v in values):
            finite = [float(v) for v in values if not math.isnan(v)]
            if finite:
                out[key] = float(np.mean(finite))
            else:
                undefined(out, "undefined for every manipulation", key)
    return out


def frames_fingerprint(predictions: Predictions) -> str:
    """Identifies the scored frame set, so a perturbed run finds the clean run of the same frames."""
    rows = sorted(f"{f}\t{y}" for f, y in zip(predictions.face_file.tolist(), predictions.label.tolist()))
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def _checkpoint_sha(predictions: Predictions) -> str | None:
    return (predictions.meta.get("checkpoint") or {}).get("sha256")


def evaluate(predictions: Predictions, calibration: dict[str, Any] | None, config: MetricsConfig) -> dict[str, Any]:
    """All metrics of one prediction set. ``calibration=None``: threshold 0.5 and no temperature."""
    meta = predictions.meta
    scorer = ((meta.get("config") or {}).get("scorer") or {}).get("kind")
    sha = _checkpoint_sha(predictions)
    status = "calibrated"
    if calibration is None:
        status = "uncalibrated"
    elif scorer == "constant_mask":
        calibration, status = None, "not_applicable"  # a baseline without a model has nothing to calibrate
    elif sha is None or calibration["checkpoint_sha256"] != sha:
        raise CalibrationError(
            f"calibration was made with checkpoint {calibration['checkpoint_sha256']}, "
            f"the predictions with {sha}"
        )
    run = _Evaluation(predictions, calibration, config)
    everything = np.ones(len(predictions), dtype=bool)
    per_manipulation = run.per_manipulation()
    config_meta = meta.get("config") or {}
    result: dict[str, Any] = {
        "format_version": METRICS_VERSION,
        "benchmark": run.benchmark,
        "scorer": scorer,
        "checkpoint_sha256": sha,
        "perturbation": meta.get("perturbation"),
        "selection": {"filters": config_meta.get("filters") or {}, "max_frames": config_meta.get("max_frames")},
        "frames_sha256": frames_fingerprint(predictions),
        "calibration": {"status": status},
        "config": config.model_dump(mode="json"),
        "num_frames": len(predictions),
        "num_videos": int(np.unique(predictions.video_key).size),
        "frame": run.frame(everything, curves=True),
        "video": run.video(everything, curves=True),
        "per_manipulation": per_manipulation,
    }
    if calibration is not None:
        result["calibration"].update(
            frame={k: calibration["frame"][k] for k in ("thresholds", "temperature")},
            video={n: {k: calibration["video"][n][k] for k in ("thresholds", "temperature")} for n in config.video_agg},
        )
    categories = run.categories(per_manipulation)
    if categories:
        result["categories"] = categories
    result["pixel"] = None if predictions.pixel is None else pixel_metrics(predictions.pixel, predictions.label)
    ffpp = run.ffpp_pixel(per_manipulation)
    if ffpp is not None:
        result["ffpp_pixel"] = ffpp
    result["her"] = None if predictions.her is None else her_stats(predictions.her, predictions.label)
    result["geometry"] = run.geometry()
    if run.benchmark in config.real_on_real_benchmarks:
        result["real_on_real"] = run.real_on_real()
    result["failure_cases"] = run.failure_cases()
    return result


def _targets(folders: list[Path], out: str | None) -> list[Path]:
    if out is None:
        return [folder / METRICS_FILE for folder in folders]
    if len(folders) == 1:
        return [Path(out) / METRICS_FILE]
    names = [folder.name for folder in folders]
    if len(set(names)) != len(names):
        raise ConfigError(f"--out needs distinct prediction folder names, got {names}")
    return [Path(out) / name / METRICS_FILE for name in names]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phdnet metrics", description=__doc__)
    parser.add_argument("--predictions", required=True, nargs="+", help="prediction folders")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--calibration", help="calibration.json of the same checkpoint")
    group.add_argument("--uncalibrated", action="store_true", help="threshold 0.5, no temperature")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out", default=None, help="output folder (default: next to the predictions)")
    parser.add_argument("overrides", nargs="*", help="a.b.c=value")
    args = parser.parse_intermixed_args(argv)
    # `--predictions DIR video_agg=max`: argparse hands the override to --predictions; take it back.
    overrides = [a for a in args.predictions if "=" in a and not Path(a).is_dir()]
    folders = [Path(a) for a in args.predictions if a not in overrides]
    if not folders:
        parser.error("--predictions needs at least one folder")
    try:
        config = validate_config(MetricsConfig, load_config(args.config, overrides + args.overrides))
        targets = _targets(folders, args.out)
        calibration = None if args.uncalibrated else load_calibration(args.calibration)
        for folder, target in zip(folders, targets):
            result = evaluate(load_predictions(folder), calibration, config)
            result["predictions"] = str(folder)
            result["predictions_sha256"] = sha256_file(folder / ARRAYS_FILE)
            if calibration is not None and result["calibration"]["status"] == "calibrated":
                result["calibration"]["sha256"] = sha256_file(args.calibration)
            write_json(target, result)
            sys.stdout.write(f"{folder}: {result['num_frames']} frames -> {target}\n")
    except (CalibrationError, ConfigError, PredictionError, FileNotFoundError, ValueError) as exc:
        sys.stderr.write(f"metrics: {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
