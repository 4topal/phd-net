"""FF++ validation predictions -> calibration.json (thresholds and temperatures fixed for all test sets)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from phdnet.eval.jsonio import write_json
from phdnet.eval.metrics.binary import binary_metrics
from phdnet.eval.metrics.calibration import fit_temperature, fit_thresholds
from phdnet.eval.metrics.video import VIDEO_AGGREGATORS, aggregate_videos
from phdnet.eval.predictions import ARRAYS_FILE, PredictionError, Predictions, load_predictions
from phdnet.utils.hashing import sha256_file

CALIBRATION_VERSION = 1
VAL_CATALOGS = ("ffpp_c23_val", "ffpp_c40_val")


class CalibrationError(ValueError):
    """The predictions may not be used for calibration, or the calibration does not fit."""


def require_ffpp_val(predictions: Predictions) -> str:
    """Return the checkpoint sha; refuse anything but clean FF++ validation scores of a model."""
    meta = predictions.meta
    catalog = meta.get("catalog")
    config = meta.get("config") or {}
    if catalog not in VAL_CATALOGS:
        raise CalibrationError(f"calibration needs FF++ val predictions {VAL_CATALOGS}, got catalog {catalog!r}")
    parts = (config.get("catalog_entry") or {}).get("parts") or []
    if not parts or any(p.get("manifest") != "ffpp" or p.get("split") != "val" for p in parts):
        raise CalibrationError(f"catalog {catalog!r} of these predictions does not select only the FF++ val split")
    if "split" in (config.get("filters") or {}):
        raise CalibrationError("these predictions override the split filter; calibrate on the unfiltered val split")
    if (meta.get("perturbation") or {}).get("kind") != "none":
        raise CalibrationError(f"calibration needs unperturbed predictions, got {meta.get('perturbation')}")
    if config.get("real_on_real") is not None:
        raise CalibrationError("the real-on-real control cannot be used for calibration")
    checkpoint = meta.get("checkpoint") or {}
    if not checkpoint.get("sha256"):
        raise CalibrationError("these predictions do not record a checkpoint sha256")
    return checkpoint["sha256"]


def _fit(labels: Any, probs: Any, logits: Any, level: str) -> dict[str, Any]:
    thresholds = fit_thresholds(labels, probs)
    temperature = fit_temperature(labels, logits)
    if math.isnan(temperature) or any(math.isnan(v) for v in thresholds.values()):
        raise CalibrationError(f"{level}: thresholds and temperature need both classes with differing scores")
    metrics = binary_metrics(
        labels, probs, logits=logits, val_threshold=thresholds["youden"],
        eer_threshold=thresholds["eer"], temperature=temperature,
    )
    return {"thresholds": thresholds, "temperature": temperature, "metrics": metrics}


def calibrate(folder: str | Path) -> dict[str, Any]:
    predictions = load_predictions(folder)
    checkpoint_sha = require_ffpp_val(predictions)
    prob = predictions.prob
    video: dict[str, Any] = {}
    num_videos = 0
    for name in VIDEO_AGGREGATORS.names():  # every one, so the metrics step may pick any of them
        scores = aggregate_videos(
            predictions.video_key, predictions.label, prob, predictions.logit, predictions.frame_index, name
        )
        num_videos = int(scores.label.size)
        video[name] = _fit(scores.label, scores.prob, scores.logit, f"video ({name})")
    config = predictions.meta.get("config") or {}
    return {
        "format_version": CALIBRATION_VERSION,
        "catalog": predictions.meta["catalog"],
        "selection": {"filters": config.get("filters") or {}, "max_frames": config.get("max_frames")},
        "checkpoint_sha256": checkpoint_sha,
        "predictions_sha256": sha256_file(Path(folder) / ARRAYS_FILE),
        "num_frames": len(predictions),
        "num_videos": num_videos,
        "frame": _fit(predictions.label, prob, predictions.logit, "frame"),
        "video": video,
    }


def load_calibration(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format_version") != CALIBRATION_VERSION:
        raise CalibrationError(f"{path}: calibration format {data.get('format_version')!r}, expected {CALIBRATION_VERSION}")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phdnet calibrate", description=__doc__)
    parser.add_argument("--predictions", required=True, help="folder with FF++ val predictions")
    parser.add_argument("--out", required=True, help="calibration.json to write")
    args = parser.parse_args(argv)
    try:
        result = calibrate(args.predictions)
    except (CalibrationError, PredictionError, FileNotFoundError) as exc:
        sys.stderr.write(f"calibrate: {exc}\n")
        return 1
    write_json(args.out, result)
    sys.stdout.write(
        f"calibrated on {result['num_frames']} frames / {result['num_videos']} videos -> {args.out}\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
