"""``phdnet seeds``: mean, standard deviation and 95% t interval of metrics over training seeds.

A metric is addressed by its dotted path in metrics.json, e.g. ``video.mean.auc``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t

from phdnet.eval.evaluate import METRICS_FILE
from phdnet.eval.jsonio import write_json
from phdnet.eval.report import Table
from phdnet.stats.tables import number, write_tables

# Bookkeeping and point lists, not metrics.
_SKIPPED = {"config", "curves", "failure_cases", "reasons", "selection", "perturbation", "calibration_sha256"}
DEFAULT_KEYS = (
    "frame.auc", "frame.eer", "frame.ap", "video.mean.auc", "video.mean.eer", "video.mean.ap",
    "video.mean.at_val_thresh.balanced_acc", "video.mean.tpr_at_fpr.tpr_at_fpr_1e-2",
    "frame.calibration.ece", "frame.calibration.calibrated_ece", "pixel.tampered_only.dice_at_0.50",
    "pixel.tampered_only.iou_at_0.50", "pixel.tampered_only.pixel_auc",
)


class SeedsError(ValueError):
    """The runs are not seeds of one experiment."""


def flatten(node: Mapping[str, Any], prefix: str = "") -> dict[str, float | None]:
    """Numeric leaves by dotted path. ``null`` (an undefined metric) is kept as None."""
    out: dict[str, float | None] = {}
    for key, value in node.items():
        # The top-level "calibration" block holds fitted settings; frame.calibration holds metrics.
        if key in _SKIPPED or (not prefix and key == "calibration"):
            continue
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(flatten(value, path + "."))
        elif value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)):
            out[path] = value
    return out


def summarize(values: Sequence[float | None]) -> dict[str, Any]:
    """n counts the seeds with a finite value; a single seed has no spread and no interval."""
    finite = np.array([v for v in values if v is not None and math.isfinite(v)], dtype=np.float64)
    out: dict[str, Any] = {"n": int(finite.size), "n_seeds": len(values)}
    mean = float(finite.mean()) if finite.size else math.nan
    sd = float(finite.std(ddof=1)) if finite.size > 1 else math.nan
    half = float(student_t.ppf(0.975, finite.size - 1)) * sd / math.sqrt(finite.size) if finite.size > 1 else math.nan
    out.update(mean=mean, sd=sd, ci95_low=mean - half, ci95_high=mean + half)
    if finite.size == 0:
        out["reason"] = "undefined in every seed"
    elif finite.size == 1:
        out["reason"] = "one value: no spread or interval"
    return out


def _benchmark_key(data: Mapping[str, Any]) -> str:
    key = str(data["benchmark"])
    perturbation = data.get("perturbation") or {}
    if perturbation.get("kind", "none") != "none":
        key += " " + ",".join(f"{k}={v}" for k, v in sorted(perturbation.items()))
    selection = data.get("selection") or {}
    if selection.get("filters"):
        key += " filters=" + json.dumps(selection["filters"], sort_keys=True)
    if selection.get("max_frames") is not None:
        key += f" max_frames={selection['max_frames']}"
    return key


def load_run(folder: str | Path) -> dict[str, dict[str, Any]]:
    files = sorted(Path(folder).rglob(METRICS_FILE))
    if not files:
        raise SeedsError(f"no {METRICS_FILE} under {folder}")
    out: dict[str, dict[str, Any]] = {}
    for file in files:
        data = json.loads(file.read_text(encoding="utf-8"))
        key = _benchmark_key(data)
        if key in out:
            raise SeedsError(f"{folder} holds two metric files of {key!r}")
        out[key] = data
    return out


def _check_seeds(benchmark: str, entries: Sequence[Mapping[str, Any]]) -> None:
    for field, read in (
        ("scored frames", lambda d: d.get("frames_sha256")),
        ("calibration status", lambda d: (d.get("calibration") or {}).get("status")),
    ):
        if len({read(d) for d in entries}) > 1:
            raise SeedsError(f"{benchmark}: the runs differ in {field}")
    shas = [d.get("checkpoint_sha256") for d in entries]
    if len(shas) > 1 and len(set(shas)) != len(shas):
        raise SeedsError(f"{benchmark}: two runs have the same checkpoint; they are not different seeds")


def aggregate_seeds(runs: Sequence[str | Path], keys: Sequence[str] | None = None) -> dict[str, Any]:
    """Every numeric metric is aggregated; ``keys`` must each exist somewhere."""
    loaded = [load_run(r) for r in runs]
    if any(set(run) != set(loaded[0]) for run in loaded):
        raise SeedsError(f"the runs cover different benchmarks: {[sorted(run) for run in loaded]}")
    benchmarks: dict[str, Any] = {}
    for name in loaded[0]:
        entries = [run[name] for run in loaded]
        _check_seeds(name, entries)
        flat = [flatten(e) for e in entries]
        paths = dict.fromkeys(k for f in flat for k in f)
        benchmarks[name] = {path: summarize([f.get(path) for f in flat]) for path in paths}
    unknown = [k for k in keys or () if not any(k in b for b in benchmarks.values())]
    if unknown:
        raise SeedsError(f"no metric file has the key(s) {unknown}")
    return {"runs": [str(r) for r in runs], "n_seeds": len(loaded), "benchmarks": benchmarks}


def build_table(result: Mapping[str, Any], keys: Sequence[str]) -> Table:
    columns = ("benchmark", "metric", "n", "mean", "sd", "95% CI low", "95% CI high")
    rows = []
    for benchmark, metrics in result["benchmarks"].items():
        for key in keys:
            entry = metrics.get(key) or summarize([None] * result["n_seeds"])
            rows.append(
                [benchmark, key, entry["n"], *(number(entry[k]) for k in ("mean", "sd", "ci95_low", "ci95_high"))]
            )
    return Table("seeds", f"Mean over {result['n_seeds']} seed(s), 95% t interval", columns, rows)


def write_seeds(runs: Sequence[str | Path], out: str | Path, keys: Sequence[str] | None = None) -> list[Path]:
    result = aggregate_seeds(runs, keys)
    written = [write_json(Path(out) / "seeds.json", result)]
    return written + write_tables([build_table(result, keys or DEFAULT_KEYS)], out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phdnet seeds", description=__doc__)
    parser.add_argument("--runs", required=True, nargs="+", help="one folder of metrics.json files per seed")
    parser.add_argument("--out", required=True)
    parser.add_argument("--keys", nargs="+", default=None, help="dotted metric keys of the table")
    args = parser.parse_args(argv)
    try:
        written = write_seeds(args.runs, args.out, args.keys)
    except (SeedsError, FileNotFoundError, ValueError) as exc:
        sys.stderr.write(f"seeds: {exc}\n")
        return 1
    sys.stdout.write("".join(f"{p}\n" for p in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
