"""``phdnet compare``: each run against a baseline, on the same videos of the same benchmarks.

Every number of a row is at video level: the frames of a video are not independent samples. All three
tests also respect clusters of dependent videos (``--cluster``; ``auto`` reads the unit of each benchmark
from ``clusters`` in configs/eval/metrics.yaml).
Differences are run minus baseline. p-values are Holm-adjusted within each benchmark, over the runs
compared there, separately per test; significance marks come from the adjusted values.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from phdnet.config import ConfigError, load_config, validate_config
from phdnet.eval.calibrate import CalibrationError, load_calibration
from phdnet.eval.evaluate import DEFAULT_CONFIG, MetricsConfig
from phdnet.eval.jsonio import write_json
from phdnet.eval.metrics.binary import sigmoid
from phdnet.eval.metrics.video import VIDEO_AGGREGATORS, VideoScores, aggregate_videos
from phdnet.eval.predictions import META_FILE, PredictionError, Predictions, load_predictions
from phdnet.eval.report import Table
from phdnet.stats.bootstrap import paired_bootstrap
from phdnet.stats.clusters import CLUSTERS
from phdnet.stats.delong import delong_test
from phdnet.stats.multiple import holm
from phdnet.stats.tables import mark, number, p_cell, write_tables
from phdnet.stats.wilcoxon import wilcoxon_errors

TESTS = ("delong", "bootstrap", "wilcoxon")
AUTO = "auto"


class CompareError(ValueError):
    """The two sides cannot be paired."""


@dataclass(frozen=True)
class Settings:
    video_agg: str = "mean"
    cluster: str = "video"
    n_boot: int = 2000
    seed: int = 42


def benchmark_key(predictions: Predictions) -> str:
    """Readable identity of what was scored: catalog, perturbation and selection."""
    meta = predictions.meta
    config = meta.get("config") or {}
    if not meta.get("catalog"):
        raise CompareError("predictions do not record their catalog entry")
    key = str(meta["catalog"])
    perturbation = meta.get("perturbation") or {}
    if perturbation.get("kind", "none") != "none":
        key += " " + ",".join(f"{k}={v}" for k, v in sorted(perturbation.items()))
    if config.get("filters"):
        key += " filters=" + json.dumps(config["filters"], sort_keys=True)
    if config.get("max_frames") is not None:
        key += f" max_frames={config['max_frames']}"
    return key


def find_sets(folder: str | Path) -> dict[str, Path]:
    """Every finished prediction folder under ``folder``, by benchmark key."""
    metas = sorted(Path(folder).rglob(META_FILE))
    if not metas:
        raise CompareError(f"no predictions under {folder}")
    found: dict[str, Path] = {}
    for meta in metas:
        key = benchmark_key(load_predictions(meta.parent))
        if key in found:
            raise CompareError(f"{folder} holds two prediction sets of {key!r}: {found[key]} and {meta.parent}")
        found[key] = meta.parent
    return found


def align(baseline: Predictions, run: Predictions) -> np.ndarray:
    """Row order of ``run`` that matches ``baseline`` frame by frame (paired by face file)."""
    for side, p in (("baseline", baseline), ("run", run)):
        if np.unique(p.face_file).size != len(p):
            raise CompareError(f"the {side} predictions list a face file more than once")
    order_base, order_run = np.argsort(baseline.face_file), np.argsort(run.face_file)
    if len(baseline) != len(run) or not np.array_equal(baseline.face_file[order_base], run.face_file[order_run]):
        missing = np.setdiff1d(baseline.face_file, run.face_file).size
        extra = np.setdiff1d(run.face_file, baseline.face_file).size
        raise CompareError(f"different frames: {missing} of the baseline are missing in the run, {extra} are extra")
    index = np.empty(len(baseline), dtype=np.int64)
    index[order_base] = order_run
    for name in ("label", "video_key"):
        differing = int(np.count_nonzero(getattr(baseline, name) != getattr(run, name)[index]))
        if differing:
            raise CompareError(f"{name} differs for {differing} paired frames")
    return index


def video_scores(predictions: Predictions, rows: np.ndarray, settings: Settings, multi_face: bool) -> VideoScores:
    return aggregate_videos(
        predictions.video_key[rows], predictions.label[rows], predictions.prob[rows], predictions.logit[rows],
        predictions.frame_index[rows], settings.video_agg, multi_face,
    )


def calibrated_probs(scores: VideoScores, predictions: Predictions, calibration: dict[str, Any] | None,
                     settings: Settings) -> np.ndarray:
    if calibration is None:
        return scores.prob
    sha = (predictions.meta.get("checkpoint") or {}).get("sha256")
    if calibration["checkpoint_sha256"] != sha:
        raise CalibrationError(f"calibration of checkpoint {calibration['checkpoint_sha256']}, predictions of {sha}")
    if settings.video_agg not in calibration["video"]:
        raise CalibrationError(f"the calibration has no temperature for video aggregator {settings.video_agg!r}")
    return sigmoid(scores.logit / float(calibration["video"][settings.video_agg]["temperature"]))


def cluster_labels(predictions: Predictions, scores: VideoScores, unit: str) -> np.ndarray:
    keys, first = np.unique(predictions.video_key, return_index=True)
    rows = first[np.searchsorted(keys, scores.video_key)]
    return CLUSTERS.get(unit)(predictions.dataset[rows], predictions.video_id[rows], scores.video_key)


def compare_pair(
    baseline: Predictions,
    run: Predictions,
    settings: Settings,
    *,
    multi_face: bool = False,
    calibrations: tuple[dict[str, Any] | None, dict[str, Any] | None] = (None, None),
) -> dict[str, Any]:
    """All tests of one run against the baseline on one benchmark (no multiplicity correction yet)."""
    index = align(baseline, run)
    base = video_scores(baseline, np.arange(len(baseline)), settings, multi_face)
    other = video_scores(run, index, settings, multi_face)
    clusters = cluster_labels(baseline, base, settings.cluster)
    boot = paired_bootstrap(
        base.label, other.prob, base.prob, clusters=clusters, n_boot=settings.n_boot, seed=settings.seed
    )
    delong = delong_test(base.label, other.prob, base.prob, clusters=clusters)
    ranks = wilcoxon_errors(
        base.label,
        calibrated_probs(other, run, calibrations[1], settings),
        calibrated_probs(base, baseline, calibrations[0], settings),
        clusters=clusters,
    )
    return {
        "n_videos": int(base.label.size),
        "n_clusters": boot.n_clusters,
        "auc_baseline": boot.auc_b,
        "auc_run": boot.auc_a,
        "auc_diff": boot.diff,
        "bootstrap": {k: v for k, v in asdict(boot).items() if k not in ("auc_a", "auc_b", "diff", "n_clusters")},
        "delong": {"z": delong.z, "p_value": delong.p_value, "reason": delong.reason},
        "wilcoxon": {
            "mean_error_run": ranks.mean_error_a,
            "mean_error_baseline": ranks.mean_error_b,
            "p_value": ranks.p_value,
            "n_nonzero": ranks.n_nonzero,
        },
    }


def adjust(comparisons: list[dict[str, Any]]) -> None:
    """Add ``p_holm`` to every test, over the comparisons of one benchmark."""
    for test in TESTS:
        for entry, value in zip(comparisons, holm([c[test]["p_value"] for c in comparisons])):
            entry[test]["p_holm"] = float(value)


def _labels(folders: Sequence[str | Path]) -> list[str]:
    paths = [Path(f).resolve() for f in folders]
    names = [p.name for p in paths]
    return [n if names.count(n) == 1 else p.as_posix() for n, p in zip(names, paths)]


def compare(
    baseline: str | Path,
    runs: Sequence[str | Path],
    settings: Settings,
    *,
    multi_face_max: Sequence[str] = (),
    cluster_units: Mapping[str, str] | None = None,
    baseline_calibration: str | Path | None = None,
    run_calibrations: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    VIDEO_AGGREGATORS.get(settings.video_agg)
    units = dict(cluster_units or {})
    for unit in units.values() if settings.cluster == AUTO else (settings.cluster,):
        CLUSTERS.get(unit)
    if (baseline_calibration is None) != (run_calibrations is None):
        raise CompareError("give calibrations for the baseline and for every run, or for none")
    if run_calibrations is not None and len(run_calibrations) != len(runs):
        raise CompareError(f"{len(run_calibrations)} run calibrations for {len(runs)} runs")
    base_cal = None if baseline_calibration is None else load_calibration(baseline_calibration)
    run_cals = [None] * len(runs) if run_calibrations is None else [load_calibration(p) for p in run_calibrations]
    base_sets = find_sets(baseline)
    run_sets = [find_sets(r) for r in runs]
    names = _labels(runs)
    for name, sets in zip(names, run_sets):
        if set(sets) != set(base_sets):
            raise CompareError(
                f"{name} and the baseline cover different benchmarks: only baseline "
                f"{sorted(set(base_sets) - set(sets))}, only run {sorted(set(sets) - set(base_sets))}"
            )
    benchmarks: dict[str, Any] = {}
    for key, folder in base_sets.items():
        base = load_predictions(folder)
        multi_face = base.meta["catalog"] in multi_face_max
        unit = units.get(base.meta["catalog"], "video") if settings.cluster == AUTO else settings.cluster
        entries = []
        for name, sets, calibration in zip(names, run_sets, run_cals):
            try:
                entry = compare_pair(
                    base, load_predictions(sets[key]), replace(settings, cluster=unit),
                    multi_face=multi_face, calibrations=(base_cal, calibration),
                )
            except (CompareError, CalibrationError, ValueError) as exc:
                raise CompareError(f"{name} on {key}: {exc}") from exc
            entries.append({"run": name, "predictions": str(sets[key]), **entry})
        adjust(entries)
        benchmarks[key] = {
            "baseline_predictions": str(folder), "cluster": unit, "family_size": len(entries), "comparisons": entries
        }
    return {
        "level": "video",
        **asdict(settings),
        "error": "squared_error_of_uncalibrated_probability" if base_cal is None
        else "squared_error_of_calibrated_probability",
        "multiple_testing": "Holm within each benchmark, per test",
        "baseline": _labels([baseline])[0],
        "benchmarks": benchmarks,
    }


def build_table(result: Mapping[str, Any]) -> Table:
    columns = (
        "benchmark", "run", "videos", "cluster unit", "clusters", "AUC baseline", "AUC run", "AUC diff", "diff CI low",
        "diff CI high", "p bootstrap", "p bootstrap (Holm)", "sig bootstrap", "z DeLong", "p DeLong",
        "p DeLong (Holm)", "sig DeLong", "error baseline", "error run", "p Wilcoxon", "p Wilcoxon (Holm)",
        "sig Wilcoxon",
    )
    rows = []
    for benchmark, block in result["benchmarks"].items():
        for c in block["comparisons"]:
            boot, delong, ranks = c["bootstrap"], c["delong"], c["wilcoxon"]
            row = [benchmark, c["run"], c["n_videos"], block["cluster"], c["n_clusters"]]
            row += [number(c[k]) for k in ("auc_baseline", "auc_run", "auc_diff")]
            row += [number(boot["diff_low"]), number(boot["diff_high"])]
            row += [p_cell(boot["p_value"]), p_cell(boot["p_holm"]), mark(boot["p_holm"])]
            row += [number(delong["z"]), p_cell(delong["p_value"]), p_cell(delong["p_holm"]), mark(delong["p_holm"])]
            row += [number(ranks["mean_error_baseline"]), number(ranks["mean_error_run"])]
            row += [p_cell(ranks["p_value"]), p_cell(ranks["p_holm"]), mark(ranks["p_holm"])]
            rows.append(row)
    title = (
        f"Video-level comparison against {result['baseline']} (aggregation: {result['video_agg']}, "
        f"B={result['n_boot']}, error: {result['error']}; "
        "Holm within benchmark)"
    )
    return Table("comparison", title, columns, rows)


def write_comparison(
    baseline: str | Path, runs: Sequence[str | Path], out: str | Path, settings: Settings, metrics: MetricsConfig,
    **calibrations: Any,
) -> list[Path]:
    result = compare(
        baseline, runs, settings, multi_face_max=metrics.multi_face_max, cluster_units=metrics.clusters, **calibrations
    )
    written = [write_json(Path(out) / "comparison.json", result)]
    return written + write_tables([build_table(result)], out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phdnet compare", description=__doc__)
    parser.add_argument("--baseline", required=True, help="prediction folder(s) of the baseline")
    parser.add_argument("--runs", required=True, nargs="+", help="folders with predictions of the same benchmarks")
    parser.add_argument("--out", required=True)
    parser.add_argument("--video-agg", default="mean", choices=VIDEO_AGGREGATORS.names())
    parser.add_argument("--cluster", default=AUTO, choices=[AUTO, *CLUSTERS.names()],
                        help="unit of independent observations in all three tests")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--baseline-calibration", help="calibration.json of the baseline")
    parser.add_argument("--run-calibrations", nargs="+", help="one calibration.json per run, same order")
    args = parser.parse_args(argv)
    try:
        metrics = validate_config(MetricsConfig, load_config(DEFAULT_CONFIG))
        written = write_comparison(
            args.baseline, args.runs, args.out, Settings(args.video_agg, args.cluster, args.n_boot, args.seed), metrics,
            baseline_calibration=args.baseline_calibration, run_calibrations=args.run_calibrations,
        )
    except (CompareError, CalibrationError, ConfigError, PredictionError, FileNotFoundError, ValueError) as exc:
        sys.stderr.write(f"compare: {exc}\n")
        return 1
    sys.stdout.write("".join(f"{p}\n" for p in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
