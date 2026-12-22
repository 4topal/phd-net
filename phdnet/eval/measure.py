"""``phdnet measure``: predict, calibrate and compute metrics for many models, resumable at any point.

Order: stage by stage, model by model, so an interrupted queue has complete stages. Layout:

    <output>/<stage folder>/<model>/<run>/     predictions + metrics.json
    <output>/<calibration folder>/<model>/     also calibration.json, fitted before anything else is measured
    <output>/tables/                           report, seeds, compare (``--tables``)

A finished run is recognised by the predict step itself (same checkpoint, data and settings) and reused.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import model_validator

from phdnet.config import ConfigError, StrictModel, load_config, validate_config
from phdnet.eval.calibrate import calibrate, load_calibration
from phdnet.eval.evaluate import DEFAULT_CONFIG, METRICS_FILE, METRICS_VERSION, MetricsConfig, evaluate
from phdnet.eval.jsonio import read_json, write_json
from phdnet.eval.predict import PredictConfig, predict, run_name
from phdnet.eval.predictions import ARRAYS_FILE, META_FILE, load_predictions
from phdnet.eval.report import write_report
from phdnet.eval.scorer import resolve_path
from phdnet.paths import ProjectPaths
from phdnet.stats.compare import AUTO, Settings, write_comparison
from phdnet.stats.seeds import write_seeds
from phdnet.utils.hashing import sha256_file

LOG = logging.getLogger(__name__)
CALIBRATION_FILE = "calibration.json"
_MAX_CONSECUTIVE_FAILURES = 3  # then the cause is the machine, not one benchmark


class ModelEntry(StrictModel):
    scorer: dict[str, Any]
    calibrated: bool = True  # false for scorers without a logit scale, e.g. constant_mask


class StageConfig(StrictModel):
    config: str  # a predict config
    folder: str
    only: tuple[str, ...] | None = None  # catalog names; null = every run of the config
    models: tuple[str, ...] | None = None  # null = every calibrated model


class ComparisonConfig(StrictModel):
    baseline: str
    runs: tuple[str, ...]


class MeasureConfig(StrictModel):
    output: str
    models: dict[str, ModelEntry]
    calibration: StageConfig  # one run on the validation split
    stages: dict[str, StageConfig]
    predict: dict[str, Any] = {}  # settings laid over every predict config, e.g. num_workers
    table_folders: tuple[str, ...] = ()  # stage folders that get a report
    statistics_folder: str | None = None  # stage folder used by seeds and comparison
    seeds: tuple[str, ...] = ()
    comparison: ComparisonConfig | None = None

    @model_validator(mode="after")
    def _known_models(self) -> MeasureConfig:
        used = {name for stage in self.stages.values() for name in stage.models or ()} | set(self.seeds)
        if self.comparison is not None:
            used |= {self.comparison.baseline, *self.comparison.runs}
        if used - set(self.models):
            raise ValueError(f"unknown models: {sorted(used - set(self.models))}")
        if (self.seeds or self.comparison) and self.statistics_folder is None:
            raise ValueError("seeds and comparison need 'statistics_folder'")
        return self


@dataclass(frozen=True)
class Task:
    stage: str
    model: str
    name: str  # of the run inside the predict config
    folder: Path
    calibration: Path | None
    fits_calibration: bool
    config: PredictConfig  # exactly one run

    @property
    def label(self) -> str:
        return f"{self.stage} / {self.model} / {self.name}"

    @property
    def scored(self) -> bool:
        return (self.folder / META_FILE).is_file()


def plan(config: MeasureConfig, paths: ProjectPaths, *, max_frames: int | None = None) -> list[Task]:
    """Every task in execution order; all configs are validated before anything runs."""
    root = resolve_path(config.output, paths)
    calibrated = tuple(name for name, model in config.models.items() if model.calibrated)
    tasks: list[Task] = []
    for stage_name, stage in {"calibration": config.calibration, **config.stages}.items():
        data = load_config(resolve_path(stage.config, paths))
        entries = data.pop("runs", None) or [{}]
        catalogs = [entry.get("catalog", data.get("catalog")) for entry in entries]
        if stage.only is not None and set(stage.only) - set(catalogs):
            raise ConfigError(f"{stage_name}: not in {stage.config}: {sorted(set(stage.only) - set(catalogs))}")
        for model in stage.models or calibrated:
            entry = config.models[model]
            scorer = entry.scorer if "kind" in entry.scorer else {**data.get("scorer", {}), **entry.scorer}
            for run, catalog in zip(entries, catalogs):
                if stage.only is not None and catalog not in stage.only:
                    continue
                merged = {**data, **config.predict, **{k: v for k, v in run.items() if k != "name"}, "scorer": scorer}
                if max_frames is not None:
                    merged["max_frames"] = min(max_frames, merged.get("max_frames") or max_frames)
                name = run_name(run, merged)
                folder = root / stage.folder / model / name
                calibration = root / config.calibration.folder / model / CALIBRATION_FILE if entry.calibrated else None
                tasks.append(
                    Task(stage_name, model, name, folder, calibration, stage_name == "calibration",
                         validate_config(PredictConfig, {**merged, "output": str(folder)}))
                )
    folders = [task.folder for task in tasks]
    repeated = sorted({str(f) for f in folders if folders.count(f) > 1})
    if repeated:
        raise ConfigError(f"two tasks write to the same folder: {repeated}")
    if sum(t.fits_calibration for t in tasks) != len(calibrated):
        raise ConfigError("the calibration config must have exactly one run")
    return tasks


def _metrics_current(file: Path, predictions_sha: str, calibration_sha: str | None, config: MetricsConfig) -> bool:
    if not file.is_file():
        return False
    stored = read_json(file)
    return (
        stored.get("format_version") == METRICS_VERSION
        and stored.get("predictions_sha256") == predictions_sha
        and (stored.get("calibration") or {}).get("sha256") == calibration_sha
        and stored.get("config") == config.model_dump(mode="json")
    )


def run_task(task: Task, metrics: MetricsConfig, paths: ProjectPaths) -> None:
    predict(task.config, paths)
    predictions_sha = sha256_file(task.folder / ARRAYS_FILE)
    if task.fits_calibration and (
        not task.calibration.is_file() or load_calibration(task.calibration)["predictions_sha256"] != predictions_sha
    ):
        write_json(task.calibration, calibrate(task.folder))
    if task.calibration is not None and not task.calibration.is_file():
        raise FileNotFoundError(f"{task.calibration} is missing: the calibration of {task.model} did not finish")
    calibration_sha = None if task.calibration is None else sha256_file(task.calibration)
    file = task.folder / METRICS_FILE
    if _metrics_current(file, predictions_sha, calibration_sha, metrics):
        return
    calibration = None if task.calibration is None else load_calibration(task.calibration)
    result = evaluate(load_predictions(task.folder), calibration, metrics)
    result["predictions"] = str(task.folder)
    result["predictions_sha256"] = predictions_sha
    if calibration_sha is not None:
        result["calibration"]["sha256"] = calibration_sha
    write_json(file, result)


def run_queue(
    tasks: Sequence[Task],
    execute: Callable[[Task], None],
    *,
    hours: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[list[Task], list[tuple[Task, str]]]:
    """(tasks not started because the time was up, failures). A failed task does not stop the others."""
    started = clock()
    failures: list[tuple[Task, str]] = []
    in_a_row = 0
    for i, task in enumerate(tasks):
        if hours is not None and clock() - started >= hours * 3600:
            return list(tasks[i:]), failures
        begin = clock()
        try:
            execute(task)
        except Exception as exc:  # noqa: BLE001 - logged, reported at the end and in the exit code
            LOG.exception("[%d/%d] FAILED %s", i + 1, len(tasks), task.label)
            failures.append((task, f"{type(exc).__name__}: {exc}"))
            in_a_row += 1
            if in_a_row == _MAX_CONSECUTIVE_FAILURES:
                LOG.error("%d failures in a row, stopping", in_a_row)
                return list(tasks[i + 1 :]), failures
            continue
        in_a_row = 0
        LOG.info("[%d/%d] %s done in %.1f min", i + 1, len(tasks), task.label, (clock() - begin) / 60)
    return [], failures


def write_tables(config: MeasureConfig, metrics: MetricsConfig, paths: ProjectPaths) -> list[Path]:
    root = resolve_path(config.output, paths)
    out = root / "tables"
    written: list[Path] = []
    for folder in config.table_folders:
        models = [root / folder / m for m in config.models if (root / folder / m).is_dir()]
        written += write_report(models, out / folder)
    if config.seeds:
        written += write_seeds([root / config.statistics_folder / m for m in config.seeds], out / "seeds")
    if config.comparison is not None:
        names = (config.comparison.baseline, *config.comparison.runs)
        folders = [root / config.statistics_folder / m for m in names]
        calibrations = [root / config.calibration.folder / m / CALIBRATION_FILE for m in names]
        written += write_comparison(
            folders[0], folders[1:], out / "comparison", Settings(cluster=AUTO), metrics,
            baseline_calibration=calibrations[0], run_calibrations=calibrations[1:],
        )
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phdnet measure", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/measure/v3.yaml")
    parser.add_argument("--list", action="store_true", help="show the tasks and stop")
    parser.add_argument("--tables", action="store_true", help="only write the tables; every task must be finished")
    parser.add_argument("--hours", type=float, default=None, help="start no new task after this many hours")
    parser.add_argument("--stages", nargs="+", default=None, help="only these stages (calibration always runs)")
    parser.add_argument("--models", nargs="+", default=None, help="only these models")
    parser.add_argument("--max-frames", type=int, default=None, help="trial run; give another output=<folder>")
    parser.add_argument("overrides", nargs="*", help="a.b.c=value, e.g. predict.num_workers=6")
    args = parser.parse_intermixed_args(argv)
    for option in ("stages", "models"):  # `--stages ffpp a.b=1`: argparse hands the override to --stages
        values = getattr(args, option)
        if values is not None:
            args.overrides += [v for v in values if "=" in v]
            setattr(args, option, [v for v in values if "=" not in v])
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    paths = ProjectPaths.from_env()
    try:
        config = validate_config(MeasureConfig, load_config(args.config, args.overrides))
        metrics = validate_config(MetricsConfig, load_config(DEFAULT_CONFIG))
        tasks = plan(config, paths, max_frames=args.max_frames)
        for chosen, known, what in ((args.stages, config.stages, "stage"), (args.models, config.models, "model")):
            if set(chosen or ()) - set(known):
                raise ConfigError(f"unknown {what}: {sorted(set(chosen) - set(known))}; available: {', '.join(known)}")
        chosen_tasks = [
            t for t in tasks
            if (args.stages is None or t.fits_calibration or t.stage in args.stages)
            and (args.models is None or t.model in args.models)
        ]
        if args.list:
            for task in chosen_tasks:
                sys.stdout.write(f"{'done   ' if task.scored else 'pending'}  {task.label}\n")
            sys.stdout.write(f"{sum(t.scored for t in chosen_tasks)} of {len(chosen_tasks)} scored\n")
            return 0
        if args.tables:
            sys.stdout.write("".join(f"{p}\n" for p in write_tables(config, metrics, paths)))
            return 0
        # A missing checkpoint should show now, not in the middle of the night.
        for model in dict.fromkeys(t.model for t in chosen_tasks):
            for file in _scorer_files(config, model, paths):
                if not file.is_file():
                    raise FileNotFoundError(f"{model}: {file} does not exist")
    except (ConfigError, FileNotFoundError, KeyError, ValueError) as exc:
        sys.stderr.write(f"measure: {exc}\n")
        return 1
    left, failures = run_queue(chosen_tasks, lambda task: run_task(task, metrics, paths), hours=args.hours)
    for task, reason in failures:
        sys.stderr.write(f"failed: {task.label}: {reason}\n")
    sys.stdout.write(
        f"{len(chosen_tasks) - len(left) - len(failures)} of {len(chosen_tasks)} tasks finished, "
        f"{len(failures)} failed, {len(left)} left\n"
    )
    return 1 if failures else 0


def _scorer_files(config: MeasureConfig, model: str, paths: ProjectPaths) -> list[Path]:
    scorer = config.models[model].scorer
    return [resolve_path(scorer[key], paths) for key in ("checkpoint", "mask") if key in scorer]


if __name__ == "__main__":
    sys.exit(main())
