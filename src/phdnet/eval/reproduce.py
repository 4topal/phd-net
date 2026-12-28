"""``phdnet reproduce``: measure the published seed-42 model and check it against configs/seed42.

    .\\run.ps1 -Gpu src/phdnet/cli.py reproduce                  every benchmark whose data is present
    .\\run.ps1 src/phdnet/cli.py reproduce --list                what can run and what is missing
    .\\run.ps1 src/phdnet/cli.py reproduce --compare-only        compare results that are already there

The measurement is the ``measure`` queue (resumable, finished runs are reused). The result is written to
<output>/comparison.json and .md. Exit code 0: at least one benchmark was measured and all of them match.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import statistics
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from phdnet.config import ConfigError, load_config, validate_config
from phdnet.data.catalog import Catalog, CatalogError
from phdnet.data.sources import SOURCES
from phdnet.data.sources.extractor import ExtractorSource
from phdnet.eval.evaluate import DEFAULT_CONFIG, METRICS_FILE, MetricsConfig
from phdnet.eval.jsonio import read_json, write_json
from phdnet.eval.measure import CALIBRATION_FILE, MeasureConfig, Task, plan, run_queue, run_task
from phdnet.eval.scorer import resolve_device, resolve_path
from phdnet.paths import ProjectPaths
from phdnet.utils.hashing import sha256_file

LOG = logging.getLogger(__name__)

DEFAULT_MEASURE = "configs/measure/seed42.yaml"
MODEL = "00_full_seed42"
REFERENCE = Path("configs") / "seed42"
EXPECTED_FILE = "expected.json"
TOLERANCE = 0.001  # absolute difference of the headline number

OK, DIFFERENT, FAILED, SKIPPED = "OK", "DIFFERENT", "FAILED", "skipped"
VIDEO_AUC = "video AUC"
METHOD_AUC = "video AUC, mean over methods"
REAL_FPR = "false positive rate at 0.5 (reals only)"

_CLI = ".\\run.ps1 src/phdnet/cli.py"
_CLI_GPU = ".\\run.ps1 -Gpu src/phdnet/cli.py"
_EXTRACT_CONFIG = "configs/extract/retinaface_32f.yaml"
_MANIFEST_SOURCES = {"wilddeepfake_16f": "wilddeepfake"}  # manifests not named like their source
_SOURCE_ROOTS = {"faceshifter": "ffpp", "dfd": "ffpp", "dfd_maskguided": "ffpp", "ffiw10k": "ffiw", "dfdcp": "dfdc"}


@dataclass(frozen=True)
class Row:
    benchmark: str
    metric: str
    expected: float | None
    measured: float | None
    difference: float | None
    verdict: str
    note: str = ""


def summarize(metrics: dict[str, Any]) -> dict[str, Any]:
    """The numbers of one metrics.json that are kept as reference. The headline follows the reports:
    video AUC with mean aggregation, on DF40 averaged over the methods, on the real-only control the FPR."""
    video = metrics["video"]["mean"]
    if metrics.get("real_on_real"):
        metric, value = REAL_FPR, metrics["real_on_real"]["fpr_at_0.50"]
    elif metrics["benchmark"] == "df40":
        methods = [entry["video"]["mean"]["auc"] for entry in metrics["per_manipulation"].values()]
        metric, value = METHOD_AUC, statistics.fmean(methods)
    else:
        metric, value = VIDEO_AUC, video["auc"]
    dice = ((metrics.get("pixel") or {}).get("tampered_only") or {}).get("dice_at_0.50")
    return {
        "metric": metric,
        "value": value,
        "video_auc": video.get("auc"),
        "frame_auc": metrics["frame"].get("auc"),
        "video_eer": video.get("eer"),
        "pixel_dice": dice,
        "num_frames": metrics["num_frames"],
        "num_videos": metrics["num_videos"],
        "frames_sha256": metrics["frames_sha256"],
    }


def judge(name: str, expected: dict[str, Any], measured: dict[str, Any] | None, failure: str | None = None) -> Row:
    """Verdict of one benchmark. ``measured`` is a ``summarize`` result, None if there is none."""
    metric, reference = expected["metric"], expected["value"]
    if failure is not None:
        return Row(name, metric, reference, None, None, FAILED, failure)
    if measured is None:
        return Row(name, metric, reference, None, None, SKIPPED)
    value = measured["value"]
    difference = None if value is None else value - reference
    counts = ("num_frames", "num_videos")
    same_counts = all(measured[key] == expected[key] for key in counts)
    note = ""
    if not same_counts:
        note = (f"frame list differs: {measured['num_frames']} frames / {measured['num_videos']} videos, expected "
                f"{expected['num_frames']} / {expected['num_videos']}: your face crops differ from ours")
    elif measured["frames_sha256"] != expected["frames_sha256"]:
        note = "same counts, but the frame list differs (frames_sha256): your face crops differ from ours"
    matches = difference is not None and abs(difference) <= TOLERANCE and same_counts
    return Row(name, metric, reference, value, difference, OK if matches else DIFFERENT, note)


def exit_code(rows: Sequence[Row]) -> int:
    verdicts = {row.verdict for row in rows}
    return 0 if OK in verdicts and not verdicts & {DIFFERENT, FAILED} else 1


def markdown(rows: Sequence[Row]) -> str:
    def number(value: float | None, sign: str = "") -> str:
        return "-" if value is None else f"{value:{sign}.4f}"

    lines = ["| benchmark | metric | expected | measured | difference | verdict |", "|---|---|---|---|---|---|"]
    lines += [
        f"| {r.benchmark} | {r.metric} | {number(r.expected)} | {number(r.measured)} | "
        f"{number(r.difference, '+')} | {r.verdict} |"
        for r in rows
    ]
    notes = [f"- {r.benchmark}: {r.note}" for r in rows if r.note]
    return "\n".join(lines + ([""] + notes if notes else [])) + "\n"


# --- what can run ----------------------------------------------------------------------------


def _location(source: str, paths: ProjectPaths) -> str:
    """Where the raw dataset of a source belongs, as seen from the host where possible."""
    key = _SOURCE_ROOTS.get(source, source)
    root = getattr(paths, key)
    if root.is_relative_to(paths.datasets):
        return f"datasets/{root.relative_to(paths.datasets).as_posix()}/"
    if root.as_posix() in ("/datasets_ffpp", "/datasets_celebdf"):  # mounted by run.ps1
        return f"the folder named by PHD_NET_{key.upper()}"
    return str(root)


def _first_record(manifest: Path) -> dict[str, Any] | None:
    """First record of a manifest without reading the whole file (they reach 140 MB)."""
    marker = '"records": ['
    head = ""
    with open(manifest, "r", encoding="utf-8") as handle:
        while chunk := handle.read(1 << 16):
            head += chunk
            start = head.find(marker)
            if start >= 0:
                try:
                    return json.JSONDecoder().raw_decode(head, start + len(marker))[0]
                except ValueError:
                    continue  # the record is cut off by the chunk, read on
    return None


def manifest_problem(manifest: str, paths: ProjectPaths) -> str | None:
    """None if the manifest and (checked on its first record) its files are there, else what to do."""
    source = _MANIFEST_SOURCES.get(manifest, manifest)
    converter = SOURCES.get(source)
    build = f"{_CLI} build-manifest --source {source}"
    extract = f"{_CLI_GPU} extract --config {_EXTRACT_CONFIG} --dataset {source} ; {build}"
    extracted = issubclass(converter, ExtractorSource)
    file = paths.manifests / f"{manifest}.json"
    if not file.is_file():
        if converter.unavailable_reason(paths) is None:
            return f"manifest {manifest}.json is not built; run: {build}"
        if extracted:
            return (f"face crops of {source} are not extracted; put the dataset in {_location(source, paths)} "
                    f"and run: {extract}")
        return f"dataset {source} not found; put it in {_location(source, paths)} and run: {build}"
    record = _first_record(file)
    if record is None:
        return f"manifest {manifest}.json has no records; run: {build}"
    if (getattr(paths, record["face_root"]) / record["face_path"]).is_file():
        return None
    if extracted:
        return f"face crops of {source} are missing (e.g. {record['face_path']}); run: {extract}"
    return (f"files of {source} are missing (e.g. {record['face_path']}); put the dataset in "
            f"{_location(source, paths)} and run: {build}")


def missing_data(task: Task, paths: ProjectPaths) -> str | None:
    catalog = Catalog.from_yaml(resolve_path(task.config.catalog_file, paths), paths)
    for part in catalog.entry(task.name).parts:
        problem = manifest_problem(part.manifest, paths)
        if problem is not None:
            return problem
    return None


# --- reference and results -------------------------------------------------------------------


def _metrics_file(task: Task, root: Path, results: Path) -> Path:
    return results / task.folder.relative_to(root) / METRICS_FILE


def write_reference(tasks: Sequence[Task], root: Path, results: Path, checkpoint: str, paths: ProjectPaths) -> Path:
    """configs/seed42 from a finished measurement folder (developer step, not part of a reproduction)."""
    weight_sha = sha256_file(resolve_path(checkpoint, paths))
    benchmarks = {}
    for task in tasks:
        if task.fits_calibration:
            continue
        metrics = read_json(_metrics_file(task, root, results))
        if metrics["checkpoint_sha256"] != weight_sha or metrics["selection"]["max_frames"] is not None:
            raise ConfigError(f"{task.name}: not a full measurement of {checkpoint}")
        benchmarks[task.name] = summarize(metrics)
    target = paths.project / REFERENCE
    calibration = next(task.calibration for task in tasks if task.fits_calibration)
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(results / calibration.relative_to(root), target / CALIBRATION_FILE)
    return write_json(
        target / EXPECTED_FILE,
        {"model": MODEL, "checkpoint": {"path": checkpoint, "sha256": weight_sha}, "benchmarks": benchmarks},
    )


def check_weight(checkpoint: str, expected: dict[str, Any], paths: ProjectPaths) -> None:
    file = resolve_path(checkpoint, paths)
    if not file.is_file():
        raise FileNotFoundError(f"model weight not found: {file}")
    found, wanted = sha256_file(file), expected["checkpoint"]["sha256"]
    if found != wanted:
        raise ConfigError(f"{checkpoint} is not the published weight: sha256 {found}, expected {wanted}")


def collect(
    tasks: Sequence[Task], root: Path, results: Path, expected: dict[str, Any], failures: dict[str, str]
) -> list[Row]:
    rows = []
    for task in tasks:
        reference = expected["benchmarks"].get(task.name)
        if task.fits_calibration or reference is None:
            continue
        failure, measured = failures.get(task.name), None
        file = _metrics_file(task, root, results)
        if failure is None and file.is_file():
            metrics = read_json(file)
            if metrics["checkpoint_sha256"] == expected["checkpoint"]["sha256"]:
                measured = summarize(metrics)
            else:
                failure = "the results there were made with another checkpoint"
        rows.append(judge(task.name, reference, measured, failure))
    return rows


def run(tasks: Sequence[Task], problems: dict[str, str], paths: ProjectPaths) -> dict[str, str]:
    """Measure every task whose data is there; return benchmark -> reason for those that failed."""
    runnable = [t for t in tasks if not t.fits_calibration and t.name not in problems]
    if not runnable:
        return {}
    calibration = next(t for t in tasks if t.fits_calibration)
    if calibration.name not in problems:
        runnable.insert(0, calibration)
    elif not calibration.calibration.is_file():
        # Video AUC does not depend on the calibration, so other datasets are measurable without FF++.
        calibration.calibration.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(paths.project / REFERENCE / CALIBRATION_FILE, calibration.calibration)
        sys.stdout.write(f"no FF++ val data: using the published thresholds ({(REFERENCE / CALIBRATION_FILE).as_posix()})\n")
    for task in runnable:
        if not task.scored:
            resolve_device(task.config.device)  # a missing GPU should show now, not as one failure per benchmark
            break
    metrics = validate_config(MetricsConfig, load_config(DEFAULT_CONFIG))
    left, failures = run_queue(runnable, lambda task: run_task(task, metrics, paths))
    failed = {task.name: reason for task, reason in failures}
    failed.update({task.name: "not run: stopped after repeated failures" for task in left})
    return failed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phdnet reproduce", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_MEASURE)
    parser.add_argument("--benchmarks", nargs="+", default=None, help="only these benchmarks (names: --list)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="show what can run and what is missing, then stop")
    mode.add_argument("--compare-only", nargs="?", const="", default=None, metavar="FOLDER",
                      help="measure nothing; compare the results in FOLDER (default: the output folder)")
    mode.add_argument("--write-reference", metavar="FOLDER", help="developers: rewrite configs/seed42 from FOLDER")
    parser.add_argument("--max-frames", type=int, default=None, help="trial run; give another output=<folder>")
    parser.add_argument("overrides", nargs="*", help="a.b.c=value, e.g. predict.num_workers=6")
    args = parser.parse_intermixed_args(argv)
    # `--benchmarks ffpp_c23 a.b=1`: argparse hands the override to --benchmarks
    if args.benchmarks is not None:
        args.overrides += [v for v in args.benchmarks if "=" in v]
        args.benchmarks = [v for v in args.benchmarks if "=" not in v]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    paths = ProjectPaths.from_env()
    try:
        if args.max_frames is not None and not any(o.startswith("output=") for o in args.overrides):
            raise ConfigError("--max-frames is a trial run: give another output=<folder>")
        config = validate_config(MeasureConfig, load_config(resolve_path(args.config, paths), args.overrides))
        tasks = plan(config, paths, max_frames=args.max_frames)
        root = resolve_path(config.output, paths)
        checkpoint = config.models[MODEL].scorer["checkpoint"]
        if args.write_reference is not None:
            written = write_reference(tasks, root, resolve_path(args.write_reference, paths), checkpoint, paths)
            sys.stdout.write(f"reference -> {written}\n")
            return 0
        expected = read_json(paths.project / REFERENCE / EXPECTED_FILE)
        check_weight(checkpoint, expected, paths)
        names = [t.name for t in tasks if not t.fits_calibration]
        unknown = sorted(set(args.benchmarks or ()) - set(names))
        if unknown:
            raise ConfigError(f"unknown benchmarks: {unknown}; available: {', '.join(names)}")
        tasks = [t for t in tasks if t.fits_calibration or args.benchmarks is None or t.name in args.benchmarks]

        failures: dict[str, str] = {}
        results = root
        if args.compare_only is not None:
            if args.compare_only:
                results = resolve_path(args.compare_only, paths)
                if not results.is_dir():
                    raise FileNotFoundError(f"no such results folder: {results}")
        else:
            problems = {t.name: problem for t in tasks if (problem := missing_data(t, paths)) is not None}
            for task in tasks:
                if not task.fits_calibration and task.name in problems:
                    sys.stdout.write(f"missing  {task.name}: {problems[task.name]}\n")
            if args.list:
                for task in tasks:
                    if not task.fits_calibration and task.name not in problems:
                        value = expected["benchmarks"][task.name]
                        state = "done   " if task.scored else "ready  "
                        sys.stdout.write(f"{state}  {task.name}: expected {value['metric']} {value['value']:.4f}\n")
                return 0
            failures = run(tasks, problems, paths)
        rows = collect(tasks, root, results, expected, failures)
    except (CatalogError, ConfigError, FileNotFoundError, KeyError, ValueError) as exc:
        sys.stderr.write(f"reproduce: {exc}\n")
        return 1
    table = markdown(rows)
    write_json(root / "comparison.json", {
        "checkpoint_sha256": expected["checkpoint"]["sha256"],
        "tolerance": TOLERANCE,
        "results": results.relative_to(paths.project).as_posix() if results.is_relative_to(paths.project) else str(results),
        "rows": [asdict(row) for row in rows],
    })
    (root / "comparison.md").write_text(table, encoding="utf-8")
    counts = {v: sum(r.verdict == v for r in rows) for v in (OK, DIFFERENT, FAILED, SKIPPED)}
    sys.stdout.write(f"\n{table}\n{', '.join(f'{n} {v}' for v, n in counts.items())} -> {root / 'comparison.md'}\n")
    return exit_code(rows)


if __name__ == "__main__":
    sys.exit(main())
