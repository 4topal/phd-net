"""The report step: metrics.json files of one or several runs -> CSV, Markdown and LaTeX tables."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from phdnet.eval.evaluate import METRICS_FILE

MISSING = "–"
BASELINE_SCORER = "constant_mask"
BASELINE_NAME = "Blind_Center_Mask"
_AGGREGATOR_ORDER = ("mean", "median", "max")


class ReportError(ValueError):
    """The requested report cannot be built."""


@dataclass(frozen=True)
class Result:
    run: str
    data: dict[str, Any]

    @property
    def benchmark(self) -> str:
        return self.data["benchmark"]

    @property
    def perturbed(self) -> bool:
        return (self.data.get("perturbation") or {}).get("kind", "none") != "none"

    @property
    def baseline(self) -> bool:
        return self.data.get("scorer") == BASELINE_SCORER


@dataclass(frozen=True)
class Table:
    name: str
    title: str
    columns: tuple[str, ...]
    rows: list[list[Any]]


def _get(data: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def _minus(a: Any, b: Any) -> float | None:
    return None if a is None or b is None else a - b


def _over(a: Any, b: Any) -> float | None:
    return None if a is None or not b else a / b


def _aggregators(results: list[Result]) -> list[str]:
    found = {name for r in results for name in r.data.get("video", {})}
    return [n for n in _AGGREGATOR_ORDER if n in found] + sorted(found - set(_AGGREGATOR_ORDER))


def _status(result: Result) -> str:
    return _get(result.data, "calibration", "status") or MISSING


def primary(results: list[Result]) -> list[Result]:
    """Clean results for the headline tables: of several subsets of one benchmark, the one with most frames.

    Smaller clean subsets exist as references of robustness sweeps and are not reported twice.
    """
    best: dict[tuple[Any, ...], Result] = {}
    for r in results:
        if r.perturbed:
            continue
        filters = json.dumps(_get(r.data, "selection", "filters") or {}, sort_keys=True)
        key = (r.run, r.benchmark, r.data.get("scorer"), r.data.get("checkpoint_sha256"), filters)
        if key not in best or r.data.get("num_frames", 0) > best[key].data.get("num_frames", 0):
            best[key] = r
    return list(best.values())


def main_table(results: list[Result]) -> Table:
    rows_of = [r for r in primary(results) if not r.baseline]
    aggregators = _aggregators(rows_of)
    columns = ["run", "benchmark", "calibration", "frames", "videos", "frame AUC", "frame EER", "frame AP"]
    for name in aggregators:
        columns += [f"video AUC ({name})", f"video EER ({name})", f"video AP ({name})"]
    columns += ["video bal. acc @val (mean)", "video TPR@FPR=1% (mean)", "ECE", "ECE calibrated"]
    rows = []
    for r in rows_of:
        d = r.data
        row = [r.run, r.benchmark, _status(r), d.get("num_frames"), d.get("num_videos")]
        row += [_get(d, "frame", k) for k in ("auc", "eer", "ap")]
        for name in aggregators:
            row += [_get(d, "video", name, k) for k in ("auc", "eer", "ap")]
        row += [
            _get(d, "video", "mean", "at_val_thresh", "balanced_acc"),
            _get(d, "video", "mean", "tpr_at_fpr", "tpr_at_fpr_1e-2"),
            _get(d, "frame", "calibration", "ece"),
            _get(d, "frame", "calibration", "calibrated_ece"),
        ]
        rows.append(row)
    return Table("benchmarks", "Detection per benchmark", tuple(columns), rows)


def manipulation_table(results: list[Result]) -> Table:
    rows_of = [r for r in primary(results) if not r.baseline]
    aggregators = _aggregators(rows_of)
    columns = ["run", "benchmark", "manipulation", "fake frames", "real frames", "frame AUC", "frame EER", "frame AP"]
    columns += [f"video AUC ({name})" for name in aggregators] + ["HER Cohen's d"]
    rows = []
    for r in rows_of:
        for name, entry in r.data.get("per_manipulation", {}).items():
            row = [r.run, r.benchmark, name, entry.get("n_fake_frames"), entry.get("n_real_frames")]
            row += [_get(entry, "frame", k) for k in ("auc", "eer", "ap")]
            row += [_get(entry, "video", n, "auc") for n in aggregators]
            row.append(_get(entry, "her", "cohens_d"))
            rows.append(row)
        for name, entry in r.data.get("categories", {}).items():
            row = [r.run, r.benchmark, f"category {name}", None, None]
            row += [_get(entry, "frame", k) for k in ("auc", "eer", "ap")]
            row += [_get(entry, "video", n, "auc") for n in aggregators]
            row.append(None)
            rows.append(row)
    return Table("manipulations", "Detection per manipulation", tuple(columns), rows)


_PIXEL_COLUMNS = (
    ("Dice", "dice_at_0.50"),
    ("IoU", "iou_at_0.50"),
    ("Best-F1", "best_f1"),
    ("pixel AUC", "pixel_auc"),
    ("PBCA", "pbca_at_0.50"),
    ("boundary F1", "boundary_f1_at_0.50"),
)


def localization_table(results: list[Result]) -> Table:
    columns = ("method", "benchmark", "manipulation", "tampered frames", *(c for c, _ in _PIXEL_COLUMNS), "real-mask FP rate")
    rows = []
    for r in primary(results):
        if not r.data.get("pixel"):
            continue
        method = BASELINE_NAME if r.baseline else r.run
        pixel = r.data["pixel"]

        def row(name: str, tampered: dict[str, Any], count: Any, false_positives: Any) -> list[Any]:
            return [method, r.benchmark, name, count, *(tampered.get(k) for _, k in _PIXEL_COLUMNS), false_positives]

        rows.append(
            row("all", pixel["tampered_only"], pixel.get("n_tampered"),
                _get(pixel, "authentic_only", "real_mask_fp_pixel_rate"))
        )
        for name, entry in r.data.get("per_manipulation", {}).items():
            tampered = _get(entry, "pixel", "tampered_only")
            if tampered and _get(entry, "pixel", "n_tampered"):
                rows.append(row(name, tampered, entry["pixel"]["n_tampered"], None))
        for key, label in (("avg_3_clean", "Avg-3 (clean)"), ("avg_4_all", "Avg-4 (all)")):
            average = _get(r.data, "ffpp_pixel", key)
            if average:
                rows.append(row(label, average, None, None))
    # The same baseline may sit in several run folders; identical rows say nothing twice.
    unique = list({json.dumps(row): row for row in rows}.values())
    return Table("localization", "Localization", tuple(columns), unique)


def cross_compression_table(results: list[Result]) -> Table:
    columns = (
        "run", "benchmark", "frame AUC c23", "frame AUC c40", "delta", "rAUC",
        "video AUC c23", "video AUC c40", "video delta", "video rAUC",
    )
    clean = {(r.run, r.benchmark): r.data for r in primary(results) if not r.baseline}
    rows = []
    for (run, benchmark), high in clean.items():
        if not benchmark.endswith("_c23"):
            continue
        base = benchmark.removesuffix("_c23")
        low = clean.get((run, f"{base}_c40"))
        if low is None:
            continue
        row: list[Any] = [run, base]
        for path in (("frame", "auc"), ("video", "mean", "auc")):
            a, b = _get(high, *path), _get(low, *path)
            row += [a, b, _minus(b, a), _over(b, a)]
        rows.append(row)
    return Table("cross_compression", "Cross-compression c23 -> c40", columns, rows)


def _level(perturbation: dict[str, Any]) -> str:
    return ", ".join(f"{k}={v}" for k, v in perturbation.items() if k not in ("kind", "seed_tag")) or MISSING


def _clean_reference(result: Result, results: list[Result]) -> dict[str, Any] | None:
    """The unperturbed run of the same model on exactly the same frames, preferably from the same run folder."""
    matches = [
        r for r in results
        if not r.perturbed and r.benchmark == result.benchmark and r.baseline == result.baseline
        and r.data.get("checkpoint_sha256") == result.data.get("checkpoint_sha256")
        and r.data.get("frames_sha256") == result.data.get("frames_sha256")
    ]
    matches.sort(key=lambda r: r.run != result.run)
    return matches[0].data if matches else None


def robustness_table(results: list[Result]) -> Table:
    columns = (
        "run", "benchmark", "perturbation", "level", "frames", "frame AUC", "delta", "rAUC",
        "video AUC", "video delta", "video rAUC", "Dice", "Dice delta",
    )
    rows = []
    for r in results:
        if not r.perturbed or r.baseline:
            continue
        clean = _clean_reference(r, results)
        perturbation = r.data["perturbation"]
        row: list[Any] = [r.run, r.benchmark, perturbation["kind"], _level(perturbation), r.data.get("num_frames")]
        for path in (("frame", "auc"), ("video", "mean", "auc")):
            value, reference = _get(r.data, *path), _get(clean, *path)
            row += [value, _minus(value, reference), _over(value, reference)]
        dice = ("pixel", "tampered_only", "dice_at_0.50")
        row += [_get(r.data, *dice), _minus(_get(r.data, *dice), _get(clean, *dice))]
        rows.append(row)
    return Table("robustness", "Robustness", columns, rows)


def real_on_real_table(results: list[Result]) -> Table:
    keys = ("num_real_frames", "fpr_at_0.50", "fpr_at_val_thresh", "mean_prob", "real_mask_fp_pixel_rate")
    rows = [
        [r.run, r.benchmark, *(r.data["real_on_real"].get(k) for k in keys)]
        for r in primary(results)
        if r.data.get("real_on_real") and not r.baseline
    ]
    columns = ("run", "benchmark", "real frames", "FPR @0.5", "FPR @val", "mean probability", "real-mask FP rate")
    return Table("real_on_real", "Real-on-real control", columns, rows)


BUILDERS = (
    main_table, manipulation_table, localization_table, cross_compression_table, robustness_table, real_on_real_table,
)


def _cell(value: Any) -> str:
    if value is None:
        return MISSING
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def to_csv(table: Table) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(table.columns)
    writer.writerows([[_cell(v) for v in row] for row in table.rows])
    return buffer.getvalue()


def to_markdown(table: Table) -> str:
    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"

    body = [line([_cell(v) for v in row]) for row in table.rows]
    return "\n".join([f"## {table.title}", "", line(table.columns), line(["---"] * len(table.columns)), *body, ""])


_LATEX = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}", "<": r"\textless{}", ">": r"\textgreater{}",
    "|": r"\textbar{}", MISSING: "--",
}


def _escape(text: str) -> str:
    return "".join(_LATEX.get(c, c) for c in text)


def to_latex(table: Table) -> str:
    def line(cells: Sequence[str]) -> str:
        return " & ".join(_escape(c) for c in cells) + r" \\"

    align = "".join("r" if any(isinstance(row[i], (int, float)) for row in table.rows) else "l" for i in range(len(table.columns)))
    return "\n".join(
        [f"% {table.title}", rf"\begin{{tabular}}{{{align}}}", r"\toprule", line(table.columns), r"\midrule",
         *(line([_cell(v) for v in row]) for row in table.rows), r"\bottomrule", r"\end{tabular}", ""]
    )


FORMATS = {"csv": to_csv, "md": to_markdown, "tex": to_latex}


def collect(runs: Sequence[str | Path]) -> list[Result]:
    folders = [Path(r).resolve() for r in runs]
    names = [f.name for f in folders]
    results = []
    for folder, name in zip(folders, names):
        label = name if names.count(name) == 1 else folder.as_posix()
        files = sorted(folder.rglob(METRICS_FILE))
        if not files:
            raise ReportError(f"no {METRICS_FILE} under {folder}")
        loaded = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        several = len({d.get("checkpoint_sha256") for d in loaded} - {None}) > 1
        for data in loaded:
            sha = data.get("checkpoint_sha256")
            results.append(Result(f"{label} [{sha[:8]}]" if several and sha else label, data))
    return results


def build_tables(results: list[Result]) -> list[Table]:
    """Only tables that have rows."""
    return [table for table in (build(results) for build in BUILDERS) if table.rows]


def write_report(runs: Sequence[str | Path], out: str | Path) -> list[Path]:
    tables = build_tables(collect(runs))
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for table in tables:
        for suffix, render in FORMATS.items():
            path = target / f"{table.name}.{suffix}"
            path.write_text(render(table), encoding="utf-8", newline="\n")
            written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phdnet report", description=__doc__)
    parser.add_argument("--runs", required=True, nargs="+", help="folders searched for metrics.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        written = write_report(args.runs, args.out)
    except ReportError as exc:
        sys.stderr.write(f"report: {exc}\n")
        return 1
    sys.stdout.write("".join(f"{path}\n" for path in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
