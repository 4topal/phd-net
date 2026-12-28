from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence

import yaml

from phdnet.config.load import load_config
from phdnet.paths import ProjectPaths

# subcommand -> module whose main(argv) parses the rest of the command line itself
_DELEGATED = {
    "metrics": ("phdnet.eval.evaluate", "compute metrics from prediction files"),
    "calibrate": ("phdnet.eval.calibrate", "temperatures and thresholds from validation predictions"),
    "measure": ("phdnet.eval.measure", "predict, calibrate and compute metrics for many models (resumable)"),
    "reproduce": ("phdnet.eval.reproduce", "measure the published seed-42 model and check it against the expected results"),
    "report": ("phdnet.eval.report", "turn metric files into tables"),
    "compare": ("phdnet.stats.compare", "test runs against a baseline on the same videos"),
    "seeds": ("phdnet.stats.seeds", "mean and interval of metrics over training seeds"),
    "plot": ("phdnet.plots.run", "draw the protocol figures"),
    "profile": ("phdnet.profiling.run", "parameters, MACs/FLOPs and latency of a model"),
    "xai": ("phdnet.xai.run", "explainability analyses"),
    "train": ("phdnet.training.run", "train one of the 20 reported models"),
    "analyze": ("phdnet.demo.analyze", "decision, frame scores and mask overlays for one video or image"),
    "demo": ("phdnet.demo.server", "local web page for the same analysis"),
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="phdnet")
    sub = parser.add_subparsers(dest="command", required=True)

    config = sub.add_parser("config", help="inspect configs")
    config_sub = config.add_subparsers(dest="config_command", required=True)
    show = config_sub.add_parser("show", help="print the resolved config as YAML")
    show.add_argument("--config", required=True)
    show.add_argument("overrides", nargs="*", help="a.b.c=value")

    sub.add_parser("paths", help="print resolved project paths")

    build = sub.add_parser("build-manifest", help="convert source datasets into manifest v2 files")
    build.add_argument("--source", action="append", default=[], help="source name (repeatable)")
    build.add_argument("--all", action="store_true", help="every registered source whose input exists")
    build.add_argument("overrides", nargs="*", help="<source>.<param>=<value>, e.g. wilddeepfake.frames_per_sequence=16")

    extract = sub.add_parser("extract", help="extract aligned face crops and the extractor manifest from raw videos")
    extract.add_argument("--config", required=True)
    extract.add_argument("--dataset", action="append", default=[], required=True, help="dataset name (repeatable)")
    extract.add_argument("--output-root", default=None, help="where faces/masks/manifests go (default: paths.processed)")
    extract.add_argument("overrides", nargs="*", help="a.b.c=value")

    predict = sub.add_parser("predict", help="score catalog selections and write prediction files")
    predict.add_argument("--config", required=True)
    predict.add_argument("overrides", nargs="*", help="a.b.c=value, e.g. scorer.checkpoint=... output=...")

    blind = sub.add_parser("blind-mask", help="mean training mask of the Blind_Center_Mask baseline")
    blind.add_argument("--config", default="configs/eval/blind_mask.yaml")
    blind.add_argument("--out", default=None, help="output .npy (same as output=...)")
    blind.add_argument("overrides", nargs="*", help="a.b.c=value")

    for name, (_, description) in _DELEGATED.items():
        sub.add_parser(name, help=description)  # listed in --help; main() forwards before parsing

    return parser


def _build_manifest(args: argparse.Namespace) -> int:
    from phdnet.config.schema import ConfigError
    from phdnet.data.sources import SOURCES
    from phdnet.data.sources.base import SourceError
    from phdnet.data.sources.build import build_manifests, parse_overrides

    if not args.source and not args.all:
        sys.stderr.write("build-manifest: give --source NAME (repeatable) or --all\n")
        return 2
    try:
        overrides = parse_overrides(args.overrides)
        names = list(dict.fromkeys(SOURCES.names() if args.all else args.source))
        stray = sorted(set(overrides) - set(names))
        if stray:
            raise SourceError(f"overrides given for sources that are not being built: {stray}")
        results = build_manifests(names, ProjectPaths.from_env(), overrides, skip_unavailable=args.all)
    except (SourceError, ConfigError, KeyError) as exc:
        sys.stderr.write(f"build-manifest: {exc}\n")
        return 1
    for result in results:
        if result.skipped_reason is not None:
            sys.stdout.write(f"{result.source}: skipped ({result.skipped_reason})\n")
        else:
            sys.stdout.write(f"{result.source}: {result.num_records} records ({result.num_real} real, {result.num_fake} fake) -> {result.manifest}\n")
    return 0


def _extract(args: argparse.Namespace) -> int:
    import dataclasses
    from pathlib import Path

    from phdnet.config.schema import ConfigError, validate_config
    from phdnet.extract.config import ExtractConfig
    from phdnet.extract.detect import build_detector
    from phdnet.extract.jobs import JOB_SOURCES
    from phdnet.extract.run import extract_dataset

    paths = ProjectPaths.from_env()
    if args.output_root is not None:
        paths = dataclasses.replace(paths, processed=Path(args.output_root).expanduser().resolve())
    try:
        config = validate_config(ExtractConfig, load_config(args.config, args.overrides))
        unknown = [name for name in args.dataset if name not in JOB_SOURCES]
        if unknown:
            raise KeyError(f"unknown dataset {unknown}; available: {', '.join(JOB_SOURCES.names())}")
        detector = build_detector(config, paths)
        for name in dict.fromkeys(args.dataset):
            result = extract_dataset(name, config, paths, detector)
            sys.stdout.write(f"{name}: {result.entry_count} entries -> {result.manifest_path}\n")
    except (ConfigError, KeyError, FileNotFoundError) as exc:
        sys.stderr.write(f"extract: {exc}\n")
        return 1
    return 0


def _predict(args: argparse.Namespace) -> int:
    import logging

    from phdnet.config.schema import ConfigError, validate_config
    from phdnet.data.catalog import CatalogError
    from phdnet.data.schema import ManifestError
    from phdnet.eval.perturb import PerturbationError
    from phdnet.eval.predict import PredictConfig, PredictError, predict

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = validate_config(PredictConfig, load_config(args.config, args.overrides))
        folder = predict(config, ProjectPaths.from_env())
    except (ConfigError, CatalogError, ManifestError, PredictError, PerturbationError, KeyError, FileNotFoundError) as exc:
        sys.stderr.write(f"predict: {exc}\n")
        return 1
    sys.stdout.write(f"predictions in {folder}\n")
    return 0


def _blind_mask(args: argparse.Namespace) -> int:
    from phdnet.config.schema import ConfigError, validate_config
    from phdnet.data.catalog import CatalogError
    from phdnet.eval.blind_mask import BlindMaskConfig, build_blind_mask

    overrides = list(args.overrides)
    try:
        data = load_config(args.config, overrides)
        if args.out is not None:
            data["output"] = args.out
        out = build_blind_mask(validate_config(BlindMaskConfig, data), ProjectPaths.from_env())
    except (ConfigError, CatalogError, ValueError, FileNotFoundError) as exc:
        sys.stderr.write(f"blind-mask: {exc}\n")
        return 1
    sys.stdout.write(f"blind mask -> {out}\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in _DELEGATED:
        # argparse cannot forward leading options to another parser, so these bypass it.
        return importlib.import_module(_DELEGATED[argv[0]][0]).main(argv[1:])
    args = _build_parser().parse_args(argv)
    if args.command == "config":
        resolved = load_config(args.config, args.overrides)
        sys.stdout.write(yaml.safe_dump(resolved, sort_keys=True))
        return 0
    if args.command == "paths":
        sys.stdout.write(yaml.safe_dump(ProjectPaths.from_env().to_dict(), sort_keys=True))
        return 0
    if args.command == "build-manifest":
        return _build_manifest(args)
    if args.command == "extract":
        return _extract(args)
    if args.command == "predict":
        return _predict(args)
    if args.command == "blind-mask":
        return _blind_mask(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    sys.exit(main())
