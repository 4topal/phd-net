from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import yaml

from phdnet.config.load import load_config
from phdnet.paths import ProjectPaths

# subcommand -> phase that implements it
_FUTURE = {
    "predict": "P4",
    "metrics": "P4",
    "report": "P4",
    "xai": "P5",
    "profile": "P5",
    "train": "P6",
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

    for name, phase in _FUTURE.items():
        stub = sub.add_parser(name, help=f"not implemented yet (phase {phase})")
        stub.add_argument("args", nargs=argparse.REMAINDER)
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


def main(argv: Sequence[str] | None = None) -> int:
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
    sys.stderr.write(f"{args.command}: not implemented yet (phase {_FUTURE[args.command]})\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
