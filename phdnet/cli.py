from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

import yaml

from phdnet.config.load import load_config
from phdnet.paths import ProjectPaths

# subcommand -> phase that implements it
_FUTURE = {
    "extract": "P2",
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
    sys.stderr.write(f"{args.command}: not implemented yet (phase {_FUTURE[args.command]})\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
