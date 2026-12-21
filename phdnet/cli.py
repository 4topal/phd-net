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
    "build-manifest": "P1",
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

    for name, phase in _FUTURE.items():
        stub = sub.add_parser(name, help=f"not implemented yet (phase {phase})")
        stub.add_argument("args", nargs=argparse.REMAINDER)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "config":
        resolved = load_config(args.config, args.overrides)
        sys.stdout.write(yaml.safe_dump(resolved, sort_keys=True))
        return 0
    if args.command == "paths":
        sys.stdout.write(yaml.safe_dump(ProjectPaths.from_env().to_dict(), sort_keys=True))
        return 0
    sys.stderr.write(f"{args.command}: not implemented yet (phase {_FUTURE[args.command]})\n")
    return 2


if __name__ == "__main__":
    sys.exit(main())
