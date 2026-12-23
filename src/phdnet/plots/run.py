"""``phdnet plot``: draw the figures a YAML lists, as vector PDF and 300 dpi PNG."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

from phdnet.config import ConfigError, StrictModel, load_config, validate_config
from phdnet.plots import calibration, pareto, robustness, roc, training, tsne  # noqa: F401  (register)
from phdnet.plots.base import FIGURES, FigureSpec
from phdnet.plots.style import RC, FigureError, Styles, save


class PlotConfig(StrictModel):
    output: str
    models: tuple[str, ...]  # position decides the colour and marker of a model in every figure
    figures: tuple[dict, ...]


def parse_figures(config: PlotConfig) -> list[FigureSpec]:
    specs = []
    for entry in config.figures:
        if "kind" not in entry:
            raise ConfigError(f"every figure needs a 'kind'; available: {', '.join(FIGURES.names())}")
        specs.append(validate_config(FIGURES.get(entry["kind"]), entry))
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ConfigError(f"figure names must be unique, got {names}")
    return specs


def plot(config: PlotConfig) -> list[Path]:
    styles = Styles(config.models)
    written: list[Path] = []
    with matplotlib.rc_context(RC):
        for spec in parse_figures(config):
            written += save(spec.draw(styles), config.output, spec.name)
    return written


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phdnet plot", description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("overrides", nargs="*", help="a.b.c=value")
    args = parser.parse_args(argv)
    try:
        written = plot(validate_config(PlotConfig, load_config(args.config, args.overrides)))
    except (ConfigError, FigureError, FileNotFoundError, KeyError) as exc:
        sys.stderr.write(f"plot: {exc}\n")
        return 1
    sys.stdout.write("".join(f"{p}\n" for p in written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
