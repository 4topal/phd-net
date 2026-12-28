"""``phdnet train``: train one of the 20 reported models.

The settings of every model are in configs/train/runs.yaml; trainer.py runs in its own process.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from phdnet.config import ConfigError, StrictModel, load_config, validate_config
from phdnet.data.splits import OFFICIAL_SPLIT_HASH, FfppSplits, SplitError, official_split_cache
from phdnet.paths import ProjectPaths

RUNS_CONFIG = Path("configs") / "train" / "runs.yaml"
TRAINER = "phdnet.training.trainer"
SPLITS_FILE = "ffpp_official_splits.json"
MANIFEST_FILE = "manifest_ffpp_v3.json"
BACKBONE_REPO = "timm/edgenext_x_small.in1k"
_BACKBONE_FILES = ("model.safetensors", "pytorch_model.bin")
_CLI = r".\run.ps1 -Gpu src/phdnet/cli.py"


class TrainError(RuntimeError):
    """Training cannot start; the message says what to do."""


class Run(StrictModel):
    seeds: tuple[int, ...]
    extra: tuple[str, ...]


class Runs(StrictModel):
    common: tuple[str, ...]
    runs: dict[str, Run]

    def jobs(self) -> list[tuple[str, int]]:
        """(run, seed) in the order of the original queue: every first seed, then the repeats."""
        first = [(name, run.seeds[0]) for name, run in self.runs.items()]
        return first + [(name, seed) for name, run in self.runs.items() for seed in run.seeds[1:]]

    def arguments(self, name: str, seed: int) -> list[str]:
        return [*self.common, *self.runs[name].extra, "--seed", str(seed)]


def load_runs(project: Path) -> Runs:
    return validate_config(Runs, load_config(project / RUNS_CONFIG))


def default_output(paths: ProjectPaths, name: str, seed: int) -> Path:
    return paths.outputs / "reproduce_train" / name / f"seed{seed}"


def resolve_output(paths: ProjectPaths, value: str) -> Path:
    """Absolute output folder; refuses the folder of the reported models."""
    path = Path(value.replace("\\", "/"))
    path = (path if path.is_absolute() else paths.project / path).resolve()
    # The checkout is usually a Windows drive, where names differ only by case are the same folder.
    parts = tuple(part.casefold() for part in path.parts)
    for outputs in (paths.outputs, paths.project / "outputs_v3"):
        protected = tuple(part.casefold() for part in (outputs / "ablations").resolve().parts)
        if parts[: len(protected)] == protected:
            raise TrainError(f"refusing to write into {path}: outputs_v3/ablations holds the reported models")
    return path


def _has_flag(arguments: Sequence[str], flag: str, shortest: str | None = None) -> bool:
    """True if ``flag`` or an argparse abbreviation of it (down to ``shortest``) is given."""
    shortest = shortest or flag
    return any(flag.startswith(token) and len(token) >= len(shortest) for token in (a.split("=")[0] for a in arguments))


def split_extra(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Own arguments, and the trainer arguments after ``--``."""
    argv = list(argv)
    if "--" not in argv:
        return argv, []
    cut = argv.index("--")
    return argv[:cut], argv[cut + 1 :]


def trainer_arguments(runs: Runs, name: str, seed: int, output: Path, extra: Sequence[str]) -> list[str]:
    if _has_flag(extra, "--output_dir", "--o") or _has_flag(extra, "--seed", "--se"):
        raise TrainError("give the output folder and the seed with --output and --seed, not after '--'")
    arguments = [*runs.arguments(name, seed), "--output_dir", output.as_posix()]
    if (output / "latest.pt").is_file() and not _has_flag(extra, "--resume", "--r"):
        arguments += ["--resume", "auto"]
    return [*arguments, *extra]


def environment(paths: ProjectPaths) -> dict[str, str]:
    """Locations the trainer reads."""
    return {
        "PHD_NET_PROCESSED_V3": str(paths.processed),
        "PHD_NET_OUTPUTS_V3": str(paths.outputs),
        "PHD_NET_DATASETS": str(paths.datasets),
        "PHD_NET_FFPP": str(paths.ffpp),
        "PHD_NET_CELEBDF": str(paths.celebdf),
    }


def _split_hash(path: Path) -> str | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))["split_hash"]
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _backbone_cached() -> bool:
    from huggingface_hub import try_to_load_from_cache

    return any(isinstance(try_to_load_from_cache(BACKBONE_REPO, name), str) for name in _BACKBONE_FILES)


def _offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").upper() in {"1", "ON", "YES", "TRUE"}


def missing_requirements(paths: ProjectPaths, extra: Sequence[str]) -> list[str]:
    """What the trainer needs and does not find, each with the way to get it."""
    if _has_flag(extra, "--smoke_test", "--sm"):  # synthetic data, random backbone
        return []
    problems = []
    processed = paths.processed
    for option in extra:
        if option.startswith("--processed_root="):
            processed = Path(option.split("=", 1)[1])
    if "--processed_root" in extra[:-1]:
        processed = Path(extra[list(extra).index("--processed_root") + 1])
    if not (processed / MANIFEST_FILE).is_file() or not (processed / "ffpp" / "faces").is_dir():
        problems.append(
            f"extracted FF++ faces and {MANIFEST_FILE} not found under {processed}. Put the raw FaceForensics++ "
            f"videos in datasets/FF_Dataset (or set PHD_NET_FFPP) and run:\n"
            f"    {_CLI} extract --config configs/extract/retinaface_32f.yaml --dataset ffpp"
        )
    cache = paths.outputs / "splits" / SPLITS_FILE
    if cache.exists():
        if _split_hash(cache) != OFFICIAL_SPLIT_HASH:
            problems.append(f"{cache} is not the official split; move it away and run again")
    else:
        try:
            if FfppSplits.from_paths(paths).split_hash != OFFICIAL_SPLIT_HASH:
                problems.append("the FF++ split files are not the official split")
        except (FileNotFoundError, SplitError) as exc:
            problems.append(str(exc))
    if not _has_flag(extra, "--no_pretrained", "--no") and _offline() and not _backbone_cached():
        problems.append(
            f"ImageNet weights of the backbone ({BACKBONE_REPO}) are not in the cache "
            f"({os.environ.get('HF_HOME', '~/.cache/huggingface')}) and the network is off. Run once without "
            "-Offline: timm downloads them on first use."
        )
    return problems


def supply_split(paths: ProjectPaths) -> None:
    """Put the official split where the trainer looks; an existing file is left alone.

    Without the official files the trainer builds the same split itself from the DeepfakeBench JSON.
    """
    cache = paths.outputs / "splits" / SPLITS_FILE
    try:
        data = official_split_cache(paths)
    except FileNotFoundError:
        return
    if cache.exists():
        return
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, indent=2), encoding="utf-8")


def run_trainer(paths: ProjectPaths, arguments: Sequence[str]) -> int:
    source = str(paths.project / "src")
    env = {**os.environ, **environment(paths)}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [source, env.get("PYTHONPATH")]))
    return subprocess.run([sys.executable, "-m", TRAINER, *arguments], cwd=paths.project, env=env, check=False).returncode


def describe_command(paths: ProjectPaths, arguments: Sequence[str]) -> str:
    variables = "\n".join(f"  {key}={value}" for key, value in environment(paths).items())
    command = shlex.join(["python3", "-m", TRAINER, *arguments])
    return (
        f"environment:\n{variables}\ncommand:\n  {command}\n"
    )


def status(folder: Path) -> str:
    marker = folder / "COMPLETED"
    if marker.is_file():
        note = marker.read_text(encoding="utf-8").strip().splitlines()[1:]
        return f"done ({note[0]})" if note else "done"
    return "partial" if (folder / "latest.pt").is_file() else "not started"


def _list(runs: Runs, paths: ProjectPaths) -> str:
    rows = [f"{name:<20} seed {seed:<5} {status(default_output(paths, name, seed))}" for name, seed in runs.jobs()]
    return "\n".join([*rows, f"{len(rows)} runs; outputs under {paths.outputs / 'reproduce_train'}"]) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="phdnet train",
        description="Train one of the 20 reported models.",
        epilog="Arguments after '--' go to phdnet/training/trainer.py and override the run's own, e.g. -- --num_workers 2",
        allow_abbrev=False,
    )
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--run", help="run name, see --list")
    what.add_argument("--list", action="store_true", help="the 20 runs and their state")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", help="run folder (default: outputs_v3/reproduce_train/<run>/seed<seed>)")
    parser.add_argument("--dry-run", action="store_true", help="print the command and stop")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    own, extra = split_extra(sys.argv[1:] if argv is None else argv)
    args = _build_parser().parse_args(own)
    paths = ProjectPaths.from_env()
    try:
        runs = load_runs(paths.project)
        if args.list:
            sys.stdout.write(_list(runs, paths))
            return 0
        if args.run not in runs.runs:
            raise TrainError(f"unknown run '{args.run}'; available: {', '.join(runs.runs)}")
        if args.seed not in runs.runs[args.run].seeds:
            sys.stdout.write(f"note: seed {args.seed} is not one of the reported seeds of {args.run} {list(runs.runs[args.run].seeds)}\n")
        output = resolve_output(paths, args.output) if args.output else resolve_output(paths, str(default_output(paths, args.run, args.seed)))
        arguments = trainer_arguments(runs, args.run, args.seed, output, extra)
        problems = missing_requirements(paths, extra)
        if args.dry_run:
            sys.stdout.write(describe_command(paths, arguments))
            for problem in problems:
                sys.stdout.write(f"not ready: {problem}\n")
            return 0
        if (output / "COMPLETED").is_file():
            sys.stdout.write(f"{output} is already completed; choose another --output to train again\n")
            return 0
        if problems:
            raise TrainError("\n".join(problems))
        supply_split(paths)
    except (TrainError, ConfigError, FileNotFoundError) as exc:
        sys.stderr.write(f"train: {exc}\n")
        return 1
    sys.stdout.write(f"train: {args.run} seed {args.seed} -> {output}\n")
    sys.stdout.flush()
    code = run_trainer(paths, arguments)
    if code == 0:
        lines = [datetime.now().isoformat(timespec="seconds")]
        if extra:
            lines.append(f"extra arguments: {shlex.join(extra)}")
        (output / "COMPLETED").write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        sys.stderr.write(f"train: the trainer failed (exit code {code}); run the same command again to resume\n")
    return code
