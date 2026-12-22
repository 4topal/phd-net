"""``phdnet profile``: profile.json of a model config or checkpoint."""

from __future__ import annotations

import argparse
import platform
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from pydantic import Field

from phdnet.config import ConfigError, StrictModel, load_config, validate_config
from phdnet.eval.jsonio import write_json
from phdnet.models.checkpoint import load_checkpoint
from phdnet.models.config import parse_model_config
from phdnet.models.registry import build_model
from phdnet.profiling.complexity import count_complexity, count_parameters
from phdnet.profiling.timing import load_warnings, measure, measure_stages, precision_context, resolve_device
from phdnet.utils.hashing import sha256_file

PROFILE_FILE = "profile.json"


class Measurement(StrictModel):
    device: str
    precision: str = "fp32"
    batch_sizes: tuple[int, ...] = (1,)
    warmup: int = Field(20, ge=0)
    iters: int = Field(100, ge=1)


class StageMeasurement(StrictModel):
    device: str
    precision: str = "fp32"
    warmup: int = Field(10, ge=0)
    iters: int = Field(50, ge=1)


class ProfileConfig(StrictModel):
    model: str = "configs/model/full.yaml"  # model yaml or checkpoint (.pt)
    output: str = "outputs_v3/profile"
    input_size: int = Field(224, gt=0)
    latency: tuple[Measurement, ...] = ()
    stages: tuple[StageMeasurement, ...] = ()


def load_target(target: str) -> tuple[torch.nn.Module, dict[str, Any]]:
    """A checkpoint or a model yaml; yaml models get random weights (nothing is downloaded)."""
    if Path(target).suffix in (".pt", ".pth"):
        loaded = load_checkpoint(target)
        info = {"checkpoint": target, "sha256": sha256_file(target)}
        return loaded.model, {**info, "model_config": loaded.config.model_dump(mode="json")}
    config = parse_model_config(load_config(target)).weights_from_file()
    return build_model(config).eval(), {"config_file": target, "model_config": config.model_dump(mode="json")}


def profile(config: ProfileConfig) -> dict[str, Any]:
    requested = [*config.latency, *config.stages]
    # Fail on an unavailable device or precision before spending any time.
    devices = [resolve_device(m.device) for m in requested]
    for device, m in zip(devices, requested):
        precision_context(device, m.precision)
    warnings = load_warnings(devices)
    model, info = load_target(config.model)
    result: dict[str, Any] = {
        "model": info,
        "parameters": count_parameters(model),
        "complexity": count_complexity(model, config.input_size),
        "hardware": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cpu": platform.processor() or platform.machine(),
            "cpu_threads": torch.get_num_threads(),
        },
        "warnings": warnings,
        "latency": [],
        "stages": [],
    }
    size = config.input_size
    for m in config.latency:
        device = resolve_device(m.device)
        model.to(device)
        for batch in m.batch_sizes:
            rgb = torch.rand(batch, 3, size, size, device=device)
            for key, compute_mask in (("detection", False), ("with_mask", True)):
                timing = measure(
                    lambda: model(rgb, compute_mask=compute_mask), device, m.precision, m.warmup, m.iters
                )
                result["latency"].append({
                    "device": m.device, "precision": m.precision, "batch_size": batch, "mode": key,
                    **timing, "fps": batch * 1000.0 / timing["mean_ms"],
                })
    for m in config.stages:
        device = resolve_device(m.device)
        model.to(device)
        rgb = torch.rand(1, 3, size, size, device=device)
        timing = measure_stages(model, rgb, device, m.precision, m.warmup, m.iters)
        result["stages"].append({"device": m.device, "precision": m.precision, **timing})
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phdnet profile", description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("items", nargs="*", help="[checkpoint or model yaml] and a.b.c=value overrides")
    args = parser.parse_intermixed_args(argv)
    targets = [a for a in args.items if "=" not in a]
    overrides = [a for a in args.items if "=" in a]
    if len(targets) > 1:
        parser.error(f"give one checkpoint or model yaml, got {targets}")
    try:
        data = load_config(args.config, overrides)
        if targets:
            data["model"] = targets[0]
        config = validate_config(ProfileConfig, data)
        result = profile(config)
    except (ConfigError, FileNotFoundError, ValueError, RuntimeError) as exc:
        sys.stderr.write(f"profile: {exc}\n")
        return 1
    out = write_json(Path(config.output) / PROFILE_FILE, result)
    for warning in result["warnings"]:
        sys.stdout.write(f"warning: {warning}\n")
    totals = result["complexity"]
    sys.stdout.write(
        f"parameters {result['parameters']['total']}; GFLOPs detection "
        f"{totals['detection']['total']['flops'] / 1e9:.3f}, with mask {totals['with_mask']['total']['flops'] / 1e9:.3f}\n"
        f"{out}\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
