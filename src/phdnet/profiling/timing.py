"""Latency and memory of a forward pass. Nothing falls back: an unsupported device or precision raises."""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn as nn

PRECISIONS = ("fp32", "bf16")
# Stage -> attribute paths of the modules whose time belongs to it (absent modules are skipped).
STAGES: dict[str, tuple[str, ...]] = {
    "phase_map": ("preprocessor.qpc",),
    "block_dct": ("preprocessor.block_dct",),
    "spatial_backbone": ("spatial_backbone.*",),  # the model calls the backbone's children, not the backbone
    "phase_gate": ("phase_gate",),
    "freq_branch": ("freq_branch", "classical_extractor", "classical_proj_28", "classical_proj_14"),
    "dfsc_fusion": ("dfsc_28", "dfsc_14", "bridge_28_to_14"),
    "cls_ccm_heads": ("global_pool", "shared_neck", "contrastive_head", "classifier"),
    "localization_head": ("localization_head",),
}


def resolve_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError(f"unsupported device {name!r}")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"{name} requested but CUDA is not available")
    return device


def precision_context(device: torch.device, precision: str) -> contextlib.AbstractContextManager:
    if precision == "fp32":
        return contextlib.nullcontext()
    if precision != "bf16":
        raise ValueError(f"unsupported precision {precision!r}; available: {', '.join(PRECISIONS)}")
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("this GPU does not support bf16")
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def summarize_ms(times: list[float]) -> dict[str, float]:
    values = np.asarray(times, dtype=np.float64)
    p50, p95, p99 = np.percentile(values, (50, 95, 99))
    return {"mean_ms": float(values.mean()), "p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99)}


def measure(call: Callable[[], Any], device: torch.device, precision: str, warmup: int, iters: int) -> dict[str, Any]:
    if iters < 1 or warmup < 0:
        raise ValueError(f"need iters >= 1 and warmup >= 0, got {iters} and {warmup}")
    times = []
    with torch.inference_mode(), precision_context(device, precision):
        for _ in range(warmup):
            call()
        _sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(iters):
            start = time.perf_counter()
            call()
            _sync(device)
            times.append((time.perf_counter() - start) * 1000.0)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    return {**summarize_ms(times), "peak_vram_mib": peak, "iters": iters, "warmup": warmup}


def _modules_of(model: nn.Module, path: str) -> list[nn.Module]:
    if path.endswith(".*"):
        parent = getattr(model, path[:-2], None)
        return [] if parent is None else list(parent.children())
    node: Any = model
    for part in path.split("."):
        node = getattr(node, part, None)
        if node is None:
            return []
    return [node]


def measure_stages(
    model: nn.Module, rgb: torch.Tensor, device: torch.device, precision: str, warmup: int, iters: int
) -> dict[str, Any]:
    """Time spent inside each stage's modules during the real forward pass (with mask).

    ``unattributed`` is the rest: resizing, normalisation, pooling calls and the instrumentation itself.
    """
    spent: dict[str, float] = {}
    started: dict[int, float] = {}
    handles = []

    def before(module: nn.Module, _inputs: Any) -> None:
        _sync(device)
        started[id(module)] = time.perf_counter()

    for stage, paths in STAGES.items():
        modules = [m for path in paths for m in _modules_of(model, path)]
        if not modules:
            continue
        spent[stage] = 0.0

        def after(module: nn.Module, _inputs: Any, _output: Any, stage: str = stage) -> None:
            _sync(device)
            spent[stage] += (time.perf_counter() - started[id(module)]) * 1000.0

        for module in modules:
            handles.append(module.register_forward_pre_hook(before))
            handles.append(module.register_forward_hook(after))
    try:
        with torch.inference_mode(), precision_context(device, precision):
            for _ in range(warmup):
                model(rgb)
            for stage in spent:
                spent[stage] = 0.0
            _sync(device)
            start = time.perf_counter()
            for _ in range(iters):
                model(rgb)
            _sync(device)
            total = (time.perf_counter() - start) * 1000.0 / iters
    finally:
        for handle in handles:
            handle.remove()
    stages = {stage: value / iters for stage, value in spent.items()}
    stages["unattributed"] = total - sum(stages.values())
    return {"total_mean_ms": total, "stages_mean_ms": stages, "iters": iters, "warmup": warmup}


def load_warnings(devices: list[torch.device]) -> list[str]:
    """Cheap signs that the machine is not idle. Only what this process (or its VM) can see."""
    warnings = []
    if hasattr(os, "getloadavg"):
        load, cpus = os.getloadavg()[0], os.cpu_count() or 1
        if load > 0.25 * cpus:
            warnings.append(f"CPU load average {load:.1f} on {cpus} CPUs before timing")
    for device in dict.fromkeys(d for d in devices if d.type == "cuda"):
        free, total = torch.cuda.mem_get_info(device)
        if total - free > 2**30:
            warnings.append(f"{device}: {(total - free) / 2**30:.1f} GiB of GPU memory already in use")
    return warnings
