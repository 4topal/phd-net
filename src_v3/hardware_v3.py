from __future__ import annotations

import argparse
import inspect
import json
import math
import platform
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from learnable_freq_gate import BlockDCT8x8
from mesonet import Meso4
from phase_congruency import MonochromePhaseCongruency, QuaternionPhaseCongruency
from phasefreq_net import PHDNet

PHDNET_PARAM_GROUPS: Dict[str, Tuple[str, ...]] = {
    "spatial_backbone": ("spatial_backbone",),
    "phase_gate": ("phase_gate",),
    "freq_branch": (
        "freq_branch",
        "classical_extractor",
        "classical_proj_28",
        "classical_proj_14",
    ),
    "dfsc": ("dfsc_28", "dfsc_14"),
    "bridge_neck_cls_ccm": (
        "bridge_28_to_14",
        "global_pool",
        "shared_neck",
        "contrastive_head",
        "classifier",
    ),
    "localization_head": ("localization_head",),
}

PHDNET_COMPONENTS: Tuple[str, ...] = (
    "qpc_preprocess",
    "block_dct",
    "spatial_backbone",
    "phase_gate",
    "freq_branch",
    "dfsc_fusion",
    "cls_ccm_heads",
    "localization_head",
)


class ForwardWrapper(nn.Module):

    def __init__(self, model: nn.Module, forward_kwargs: Dict[str, Any]) -> None:
        super().__init__()
        self.model = model
        self.forward_kwargs = dict(forward_kwargs)

    def forward(self, x: torch.Tensor) -> Any:
        return self.model(x, **self.forward_kwargs)


def _to_device(device: Any) -> torch.device:
    if isinstance(device, torch.device):
        return device
    return torch.device(str(device))


def _module_param_count(module: Optional[nn.Module]) -> int:
    if module is None:
        return 0
    return int(sum(p.numel() for p in module.parameters()))


def _is_phdnet(model: nn.Module) -> bool:
    if model.__class__.__name__ == "PHDNet":
        return True
    return (
        hasattr(model, "spatial_backbone")
        and hasattr(model, "dfsc_28")
        and hasattr(model, "localization_head")
    )


def _param_entry(params: int, total: int) -> Dict[str, Any]:
    pct = (100.0 * params / total) if total > 0 else 0.0
    return {
        "params": int(params),
        "params_m": round(params / 1e6, 6),
        "percentage": round(pct, 4),
    }


def count_parameters(model: nn.Module) -> Dict[str, Any]:
    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    breakdown: Dict[str, Dict[str, Any]] = {}

    if _is_phdnet(model):
        known: set = set()
        for attr_names in PHDNET_PARAM_GROUPS.values():
            known.update(attr_names)
        grouped: Dict[str, List[str]] = {}
        for group_name, attr_names in PHDNET_PARAM_GROUPS.items():
            grouped[group_name] = [
                name for name in attr_names if isinstance(getattr(model, name, None), nn.Module)
            ]
        child_names = [name for name, _ in model.named_children()]
        grouped["other"] = [name for name in child_names if name not in known]
        group_order = list(PHDNET_PARAM_GROUPS.keys()) + ["other"]
        for group_name in group_order:
            params = sum(_module_param_count(getattr(model, name, None)) for name in grouped[group_name])
            breakdown[group_name] = _param_entry(params, total_params)
        grouped_total = sum(int(entry["params"]) for entry in breakdown.values())
        root_extra = total_params - grouped_total
        if root_extra > 0:
            merged = int(breakdown["other"]["params"]) + int(root_extra)
            breakdown["other"] = _param_entry(merged, total_params)
    else:
        accounted = 0
        for child_name, child in model.named_children():
            params = _module_param_count(child)
            accounted += params
            breakdown[child_name] = _param_entry(params, total_params)
        root_extra = total_params - accounted
        if root_extra > 0:
            breakdown["other"] = _param_entry(root_extra, total_params)

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "total_params_m": round(total_params / 1e6, 6),
        "trainable_params_m": round(trainable_params / 1e6, 6),
        "module_breakdown": breakdown,
    }


def _estimate_qpc_macs(
    batch: int,
    channels: int,
    height: int,
    width: int,
    n_scales: int,
    n_orientations: int,
) -> float:
    n_pixels = float(max(int(height) * int(width), 1))
    log_n = math.log2(max(n_pixels, 2.0))
    n_filters = float(max(int(n_scales) * int(n_orientations), 1))
    transforms = float(channels) * (1.0 + n_filters)
    fft_macs = 2.5 * n_pixels * log_n * transforms
    filter_macs = 3.0 * float(channels) * n_filters * n_pixels
    stats_macs = 48.0 * float(channels) * n_filters * n_pixels
    return (fft_macs + filter_macs + stats_macs) * float(max(int(batch), 1))


def _estimate_block_dct_macs(
    batch: int,
    channels: int,
    height: int,
    width: int,
    block_size: int,
) -> float:
    bs = max(int(block_size), 1)
    hb = int(math.ceil(float(height) / float(bs)))
    wb = int(math.ceil(float(width) / float(bs)))
    per_block = 2.0 * float(bs) * float(bs) * float(bs)
    return (
        float(max(int(batch), 1))
        * float(max(int(channels), 0))
        * float(hb)
        * float(wb)
        * per_block
    )


def _builtin_forward_hook_macs(
    model: nn.Module,
    x: torch.Tensor,
    forward_kwargs: Dict[str, Any],
) -> float:
    counter = [0.0]
    qpc_types: Tuple[type, ...] = (QuaternionPhaseCongruency, MonochromePhaseCongruency)

    def hook(module: nn.Module, inputs: Tuple[Any, ...], output: Any) -> None:
        try:
            if isinstance(module, nn.Conv2d):
                if torch.is_tensor(output):
                    cin_per_group = module.in_channels // module.groups
                    kh, kw = module.kernel_size
                    counter[0] += (
                        float(output.numel()) * float(cin_per_group) * float(kh) * float(kw)
                    )
                return
            if isinstance(module, nn.Linear):
                if torch.is_tensor(output):
                    counter[0] += float(output.numel()) * float(module.in_features)
                return
            if isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
                if torch.is_tensor(output):
                    counter[0] += 2.0 * float(output.numel())
                return
            if isinstance(module, nn.AdaptiveAvgPool2d):
                if inputs and torch.is_tensor(inputs[0]):
                    counter[0] += float(inputs[0].numel())
                elif torch.is_tensor(output):
                    counter[0] += float(output.numel())
                return
            if isinstance(module, nn.AvgPool2d):
                if torch.is_tensor(output):
                    k_size = module.kernel_size
                    if isinstance(k_size, (tuple, list)):
                        kh, kw = int(k_size[0]), int(k_size[1])
                    else:
                        kh, kw = int(k_size), int(k_size)
                    counter[0] += float(output.numel()) * float(kh) * float(kw)
                return
            if isinstance(module, BlockDCT8x8):
                if inputs and torch.is_tensor(inputs[0]) and inputs[0].ndim >= 4:
                    shape = inputs[0].shape
                    counter[0] += _estimate_block_dct_macs(
                        int(shape[0]),
                        int(shape[1]),
                        int(shape[-2]),
                        int(shape[-1]),
                        int(getattr(module, "block_size", 8)),
                    )
                return
            if isinstance(module, qpc_types):
                if inputs and torch.is_tensor(inputs[0]) and inputs[0].ndim >= 4:
                    shape = inputs[0].shape
                    channels = 1 if isinstance(module, MonochromePhaseCongruency) else 3
                    counter[0] += _estimate_qpc_macs(
                        int(shape[0]),
                        channels,
                        int(shape[-2]),
                        int(shape[-1]),
                        int(getattr(module, "n_scales", 4)),
                        int(getattr(module, "n_orientations", 6)),
                    )
                return
        except Exception:
            return

    handles = [submodule.register_forward_hook(hook) for submodule in model.modules()]
    try:
        with torch.inference_mode():
            model(x, **forward_kwargs)
    finally:
        for handle in handles:
            try:
                handle.remove()
            except Exception:
                pass
    return float(counter[0])


def profile_macs_flops(
    model: nn.Module,
    input_size: Tuple[int, int, int, int] = (1, 3, 224, 224),
    forward_kwargs: Optional[Dict[str, Any]] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    dev = _to_device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        dev = torch.device("cpu")
    size = tuple(int(v) for v in input_size)
    kwargs = dict(forward_kwargs) if forward_kwargs else {}
    was_training = model.training
    model.to(dev)
    model.eval()
    gmacs: Optional[float] = None
    profiler = "builtin_hooks"

    try:
        try:
            from fvcore.nn import FlopCountAnalysis

            x = torch.randn(*size, device=dev)
            wrapper = ForwardWrapper(model, kwargs)
            analysis = FlopCountAnalysis(wrapper, (x,))
            try:
                analysis.unsupported_ops_warnings(False)
                analysis.uncalled_modules_warnings(False)
                analysis.root_module_warnings(False)
            except Exception:
                pass
            total_macs = float(analysis.total())
            if math.isfinite(total_macs) and total_macs > 0.0:
                gmacs = total_macs / 1e9
                profiler = "fvcore"
        except Exception:
            gmacs = None
            profiler = "builtin_hooks"

        if gmacs is None or gmacs <= 0.0:
            try:
                from thop import profile as thop_profile

                x = torch.randn(*size, device=dev)
                wrapper = ForwardWrapper(model, kwargs)
                macs_value, _ = thop_profile(wrapper, inputs=(x,), verbose=False)
                total_macs = float(macs_value)
                if math.isfinite(total_macs) and total_macs > 0.0:
                    gmacs = total_macs / 1e9
                    profiler = "thop"
            except Exception:
                pass

        if gmacs is None or gmacs <= 0.0:
            x = torch.randn(*size, device=dev)
            total_macs = _builtin_forward_hook_macs(model, x, kwargs)
            gmacs = max(total_macs, 0.0) / 1e9
            profiler = "builtin_hooks"
    finally:
        model.train(was_training)

    gmacs_value = round(float(gmacs if gmacs is not None else 0.0), 6)
    return {
        "profiler": profiler,
        "gmacs": gmacs_value,
        "gflops": round(2.0 * gmacs_value, 6),
        "input_size": [int(v) for v in size],
    }


def _autocast_context(dev: torch.device, precision: str) -> Any:
    if precision == "fp32":
        return nullcontext()
    if precision != "bf16":
        raise ValueError(f"Unsupported precision: {precision}")
    if dev.type == "cuda":
        if torch.cuda.is_available():
            try:
                bf16_supported = bool(torch.cuda.is_bf16_supported())
            except Exception:
                bf16_supported = False
            if bf16_supported:
                return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()
    if dev.type == "cpu":
        return torch.autocast(device_type="cpu", dtype=torch.bfloat16)
    return nullcontext()


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(float(v) for v in values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (float(q) / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    weight = pos - float(lo)
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


def _sync_device(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _time_callable_ms(
    fn: Callable[[], Any],
    dev: torch.device,
    warmup: int,
    iters: int,
    precision: str = "fp32",
) -> List[float]:
    warm = max(int(warmup), 0)
    count = max(int(iters), 1)
    times: List[float] = []
    try:
        cast_ctx = _autocast_context(dev, precision)
    except Exception:
        cast_ctx = nullcontext()
    with torch.inference_mode():
        with cast_ctx:
            for _ in range(warm):
                fn()
            _sync_device(dev)
            for _ in range(count):
                _sync_device(dev)
                start = time.perf_counter()
                fn()
                _sync_device(dev)
                times.append((time.perf_counter() - start) * 1000.0)
    return times


def benchmark_latency_vram(
    model: nn.Module,
    input_size: Tuple[int, int, int, int],
    device: Any,
    precision: str = "fp32",
    warmup: int = 20,
    iters: int = 100,
    forward_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    dev = _to_device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but not available: {device}")
    if precision not in ("fp32", "bf16"):
        raise ValueError(f"Unsupported precision: {precision}")
    size = tuple(int(v) for v in input_size)
    batch_size = int(size[0])
    in_h = int(size[-2])
    in_w = int(size[-1])
    kwargs = dict(forward_kwargs) if forward_kwargs else {}
    warm = max(int(warmup), 0)
    count = max(int(iters), 1)
    model.to(dev)
    model.eval()
    x = torch.rand(*size, device=dev)
    times: List[float] = []
    try:
        cast_ctx = _autocast_context(dev, precision)
    except Exception:
        cast_ctx = nullcontext()

    with torch.inference_mode():
        with cast_ctx:
            for _ in range(warm):
                model(x, **kwargs)
            _sync_device(dev)
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            for _ in range(count):
                _sync_device(dev)
                start = time.perf_counter()
                model(x, **kwargs)
                _sync_device(dev)
                times.append((time.perf_counter() - start) * 1000.0)

    mean_ms = float(sum(times) / len(times)) if times else 0.0
    p50_ms = _percentile(times, 50.0)
    p95_ms = _percentile(times, 95.0)
    p99_ms = _percentile(times, 99.0)
    fps = (float(batch_size) * 1000.0 / mean_ms) if mean_ms > 0.0 else 0.0
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_vram_mib = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
    else:
        peak_vram_mib = 0.0

    return {
        "device": str(device),
        "precision": precision,
        "batch_size": batch_size,
        "input_hw": [in_h, in_w],
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "p99_ms": round(p99_ms, 4),
        "fps": round(fps, 2),
        "peak_vram_mib": round(peak_vram_mib, 2),
    }


def profile_phdnet_module_latencies(
    model: PHDNet,
    device: Any,
    warmup: int = 15,
    iters: int = 60,
) -> Dict[str, Any]:
    dev = _to_device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but not available: {device}")
    if not _is_phdnet(model):
        raise TypeError("profile_phdnet_module_latencies expects a PHDNet-like model")
    model.to(dev)
    model.eval()
    warm = max(int(warmup), 0)
    count = max(int(iters), 1)
    ablation = str(getattr(model, "ablation_mode", "full"))
    preprocessor = getattr(model, "preprocessor", None)
    qpc_module = getattr(preprocessor, "qpc", None) if preprocessor is not None else None
    dct_module = getattr(preprocessor, "block_dct", None) if preprocessor is not None else None
    phase_gate = getattr(model, "phase_gate", None)
    freq_branch = getattr(model, "freq_branch", None)
    classical_extractor = getattr(model, "classical_extractor", None)
    backbone = getattr(model, "spatial_backbone", None)
    if backbone is None:
        raise TypeError("profile_phdnet_module_latencies requires model.spatial_backbone")

    use_stem = hasattr(backbone, "stem_0") and hasattr(backbone, "stages_0")

    with torch.inference_mode():
        rgb = torch.rand(1, 3, 224, 224, device=dev)
        mean = getattr(model, "imagenet_mean", None)
        std = getattr(model, "imagenet_std", None)
        if mean is not None and std is not None:
            rgb_norm = (rgb - mean) / std
        else:
            rgb_norm = rgb

        qpc_map: Optional[torch.Tensor] = None
        qpc_56: Optional[torch.Tensor] = None
        if ablation != "no_qpc" and qpc_module is not None:
            qm = qpc_module(rgb)
            if qm.shape[1] == 1:
                qm = qm.repeat(1, 3, 1, 1)
            qpc_map = qm

        dct_blocks: Optional[torch.Tensor] = None
        if ablation not in ("no_lfg", "classical_freq") and dct_module is not None:
            dct_blocks = dct_module(rgb)

        if use_stem:
            s_56_raw = backbone.stages_0(backbone.stem_1(backbone.stem_0(rgb_norm)))
        else:
            s_56_raw = backbone(rgb_norm)[0]

        s_56_gated = s_56_raw
        if qpc_map is not None and phase_gate is not None:
            if tuple(qpc_map.shape[-2:]) != (56, 56):
                qpc_56 = F.adaptive_max_pool2d(qpc_map, (56, 56))
            else:
                qpc_56 = qpc_map
            s_56_gated, _ = phase_gate(s_56_raw, qpc_56)

        if use_stem:
            s_28 = backbone.stages_1(s_56_gated)
            s_14 = backbone.stages_2(s_28)
        else:
            feats = backbone(rgb_norm)
            s_28 = feats[1]
            s_14 = feats[2]

        batch = int(rgb.shape[0])
        if freq_branch is not None:
            if dct_blocks is None:
                dct_blocks = freq_branch.her_calc.block_dct(rgb)
            f_28, f_14, _ = freq_branch(dct_blocks=dct_blocks)
        elif classical_extractor is not None:
            class_feats = classical_extractor(rgb)["combined_features"]
            f28_vec = model.classical_proj_28(class_feats)
            f_28 = (
                f28_vec.unsqueeze(-1)
                .unsqueeze(-1)
                .expand(-1, -1, s_28.shape[2], s_28.shape[3])
                .contiguous()
            )
            f14_vec = model.classical_proj_14(class_feats)
            f_14 = (
                f14_vec.unsqueeze(-1)
                .unsqueeze(-1)
                .expand(-1, -1, s_14.shape[2], s_14.shape[3])
                .contiguous()
            )
        else:
            f_28 = rgb.new_zeros(batch, 96, s_28.shape[2], s_28.shape[3])
            f_14 = rgb.new_zeros(batch, 160, s_14.shape[2], s_14.shape[3])

        fused_28 = model.dfsc_28(s_28, f_28)
        fused_14 = model.dfsc_14(s_14, f_14) + model.bridge_28_to_14(fused_28)
        qpc_for_head = qpc_map if ablation != "no_qpc" else None
        model.localization_head(
            fused_14,
            fused_28,
            out_hw=rgb.shape[-2:],
            s_56_gated=s_56_gated,
            qpc_map=qpc_for_head,
        )

    qpc_callable: Optional[Callable[[], Any]] = None
    if ablation != "no_qpc" and qpc_module is not None:
        def qpc_callable() -> torch.Tensor:
            qm = qpc_module(rgb)
            if qm.shape[1] == 1:
                qm = qm.repeat(1, 3, 1, 1)
            return qm

    dct_callable: Optional[Callable[[], Any]] = None
    if ablation not in ("no_lfg", "classical_freq") and dct_module is not None:
        def dct_callable() -> torch.Tensor:
            return dct_module(rgb)

    phase_gate_callable: Optional[Callable[[], Any]] = None
    if phase_gate is not None and qpc_56 is not None:
        def phase_gate_callable() -> Any:
            return phase_gate(s_56_raw, qpc_56)

    if use_stem:
        def backbone_callable() -> Any:
            s56 = backbone.stages_0(backbone.stem_1(backbone.stem_0(rgb_norm)))
            s28 = backbone.stages_1(s_56_gated)
            s14 = backbone.stages_2(s28)
            return s56, s28, s14
    else:
        def backbone_callable() -> Any:
            return backbone(rgb_norm)

    if freq_branch is not None:
        def freq_callable() -> Any:
            return freq_branch(dct_blocks=dct_blocks)
    elif classical_extractor is not None:
        def freq_callable() -> Any:
            class_feats = classical_extractor(rgb)["combined_features"]
            f28_vec = model.classical_proj_28(class_feats)
            f28 = (
                f28_vec.unsqueeze(-1)
                .unsqueeze(-1)
                .expand(-1, -1, s_28.shape[2], s_28.shape[3])
                .contiguous()
            )
            f14_vec = model.classical_proj_14(class_feats)
            f14 = (
                f14_vec.unsqueeze(-1)
                .unsqueeze(-1)
                .expand(-1, -1, s_14.shape[2], s_14.shape[3])
                .contiguous()
            )
            return f28, f14
    else:
        def freq_callable() -> Any:
            f28 = rgb.new_zeros(batch, 96, s_28.shape[2], s_28.shape[3])
            f14 = rgb.new_zeros(batch, 160, s_14.shape[2], s_14.shape[3])
            return f28, f14

    def dfsc_callable() -> Any:
        fused28 = model.dfsc_28(s_28, f_28)
        fused14 = model.dfsc_14(s_14, f_14) + model.bridge_28_to_14(fused28)
        return fused28, fused14

    def heads_callable() -> Any:
        pooled = model.global_pool(fused_14).flatten(1)
        neck = model.shared_neck(pooled)
        logits = model.classifier(neck)
        embedding = F.normalize(model.contrastive_head(neck), p=2, dim=-1)
        return logits, embedding

    def loc_callable() -> torch.Tensor:
        return model.localization_head(
            fused_14,
            fused_28,
            out_hw=rgb.shape[-2:],
            s_56_gated=s_56_gated,
            qpc_map=qpc_for_head,
        )

    callables: Dict[str, Optional[Callable[[], Any]]] = {
        "qpc_preprocess": qpc_callable,
        "block_dct": dct_callable,
        "spatial_backbone": backbone_callable,
        "phase_gate": phase_gate_callable,
        "freq_branch": freq_callable,
        "dfsc_fusion": dfsc_callable,
        "cls_ccm_heads": heads_callable,
        "localization_head": loc_callable,
    }

    result: Dict[str, Any] = {}
    p50_values: Dict[str, float] = {}
    for name in PHDNET_COMPONENTS:
        fn = callables[name]
        if fn is None:
            p50_values[name] = 0.0
            result[name] = {"p50_ms": 0.0, "mean_ms": 0.0, "share_pct": 0.0}
            continue
        times = _time_callable_ms(fn, dev, warm, count)
        p50 = _percentile(times, 50.0)
        mean_val = float(sum(times) / len(times)) if times else 0.0
        p50_values[name] = p50
        result[name] = {"p50_ms": round(p50, 4), "mean_ms": round(mean_val, 4)}

    total_p50 = float(sum(p50_values.values()))
    for name in PHDNET_COMPONENTS:
        share = (100.0 * p50_values[name] / total_p50) if total_p50 > 0.0 else 0.0
        result[name]["share_pct"] = round(share, 2)

    result["total_p50_ms"] = round(total_p50, 4)
    return result


def _get_cpu_info() -> str:
    try:
        cpuinfo = Path("/proc/cpuinfo")
        if cpuinfo.is_file():
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name"):
                    parts = line.split(":", 1)
                    if len(parts) == 2 and parts[1].strip():
                        return parts[1].strip()
    except Exception:
        pass
    try:
        processor = platform.processor()
        if processor:
            return str(processor)
    except Exception:
        pass
    try:
        uname = platform.uname()
        return str(uname.processor or uname.machine or "unknown")
    except Exception:
        return "unknown"


def collect_hardware_metadata(checkpoint_path: Optional[str] = None) -> Dict[str, Any]:
    gpu_name: Optional[str] = None
    gpu_capability: Optional[str] = None
    if torch.cuda.is_available():
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = None
        try:
            major, minor = torch.cuda.get_device_capability(0)
            gpu_capability = f"{major}.{minor}"
        except Exception:
            gpu_capability = None
    checkpoint_size_mb: Optional[float] = None
    if checkpoint_path:
        try:
            ckpt = Path(checkpoint_path)
            if ckpt.is_file():
                checkpoint_size_mb = round(ckpt.stat().st_size / (1024.0 * 1024.0), 4)
        except Exception:
            checkpoint_size_mb = None
    cuda_version = getattr(torch.version, "cuda", None)
    return {
        "gpu_name": gpu_name,
        "gpu_capability": gpu_capability,
        "cpu_info": _get_cpu_info(),
        "torch_version": str(torch.__version__),
        "cuda_version": str(cuda_version) if cuda_version is not None else None,
        "checkpoint_size_mb": checkpoint_size_mb,
    }


def benchmark_model_full(
    model: nn.Module,
    model_name: str,
    input_hw: Tuple[int, int] = (224, 224),
    checkpoint_path: Optional[str] = None,
    devices: Sequence[str] = ("cuda", "cpu"),
    precisions: Sequence[str] = ("fp32", "bf16"),
    batch_sizes: Sequence[int] = (1, 32),
    warmup: int = 20,
    iters: int = 100,
    is_phdnet: bool = False,
) -> Dict[str, Any]:
    in_h = int(input_hw[0])
    in_w = int(input_hw[1])
    precision_list = [str(p) for p in precisions]
    for precision in precision_list:
        if precision not in ("fp32", "bf16"):
            raise ValueError(f"Unsupported precision: {precision}")
    batch_list = [int(b) for b in batch_sizes]
    if not batch_list:
        batch_list = [1]

    hardware = collect_hardware_metadata(checkpoint_path=checkpoint_path)
    params_summary = count_parameters(model)

    macs_report: Dict[str, Any] = {}
    if is_phdnet:
        macs_report["fast_detection_no_mask"] = profile_macs_flops(
            model,
            input_size=(1, 3, in_h, in_w),
            forward_kwargs={"compute_mask": False},
            device="cpu",
        )
        macs_report["forensic_with_mask"] = profile_macs_flops(
            model,
            input_size=(1, 3, in_h, in_w),
            forward_kwargs={"compute_mask": True},
            device="cpu",
        )
    else:
        macs_report["default"] = profile_macs_flops(
            model,
            input_size=(1, 3, in_h, in_w),
            forward_kwargs=None,
            device="cpu",
        )

    results: List[Dict[str, Any]] = []
    module_latencies: Dict[str, Any] = {}
    profiled_devices: List[str] = []
    skipped_devices: List[str] = []

    for device_name in devices:
        dev = _to_device(str(device_name))
        if dev.type == "cuda" and not torch.cuda.is_available():
            skipped_devices.append(str(device_name))
            continue
        profiled_devices.append(str(device_name))
        if dev.type == "cpu":
            dev_batches = [1]
            dev_iters = min(max(int(iters), 1), 30)
            dev_warmup = min(max(int(warmup), 0), 5)
        else:
            dev_batches = batch_list
            dev_iters = max(int(iters), 1)
            dev_warmup = max(int(warmup), 0)

        for precision in precision_list:
            for batch_size in dev_batches:
                input_size = (int(batch_size), 3, in_h, in_w)
                if is_phdnet:
                    fast_lat = benchmark_latency_vram(
                        model,
                        input_size=input_size,
                        device=dev,
                        precision=precision,
                        warmup=dev_warmup,
                        iters=dev_iters,
                        forward_kwargs={"compute_mask": False},
                    )
                    forensic_lat = benchmark_latency_vram(
                        model,
                        input_size=input_size,
                        device=dev,
                        precision=precision,
                        warmup=dev_warmup,
                        iters=dev_iters,
                        forward_kwargs={"compute_mask": True},
                    )
                    results.append(
                        {
                            "device": str(device_name),
                            "precision": precision,
                            "batch_size": int(batch_size),
                            "fast_detection_no_mask": fast_lat,
                            "forensic_with_mask": forensic_lat,
                        }
                    )
                else:
                    lat = benchmark_latency_vram(
                        model,
                        input_size=input_size,
                        device=dev,
                        precision=precision,
                        warmup=dev_warmup,
                        iters=dev_iters,
                        forward_kwargs=None,
                    )
                    results.append(
                        {
                            "device": str(device_name),
                            "precision": precision,
                            "batch_size": int(batch_size),
                            "latency": lat,
                        }
                    )

        if is_phdnet:
            if dev.type == "cpu":
                mod_warmup = min(dev_warmup, 5)
                mod_iters = min(dev_iters, 30)
            else:
                mod_warmup = min(dev_warmup, 15)
                mod_iters = min(dev_iters, 60)
            module_latencies[str(device_name)] = profile_phdnet_module_latencies(
                model,
                device=dev,
                warmup=mod_warmup,
                iters=mod_iters,
            )

    report: Dict[str, Any] = {
        "model": model_name,
        "is_phdnet": bool(is_phdnet),
        "input_hw": [in_h, in_w],
        "devices_requested": [str(d) for d in devices],
        "devices_profiled": profiled_devices,
        "skipped_devices": skipped_devices,
        "precisions": precision_list,
        "batch_sizes": batch_list,
        "warmup": int(warmup),
        "iters": int(iters),
        "hardware": hardware,
        "parameters": params_summary,
        "macs_flops": macs_report,
        "benchmark_results": results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    for key, value in hardware.items():
        report[key] = value
    if is_phdnet:
        report["module_latencies"] = module_latencies
    return report


def _load_checkpoint(path: Path) -> Tuple[Any, Optional[Dict[str, Any]]]:
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(str(path), map_location="cpu")
    state_dict: Optional[Dict[str, Any]] = None
    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict", "model", "ema_state_dict"):
            candidate = payload.get(key)
            if isinstance(candidate, dict):
                state_dict = candidate
                break
        if state_dict is None:
            try:
                if payload and all(torch.is_tensor(v) for v in payload.values()):
                    state_dict = payload
            except Exception:
                state_dict = None
    if state_dict is not None:
        cleaned: Dict[str, Any] = {}
        for key, value in state_dict.items():
            if isinstance(key, str) and key.startswith("module."):
                cleaned[key[7:]] = value
            else:
                cleaned[key] = value
        state_dict = cleaned
    return payload, state_dict


def _print_summary(report: Dict[str, Any]) -> None:
    line = "=" * 78
    print(line)
    print(
        f"Model: {report.get('model')} | input_hw: {report.get('input_hw')} | "
        f"is_phdnet: {report.get('is_phdnet')}"
    )
    hardware = report.get("hardware", {})
    print(
        f"Hardware: gpu={hardware.get('gpu_name')} capability={hardware.get('gpu_capability')} "
        f"cpu={hardware.get('cpu_info')}"
    )
    print(
        f"Software: torch={hardware.get('torch_version')} cuda={hardware.get('cuda_version')} "
        f"checkpoint_mb={hardware.get('checkpoint_size_mb')}"
    )
    params = report.get("parameters", {})
    print(
        f"Parameters: total={params.get('total_params')} ({params.get('total_params_m')} M) "
        f"trainable={params.get('trainable_params')} ({params.get('trainable_params_m')} M)"
    )
    breakdown = params.get("module_breakdown", {})
    if breakdown:
        print("Parameter breakdown:")
        for name, info in breakdown.items():
            print(
                f"  {name:<26s} {info.get('params'):>12d}  {info.get('params_m'):>10.4f} M  "
                f"{info.get('percentage'):>7.2f} pct"
            )
    macs = report.get("macs_flops", {})
    if macs:
        print("Complexity (gflops = 2 x gmacs):")
        for name, info in macs.items():
            print(
                f"  {name:<26s} profiler={info.get('profiler')} "
                f"gmacs={info.get('gmacs'):.4f} gflops={info.get('gflops'):.4f}"
            )
    print("Inference benchmarks:")
    print(
        f"  {'device':<8s} {'precision':<9s} {'batch':>5s} {'mode':<24s} {'mean_ms':>10s} "
        f"{'p50_ms':>10s} {'p95_ms':>10s} {'p99_ms':>10s} {'fps':>9s} {'vram_mib':>9s}"
    )
    for entry in report.get("benchmark_results", []):
        device_label = str(entry.get("device"))
        precision_label = str(entry.get("precision"))
        batch_label = int(entry.get("batch_size"))
        modes: List[Tuple[str, Dict[str, Any]]] = []
        if "fast_detection_no_mask" in entry:
            modes.append(("fast_detection_no_mask", entry["fast_detection_no_mask"]))
            modes.append(("forensic_with_mask", entry["forensic_with_mask"]))
        else:
            modes.append(("baseline", entry.get("latency", {})))
        for mode_name, lat in modes:
            print(
                f"  {device_label:<8s} {precision_label:<9s} {batch_label:>5d} {mode_name:<24s} "
                f"{lat.get('mean_ms', 0.0):>10.3f} {lat.get('p50_ms', 0.0):>10.3f} "
                f"{lat.get('p95_ms', 0.0):>10.3f} {lat.get('p99_ms', 0.0):>10.3f} "
                f"{lat.get('fps', 0.0):>9.2f} {lat.get('peak_vram_mib', 0.0):>9.2f}"
            )
    module_latencies = report.get("module_latencies", {})
    for device_label, component_info in module_latencies.items():
        print(f"Component latency breakdown ({device_label}):")
        print(
            f"  {'component':<26s} {'p50_ms':>10s} {'mean_ms':>10s} {'share_pct':>10s}"
        )
        for name in PHDNET_COMPONENTS:
            info = component_info.get(name, {})
            print(
                f"  {name:<26s} {info.get('p50_ms', 0.0):>10.3f} {info.get('mean_ms', 0.0):>10.3f} "
                f"{info.get('share_pct', 0.0):>10.2f}"
            )
        print(f"  {'total':<26s} {component_info.get('total_p50_ms', 0.0):>10.3f}")
    skipped = report.get("skipped_devices", [])
    if skipped:
        print(f"Skipped devices (unavailable): {', '.join(skipped)}")
    print(line)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hardware profiling suite for PHD-Net and Meso4")
    parser.add_argument("--model", type=str, default="phdnet", choices=["phdnet", "meso4"])
    parser.add_argument(
        "--ablation",
        type=str,
        default="full",
        choices=["full", "no_qpc", "no_lfg", "no_dfsc", "classical_freq", "no_ccm", "monochrome_pc", "baseline"],
    )
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--devices", type=str, default="cuda,cpu")
    parser.add_argument("--precisions", type=str, default="fp32,bf16")
    parser.add_argument("--batch_sizes", type=str, default="1,32")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument(
        "--output_json",
        type=str,
        default=str(PROJECT_ROOT / "outputs_v3" / "hardware_v3_report.json"),
    )
    parser.add_argument("--smoke_test", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)
    if args.smoke_test:
        args.warmup = 3
        args.iters = 10

    devices = tuple(item.strip() for item in re.split(r"[\s,]+", str(args.devices)) if item.strip())
    precisions = tuple(item.strip() for item in re.split(r"[\s,]+", str(args.precisions)) if item.strip())
    batch_sizes = tuple(int(item.strip()) for item in re.split(r"[\s,]+", str(args.batch_sizes)) if item.strip())
    if not devices:
        devices = ("cpu",)
    if not precisions:
        precisions = ("fp32",)
    if not batch_sizes:
        batch_sizes = (1,)

    state_dict: Optional[Dict[str, Any]] = None
    payload: Any = None
    checkpoint_args: Dict[str, Any] = {}
    if args.checkpoint:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        payload, state_dict = _load_checkpoint(ckpt_path)
        if isinstance(payload, dict):
            raw_args = payload.get("args")
            if isinstance(raw_args, dict):
                checkpoint_args = raw_args

    model: nn.Module
    if args.model == "phdnet":
        model_kwargs: Dict[str, Any] = {
            "ablation_mode": args.ablation,
            "use_pretrained_backbone": False,
        }
        signature_params = inspect.signature(PHDNet.__init__).parameters
        for param_name in ("drop_path_rate", "dropout", "freq_drop_prob", "disable_her", "disable_edge_guide"):
            if param_name in checkpoint_args and param_name in signature_params:
                model_kwargs[param_name] = checkpoint_args[param_name]
        model = PHDNet(**model_kwargs)
        is_phdnet = True
    else:
        model = Meso4(image_size=224)
        is_phdnet = False

    if state_dict is not None:
        incompatible = model.load_state_dict(state_dict, strict=False)
        missing = list(incompatible.missing_keys)
        unexpected = list(incompatible.unexpected_keys)
        if missing or unexpected:
            print(f"Checkpoint load note: missing={len(missing)} unexpected={len(unexpected)}")

    report = benchmark_model_full(
        model,
        model_name=args.model,
        input_hw=(224, 224),
        checkpoint_path=args.checkpoint,
        devices=devices,
        precisions=precisions,
        batch_sizes=batch_sizes,
        warmup=args.warmup,
        iters=args.iters,
        is_phdnet=is_phdnet,
    )

    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_summary(report)
    print(f"Report saved: {output_path}")
    return report


if __name__ == "__main__":
    main()
