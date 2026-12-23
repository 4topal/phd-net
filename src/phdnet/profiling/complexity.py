"""Parameters per sub-module and MACs/FLOPs from one documented counter.

Learned layers (convolution, linear, matrix products incl. attention) and the block DCT are counted
by ``torch.utils.flop_counter.FlopCounterMode``. That counter does not see FFTs, so the FFT and
log-Gabor filtering of the phase map are added from an analytical estimate that is reported
separately. FLOPs = 2 x MACs everywhere.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from phdnet.models.components.classical import ClassicalFrequencyExtractor
from phdnet.models.components.phase import MonochromePhaseCongruency, QuaternionPhaseCongruency
from phdnet.registry import Registry

PARAMETER_GROUPS: dict[str, tuple[str, ...]] = {
    "spatial_backbone": ("spatial_backbone",),
    "phase_gate": ("phase_gate",),
    "freq_branch": ("freq_branch", "classical_extractor", "classical_proj_28", "classical_proj_14"),
    "dfsc": ("dfsc_28", "dfsc_14"),
    "bridge_neck_cls_ccm": ("bridge_28_to_14", "global_pool", "shared_neck", "contrastive_head", "classifier"),
    "localization_head": ("localization_head",),
}

CONVENTION = {
    "flops": "FLOPs = 2 x MACs",
    "counted": "torch FlopCounterMode: convolution, linear and matrix products (attention, block DCT)",
    "not_counted": "bias additions, normalisation, activations, pooling, interpolation, other element-wise "
    "operations incl. the per-pixel phase-congruency statistics",
    "analytical": "complex FFT of N points: 5 N log2 N FLOPs; real log-Gabor filter times complex "
    "spectrum: 2 FLOPs per point",
}

# (height, width) -> analytically estimated FLOPs per image of a module that uses FFTs
FFT_ESTIMATES: Registry[Callable[[nn.Module, int, int], float]] = Registry("FFT estimate")


def _fft_flops(n_points: int) -> float:
    return 5.0 * n_points * math.log2(n_points)


def _phase_flops(module: nn.Module, channels: int, height: int, width: int) -> float:
    n = height * width
    filters = channels * module.n_scales * module.n_orientations
    return (channels + filters) * _fft_flops(n) + 2.0 * filters * n


FFT_ESTIMATES.register(QuaternionPhaseCongruency.__name__)(lambda m, h, w: _phase_flops(m, 3, h, w))
FFT_ESTIMATES.register(MonochromePhaseCongruency.__name__)(lambda m, h, w: _phase_flops(m, 1, h, w))
FFT_ESTIMATES.register(ClassicalFrequencyExtractor.__name__)(lambda m, h, w: _fft_flops(h * w))


def count_parameters(model: nn.Module, groups: dict[str, tuple[str, ...]] = PARAMETER_GROUPS) -> dict[str, Any]:
    """Every parameter must belong to a group: an unlisted sub-module is an error, not "other"."""
    total = sum(p.numel() for p in model.parameters())
    per_group = {}
    for group, names in groups.items():
        modules = [getattr(model, n, None) for n in names]
        per_group[group] = sum(p.numel() for m in modules if m is not None for p in m.parameters())
    if sum(per_group.values()) != total:
        listed = {n for names in groups.values() for n in names}
        stray = [n for n, m in model.named_children() if n not in listed and any(True for _ in m.parameters())]
        raise ValueError(f"parameters outside the groups: {stray or 'registered directly on the model'}")
    return {"total": total, "groups": per_group}


def counted_flops(call: Callable[[], Any]) -> int:
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        call()
    return int(counter.get_total_flops())


def _entry(flops: float) -> dict[str, float]:
    return {"macs": flops / 2.0, "flops": float(flops)}


def _signal_modules(model: nn.Module) -> dict[str, nn.Module]:
    """The parameter-free transforms this model really runs on its input."""
    used: dict[str, nn.Module] = {}
    if getattr(model, "phase_gate", None) is not None:
        used["phase_map"] = model.preprocessor.qpc
    path = getattr(model, "frequency_path", None)
    if path is not None and path.needs_dct_blocks:
        used["block_dct"] = model.preprocessor.block_dct
    if getattr(model, "classical_extractor", None) is not None:
        used["classical_descriptors"] = model.classical_extractor
    return used


def count_complexity(model: nn.Module, input_size: int = 224) -> dict[str, Any]:
    """Per image, without (``detection``) and with (``with_mask``) the localization head."""
    model = model.eval()
    device = next(model.parameters()).device
    rgb = torch.rand(1, 3, input_size, input_size, device=device)
    signal_counted, signal_fft, precomputed, inside = {}, {}, {}, 0
    for name, module in _signal_modules(model).items():
        signal_counted[name] = counted_flops(lambda: module(rgb))
        kind = type(module).__name__
        if kind in FFT_ESTIMATES:
            signal_fft[name] = FFT_ESTIMATES.get(kind)(module, input_size, input_size)
        elif name != "block_dct":
            raise ValueError(f"no FFT estimate registered for the signal-processing module {kind}")
        with torch.no_grad():
            if name == "phase_map":
                precomputed["qpc_map"] = module(rgb)
            elif name == "block_dct":
                precomputed["dct_blocks"] = module(rgb)
            else:  # runs inside the model's forward, so it is taken out of the learned count
                inside += signal_counted[name]
    signal_total = sum(signal_counted.values()) + sum(signal_fft.values())
    result: dict[str, Any] = {"input_size": input_size, "convention": CONVENTION}
    result["signal_processing"] = {
        "counted": {k: _entry(v) for k, v in signal_counted.items()},
        "analytical_fft": {k: _entry(v) for k, v in signal_fft.items()},
        "total": _entry(signal_total),
    }
    for key, compute_mask in (("detection", False), ("with_mask", True)):
        learned = counted_flops(lambda: model(rgb, compute_mask=compute_mask, **precomputed)) - inside
        result[key] = {
            "learned": _entry(learned),
            "signal_processing": _entry(signal_total),
            "total": _entry(learned + signal_total),
        }
    return result
