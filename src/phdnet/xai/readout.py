"""Gate and scale parameters the architecture exposes by construction."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar, Literal

import torch
import torch.nn.functional as F

from phdnet.xai.context import ANALYSES, NO_FREQUENCY, NO_PHASE, ModelAnalysis, Predictor, SampleContext
from phdnet.xai.values import Undefined


def _values(tensor: torch.Tensor) -> Any:
    return tensor.detach().cpu().tolist()


def intrinsic_readout(model: torch.nn.Module) -> dict[str, Any]:
    """Raw parameters, plus the values the forward pass actually applies (``*_effective``)."""
    branch = getattr(model, "freq_branch", None)
    if branch is None:
        out: dict[str, Any] = dict.fromkeys(
            ("freq_gate_logits_3x8x8", "freq_gate_effective", "band_scales", "band_scales_effective"),
            Undefined("model has no learnable frequency gate"),
        )
    else:
        out = {
            "freq_gate_logits_3x8x8": _values(branch.freq_gate_logits),
            "freq_gate_effective": _values(2.0 * torch.sigmoid(branch.freq_gate_logits)),
            "band_scales": _values(branch.band_scales),
            "band_scales_effective": _values(F.softplus(branch.band_scales).clamp(max=2.0)),
        }
    gate = getattr(model, "phase_gate", None)
    out["phase_gate_alpha"] = Undefined(NO_PHASE) if gate is None else _values(gate.alpha)
    for name in ("dfsc_28", "dfsc_14"):
        block = getattr(model, name, None)
        if block is None or not block.use_cross_gating:
            reason = Undefined("model has no fusion block" if block is None else "fusion block has no cross gating")
            out[name] = {"gamma_s": reason, "gamma_f": reason}
        else:
            out[name] = {
                "gamma_s": _values(block.gamma_s.flatten()),
                "gamma_f": _values(block.gamma_f.flatten()),
            }
    return out


@ANALYSES.register("readout")
class Readout(ModelAnalysis):
    kind: Literal["readout"] = "readout"
    output_file: ClassVar[str | None] = "readout.json"

    def run(self, predictor: Predictor, contexts: Sequence[SampleContext]) -> dict[str, Any]:
        return intrinsic_readout(predictor.model)
