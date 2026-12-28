"""CAMs on the 14x14 fused features and the spatial/frequency gradient share (PHDA).

Everything comes from one forward and one backward pass of the fake logit.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from phdnet.registry import Registry

if TYPE_CHECKING:
    from phdnet.xai.context import Predictor

SIZE = 224
_FLAT = 1e-8

# (activation [1, C, h, w], gradient [1, C, h, w]) -> map [1, h, w]
CamFunction = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
CAMS: Registry[CamFunction] = Registry("CAM method")


@CAMS.register("layercam")
def layercam(act: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    return torch.relu(torch.relu(grad) * act).sum(dim=1)


@CAMS.register("gradcam")
def gradcam(act: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    return torch.relu((grad.mean(dim=(2, 3), keepdim=True) * act).sum(dim=1))


@CAMS.register("gradcampp")
def gradcampp(act: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    """Chattopadhay et al. 2018. The reference summed ``g**3`` over all positions in the denominator of alpha;
    the published formula uses ``g**3`` of the position itself. Intentional difference.

    alpha = g^2 / (2 g^2 + g^3 S) is evaluated as 1 / (2 + g S): with g around 1e-4, an epsilon added to the
    first form is as large as g^2 and suppresses the channels with small gradients.
    """
    sum_act = act.sum(dim=(2, 3), keepdim=True)
    denominator = 2.0 + grad * sum_act
    alpha = torch.where((grad > 0) & (denominator != 0), 1.0 / denominator, torch.zeros_like(grad))
    weights = (alpha * torch.relu(grad)).sum(dim=(2, 3), keepdim=True)
    return torch.relu((weights * act).sum(dim=1))


def minmax_norm(values: np.ndarray) -> np.ndarray:
    """To [0, 1]; a flat map becomes all zeros, which :func:`is_flat` recognises."""
    a = np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lo, hi = float(a.min()), float(a.max())
    if hi - lo < _FLAT:
        return np.zeros_like(a)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def is_flat(values: np.ndarray) -> bool:
    """A flat map ranks no pixel above another, so measures of its shape are undefined."""
    return float(np.max(values)) - float(np.min(values)) < _FLAT


def upsample_norm(maps: torch.Tensor) -> np.ndarray:
    """[1, h, w] map to a normalised SIZE x SIZE array."""
    t = F.interpolate(maps[:1].detach().float()[None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    return minmax_norm(t[0, 0].cpu().numpy())


@dataclass(frozen=True)
class GradientShare:
    """Share of squared gradient at the last fusion block; None when the gradient is zero."""

    spatial: float | None
    spatial_map: np.ndarray
    frequency_map: np.ndarray


@dataclass(frozen=True)
class CleanForward:
    logit: float
    prob: float
    cams: dict[str, np.ndarray]
    mask_prob: np.ndarray | None = None  # [H, W]
    her: float | None = None
    phase_map: np.ndarray | None = None  # [C, H, W]
    share: GradientShare | None = None


@contextlib.contextmanager
def _fusion_inputs(predictor: Predictor, wanted: bool) -> Iterator[dict[str, torch.Tensor]]:
    """The two streams entering the last fusion block; ``ModelOutput`` does not carry them."""
    seen: dict[str, torch.Tensor] = {}
    handles = []
    if wanted:
        block = predictor.model.dfsc_14
        handles.append(block.register_forward_pre_hook(lambda _m, args: seen.__setitem__("spatial", args[0])))
        handles.append(block.freq_align.register_forward_hook(lambda _m, _a, out: seen.__setitem__("frequency", out)))
    try:
        yield seen
    finally:
        for handle in handles:
            handle.remove()


def _share(spatial_grad: torch.Tensor, frequency_grad: torch.Tensor) -> GradientShare:
    energies = [g.detach().float().pow(2).sum(dim=1) for g in (spatial_grad[:1], frequency_grad[:1])]
    spatial, frequency = (float(e.sum().item()) for e in energies)
    total = spatial + frequency
    return GradientShare(
        spatial=spatial / total if total > 1e-12 else None,
        spatial_map=upsample_norm(energies[0]),
        frequency_map=upsample_norm(energies[1]),
    )


def explain(
    predictor: Predictor,
    rgb: torch.Tensor,
    cam_names: Sequence[str],
    *,
    phase_map: torch.Tensor | None = None,
    details: bool = False,
) -> CleanForward:
    """CAMs of one image; ``details`` adds mask, HER, phase map and gradient share."""
    parts = predictor.parts
    wants_share = details and parts.fusion and parts.frequency is not None
    inputs = {} if phase_map is None else {"qpc_map": phase_map}
    with torch.enable_grad(), _fusion_inputs(predictor, wants_share) as streams:
        output = predictor.model(rgb.to(predictor.device), compute_mask=details and parts.mask_head, **inputs)
        if output.fused_14 is None:
            raise ValueError("the model returns no fused_14 features, so no CAM can be computed")
        targets = [output.fused_14]
        if wants_share:
            targets += [streams["spatial"], streams["frequency"]]
        grads = torch.autograd.grad(output.logits.sum(), targets)
    act, grad = output.fused_14.detach().float()[:1], grads[0].detach().float()[:1]
    with torch.no_grad():
        cams = {name: upsample_norm(CAMS.get(name)(act, grad)) for name in cam_names}
    logit = float(output.logits.detach().float().mean().item())
    prob = float(torch.sigmoid(torch.tensor(logit)).item())
    if not details:
        return CleanForward(logit=logit, prob=prob, cams=cams)
    mask_prob = None
    if output.mask_logits is not None:
        logits = output.mask_logits.detach().float()
        if logits.shape[-2:] != (SIZE, SIZE):
            logits = F.interpolate(logits, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        mask_prob = torch.sigmoid(logits[:1])[0, 0].cpu().numpy().astype(np.float32)
    # A model without a learnable branch returns zeros as HER; that is absence, not a value.
    her = float(output.her_global.detach().float().mean().item()) if parts.frequency == "lfg" else None
    return CleanForward(
        logit=logit,
        prob=prob,
        cams=cams,
        mask_prob=mask_prob,
        her=her,
        phase_map=None if phase_map is None else phase_map.detach().float()[0].cpu().numpy(),
        share=_share(grads[1], grads[2]) if wants_share else None,
    )
