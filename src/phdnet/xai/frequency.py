"""Causal effect of the block-DCT bands: remove one band from the model input and rescore."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import torch

from phdnet.xai.context import ANALYSES, NO_FREQUENCY, ModelParts, Predictor, SampleAnalysis, SampleContext

# Bands of the u + v index of an 8x8 block; the DC term (0) is never removed.
BANDS = {"low": (1, 3), "mid": (4, 8), "high": (9, 14)}


def band_keep_mask(band: str) -> torch.Tensor:
    low, high = BANDS[band]
    u, v = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
    return torch.from_numpy((~((u + v >= low) & (u + v <= high))).astype(np.float32))


def dct_band_causality(predictor: Predictor, rgb: torch.Tensor, phase_map: torch.Tensor | None = None) -> dict[str, Any]:
    clean = float(predictor.probabilities(rgb, qpc_map=phase_map)[0])
    with torch.no_grad():
        blocks = predictor.model.preprocessor.block_dct(rgb)
    out: dict[str, Any] = {"clean_prob": clean, "masked_probs": {}}
    for band in BANDS:
        keep = band_keep_mask(band).to(device=blocks.device, dtype=blocks.dtype)
        masked = float(predictor.probabilities(rgb, qpc_map=phase_map, dct_blocks=blocks * keep)[0])
        out["masked_probs"][band] = masked
        out[f"delta_{band}"] = clean - masked
        out[f"abs_delta_{band}"] = abs(clean - masked)
    return out


@ANALYSES.register("dct_bands")
class DctBands(SampleAnalysis):
    kind: Literal["dct_bands"] = "dct_bands"

    def unavailable(self, parts: ModelParts) -> str | None:
        if parts.frequency is None:
            return NO_FREQUENCY
        return None if parts.frequency == "lfg" else f"the {parts.frequency} frequency branch does not read block DCT coefficients"

    def __call__(self, context: SampleContext) -> dict[str, Any]:
        return dct_band_causality(context.predictor, context.rgb, context.phase_map)
