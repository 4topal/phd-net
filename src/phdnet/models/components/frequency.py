"""Frequency paths feeding the fusion blocks: learnable gate, classical descriptors, or zeros.

A path registers its modules directly on the host model, because the attribute names
(``freq_branch``, ``classical_extractor``, ``classical_proj_*``) are checkpoint keys.
"""

from __future__ import annotations

from typing import Any, Protocol

import torch
import torch.nn as nn

from phdnet.models.components.classical import ClassicalFrequencyExtractor
from phdnet.models.components.lfg import LearnableFreqGate
from phdnet.registry import Registry

CHANNELS_28 = 96
CHANNELS_14 = 160
_CLASSICAL_FEATURES = 91  # 64 radial FFT bins + 27 DCT band statistics


class FrequencyPath(Protocol):
    needs_dct_blocks: bool

    def attach(self, host: nn.Module) -> None: ...

    def __call__(
        self,
        host: nn.Module,
        rgb: torch.Tensor,
        dct_blocks: torch.Tensor | None,
        s_28: torch.Tensor,
        s_14: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(f_28, f_14, her_global)``."""
        ...


FREQUENCY_PATHS: Registry[type] = Registry("frequency path")


@FREQUENCY_PATHS.register("lfg")
class LearnableGatePath:
    needs_dct_blocks = True

    def __init__(self, config: Any) -> None:
        self.config = config

    def attach(self, host: nn.Module) -> None:
        host.freq_branch = LearnableFreqGate(
            in_channels=3,
            out_channels_28=CHANNELS_28,
            out_channels_14=CHANNELS_14,
            low_max=self.config.low_max,
            mid_max=self.config.mid_max,
            freq_drop_prob=self.config.freq_drop_prob,
            disable_her=self.config.disable_her,
        )

    def __call__(self, host, rgb, dct_blocks, s_28, s_14):
        f_28, f_14, stats = host.freq_branch(dct_blocks=dct_blocks)
        return f_28, f_14, stats["her_global"]


@FREQUENCY_PATHS.register("classical")
class ClassicalPath:
    needs_dct_blocks = False

    def __init__(self, config: Any) -> None:
        self.config = config

    def attach(self, host: nn.Module) -> None:
        host.classical_extractor = ClassicalFrequencyExtractor(low_max=self.config.low_max, mid_max=self.config.mid_max)
        host.classical_proj_28 = _projection(CHANNELS_28)
        host.classical_proj_14 = _projection(CHANNELS_14)

    def __call__(self, host, rgb, dct_blocks, s_28, s_14):
        features = host.classical_extractor(rgb)["combined_features"]
        f_28 = _spread(host.classical_proj_28(features), s_28)
        f_14 = _spread(host.classical_proj_14(features), s_14)
        return f_28, f_14, s_28.new_zeros(rgb.shape[0])


@FREQUENCY_PATHS.register("zero")
class ZeroPath:
    """Fusion stays in place but receives no frequency information (``frequency: null``)."""

    needs_dct_blocks = False

    def __init__(self, config: Any = None) -> None:
        self.config = config

    def attach(self, host: nn.Module) -> None:
        pass

    def __call__(self, host, rgb, dct_blocks, s_28, s_14):
        b = rgb.shape[0]
        f_28 = s_28.new_zeros(b, CHANNELS_28, s_28.shape[2], s_28.shape[3])
        f_14 = s_14.new_zeros(b, CHANNELS_14, s_14.shape[2], s_14.shape[3])
        return f_28, f_14, s_28.new_zeros(b)


def _projection(channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(_CLASSICAL_FEATURES, channels, bias=False),
        nn.BatchNorm1d(channels),
        nn.SiLU(inplace=True),
    )


def _spread(vector: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Broadcast a per-image vector over the spatial grid of ``like``."""
    return vector.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, like.shape[2], like.shape[3]).contiguous()
