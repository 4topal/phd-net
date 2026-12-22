"""Meso-4 comparison baseline, exposed with the common model interface."""

from __future__ import annotations

import torch
import torch.nn as nn

from phdnet.models.config import Meso4Config
from phdnet.models.output import ModelOutput


def _conv_block(in_ch: int, out_ch: int, kernel: int, pool: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2, bias=True),
        nn.ReLU(inplace=True),
        nn.BatchNorm2d(out_ch),
        nn.MaxPool2d(kernel_size=pool, stride=pool),
    )


class Meso4Net(nn.Module):
    def __init__(self, image_size: int = 224, dropout: float = 0.5) -> None:
        super().__init__()
        self.conv1 = _conv_block(3, 8, 3, 2)
        self.conv2 = _conv_block(8, 8, 5, 2)
        self.conv3 = _conv_block(8, 16, 5, 2)
        self.conv4 = _conv_block(16, 16, 5, 4)
        flat_dim = 16 * (image_size // 32) ** 2
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(flat_dim, 16),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.conv4(self.conv3(self.conv2(self.conv1(x)))))


class Meso4Model(nn.Module):
    """Wrapper whose ``meso.`` prefix is part of the checkpoint keys written by training."""

    def __init__(self, config: Meso4Config) -> None:
        super().__init__()
        self.config = config
        self.meso = Meso4Net(config.image_size, config.dropout)

    def forward(
        self,
        rgb: torch.Tensor,
        qpc_map: torch.Tensor | None = None,
        dct_blocks: torch.Tensor | None = None,
        compute_mask: bool = True,
    ) -> ModelOutput:
        return ModelOutput(logits=self.meso(rgb).float())
