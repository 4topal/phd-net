"""Shared neck, contrastive projection and binary classifier."""

from __future__ import annotations

import torch.nn as nn

NECK_DIM = 256


def build_neck(in_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, NECK_DIM, bias=False),
        nn.BatchNorm1d(NECK_DIM),
        nn.SiLU(inplace=True),
    )


def build_contrastive_head(embed_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(NECK_DIM, NECK_DIM, bias=False),
        nn.BatchNorm1d(NECK_DIM),
        nn.SiLU(inplace=True),
        nn.Linear(NECK_DIM, embed_dim, bias=True),
    )


def build_classifier(dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(NECK_DIM, 128),
        nn.SiLU(inplace=True),
        nn.Linear(128, 1),
    )
