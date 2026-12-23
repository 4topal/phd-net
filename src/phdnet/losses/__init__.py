"""Loss terms of PHD-Net and their weighted combination."""

from phdnet.losses.composite import CompositeLoss, LossResult
from phdnet.losses.config import LossConfig

__all__ = ["LossConfig", "CompositeLoss", "LossResult"]
