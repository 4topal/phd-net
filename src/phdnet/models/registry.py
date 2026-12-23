from __future__ import annotations

from collections.abc import Callable

import torch.nn as nn

from phdnet.models.config import ModelConfig
from phdnet.models.phdnet import PHDNet
from phdnet.registry import Registry

MODEL_BUILDERS: Registry[Callable[..., nn.Module]] = Registry("model builder")
MODEL_BUILDERS.register("phdnet")(PHDNet)


def build_model(config: ModelConfig) -> nn.Module:
    return MODEL_BUILDERS.get(config.kind)(config)
