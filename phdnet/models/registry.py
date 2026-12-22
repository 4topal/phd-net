from __future__ import annotations

from collections.abc import Callable

import torch.nn as nn

from phdnet.models.config import AnyModelConfig
from phdnet.models.meso4 import Meso4Model
from phdnet.models.phdnet import PHDNet
from phdnet.registry import Registry

MODEL_BUILDERS: Registry[Callable[..., nn.Module]] = Registry("model builder")
MODEL_BUILDERS.register("phdnet")(PHDNet)
MODEL_BUILDERS.register("meso4")(Meso4Model)


def build_model(config: AnyModelConfig) -> nn.Module:
    return MODEL_BUILDERS.get(config.kind)(config)
