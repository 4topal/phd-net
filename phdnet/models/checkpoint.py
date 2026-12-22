"""Loading of ``src_v3`` training checkpoints and the phdnet checkpoint format.

Both are read with ``torch.load(weights_only=True)`` and loaded with ``strict=True``; there is
no key guessing and no partial loading.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from phdnet.models.config import (
    AnyModelConfig,
    ClassicalConfig,
    FusionConfig,
    LFGConfig,
    Meso4Config,
    ModelConfig,
    parse_model_config,
)
from phdnet.models.registry import build_model

FORMAT_NAME = "phdnet-checkpoint"
FORMAT_VERSION = 1
_TRAINING_STATE_KEYS = ("model_state_dict", "ema_state_dict", "optimizer_state_dict")

# What each ``--ablation`` mode of src/phasefreq_net.py changes relative to the full model.
_LEGACY_MODES: dict[str, dict[str, Any]] = {
    "full": {},
    "no_ccm": {},  # a loss setting: the network is the full one
    "no_qpc": {"phase": None},
    "monochrome_pc": {"phase": "monochrome"},
    "no_lfg": {"frequency": None},
    "classical_freq": {"frequency": ClassicalConfig()},
    "no_dfsc": {"fusion": FusionConfig(cross_gating=False)},
    "baseline": {"phase": None, "frequency": None, "fusion": None, "contrastive": None, "localization": None},
}


@dataclass
class LoadedCheckpoint:
    model: nn.Module
    config: AnyModelConfig
    meta: dict[str, Any]


def config_from_legacy(args: Mapping[str, Any], ablation_mode: str) -> AnyModelConfig:
    """Model config of a ``train_v3`` run, from its stored command line arguments.

    ``pretrained`` is False because the weights come from the checkpoint file.
    """
    family = args["model"]
    if family == "meso4":
        return Meso4Config()
    if family != "phdnet":
        raise ValueError(f"unknown legacy model '{family}'")
    if ablation_mode not in _LEGACY_MODES:
        raise ValueError(f"unknown ablation mode '{ablation_mode}'; known: {', '.join(sorted(_LEGACY_MODES))}")
    parts: dict[str, Any] = {"frequency": LFGConfig(), **_LEGACY_MODES[ablation_mode]}
    # As in src, each flag only matters when the part it modifies exists.
    if isinstance(parts["frequency"], LFGConfig):
        parts["frequency"] = LFGConfig(freq_drop_prob=args["freq_drop_prob"], disable_her=args["disable_her"])
    base = ModelConfig().weights_from_file()
    fields: dict[str, Any] = {name: getattr(base, name) for name in ModelConfig.model_fields}
    fields.update(parts)
    if fields["localization"] is not None:
        fields["localization"] = fields["localization"].model_copy(
            update={"edge_guide": not args["disable_edge_guide"]}
        )
    return ModelConfig(**fields)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> LoadedCheckpoint:
    """Return the model in eval mode with its config and the remaining checkpoint metadata."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or "model_state_dict" not in data:
        raise ValueError(f"{path} is not a training checkpoint: no 'model_state_dict'")
    if "format" in data:
        config, meta = _read_current(data, path)
    else:
        config, meta = _read_legacy(data, path)
    model = build_model(config.weights_from_file())
    model.load_state_dict(data["model_state_dict"], strict=True)
    model.config = config
    return LoadedCheckpoint(model=model.to(device).eval(), config=config, meta=meta)


def save_checkpoint(path: str | Path, model: nn.Module, meta: Mapping[str, Any] | None = None) -> None:
    """Atomically write ``model`` with its resolved config; ``meta`` must be plain data."""
    target = Path(path)
    payload = {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "model_config": model.config.model_dump(mode="json"),
        "model_state_dict": model.state_dict(),
        "meta": dict(meta or {}),
    }
    tmp = target.with_name(target.name + ".tmp")
    torch.save(payload, tmp)
    try:
        # Fail at save time, not months later, if meta holds objects the safe loader rejects.
        torch.load(tmp, map_location="cpu", weights_only=True)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _read_current(data: dict[str, Any], path: str | Path) -> tuple[AnyModelConfig, dict[str, Any]]:
    if data["format"] != FORMAT_NAME or data.get("version") != FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported checkpoint format {data['format']!r} v{data.get('version')!r}")
    return parse_model_config(data["model_config"]), dict(data["meta"])


def _read_legacy(data: dict[str, Any], path: str | Path) -> tuple[AnyModelConfig, dict[str, Any]]:
    missing = [key for key in ("args", "ablation_mode") if key not in data]
    if missing:
        raise ValueError(f"{path}: legacy checkpoint lacks {', '.join(missing)}")
    args, mode = data["args"], data["ablation_mode"]
    if args.get("ablation", mode) != mode:
        raise ValueError(f"{path}: ablation_mode '{mode}' contradicts args.ablation '{args['ablation']}'")
    meta = {key: value for key, value in data.items() if key not in _TRAINING_STATE_KEYS}
    return config_from_legacy(args, mode), meta
