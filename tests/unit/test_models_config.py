from __future__ import annotations

from pathlib import Path

import pytest

from phdnet.config import ConfigError, load_config, validate_config
from phdnet.losses import LossConfig
from phdnet.models import Meso4Config, ModelConfig, parse_model_config
from phdnet.models.checkpoint import config_from_legacy

CONFIGS = Path(__file__).resolve().parents[2] / "configs"
LEGACY_ARGS = {"model": "phdnet", "freq_drop_prob": 0.2, "disable_her": False, "disable_edge_guide": False}
BASELINE = {"phase": None, "frequency": None, "fusion": None, "contrastive": None, "localization": None}


def model_yaml(name: str):
    return parse_model_config(load_config(CONFIGS / "model" / f"{name}.yaml"))


def test_every_model_yaml_resolves_and_is_listed():
    names = {path.stem for path in (CONFIGS / "model").glob("*.yaml")}
    assert names == {
        "full", "no_qpc", "no_lfg", "no_dfsc", "classical_freq", "monochrome_pc",
        "no_freqdrop", "no_her", "no_edge_guide", "baseline", "meso4",
    }
    for name in names:
        model_yaml(name)


@pytest.mark.parametrize(
    ("name", "mode", "flags"),
    [
        ("full", "full", {}),
        ("no_qpc", "no_qpc", {}),
        ("no_lfg", "no_lfg", {}),
        ("no_dfsc", "no_dfsc", {}),
        ("classical_freq", "classical_freq", {}),
        ("monochrome_pc", "monochrome_pc", {}),
        ("baseline", "baseline", {}),
        ("no_freqdrop", "full", {"freq_drop_prob": 0.0}),
        ("no_her", "full", {"disable_her": True}),
        ("no_edge_guide", "full", {"disable_edge_guide": True}),
    ],
)
def test_yaml_matches_the_legacy_mapping(name, mode, flags):
    assert model_yaml(name).weights_from_file() == config_from_legacy({**LEGACY_ARGS, **flags}, mode)


def test_no_ccm_is_the_full_network_and_meso4_maps_to_its_own_config():
    assert config_from_legacy(LEGACY_ARGS, "no_ccm") == config_from_legacy(LEGACY_ARGS, "full")
    assert config_from_legacy({**LEGACY_ARGS, "model": "meso4"}, "full") == Meso4Config()


def test_legacy_mapping_rejects_unknown_values():
    with pytest.raises(ValueError, match="unknown ablation mode"):
        config_from_legacy(LEGACY_ARGS, "no_such")
    with pytest.raises(ValueError, match="unknown legacy model"):
        config_from_legacy({**LEGACY_ARGS, "model": "xception"}, "full")
    with pytest.raises(KeyError):
        config_from_legacy({"model": "phdnet"}, "full")


@pytest.mark.parametrize(
    "change",
    [
        {"fusion": None},  # frequency without fusion
        {**BASELINE, "frequency": {"kind": "lfg"}},
        {**BASELINE, "localization": {}},
        {**BASELINE, "phase": "quaternion"},
        {"localization": None},
        {"contrastive": None},
        {"phase": "octonion"},
        {"frequency": {"kind": "classical", "disable_her": True}},
        {"frequency": {"kind": "wavelet"}},
        {"frequency": {"kind": "lfg", "low_max": 9, "mid_max": 8}},
        {"backbone": {"name": "resnet18"}},
        {"unknown_key": 1},
    ],
)
def test_rejected_combinations(change):
    with pytest.raises(ConfigError):
        parse_model_config({"kind": "phdnet", **change})


def test_kind_is_required_and_known():
    with pytest.raises(ConfigError, match="kind"):
        parse_model_config({})
    with pytest.raises(KeyError, match="available"):
        parse_model_config({"kind": "xception"})
    assert parse_model_config({"kind": "phdnet"}) == ModelConfig()


def test_loss_yamls_resolve_to_the_ablation_weights():
    loaded = {p.stem: validate_config(LossConfig, load_config(p)) for p in (CONFIGS / "loss").glob("*.yaml")}
    assert set(loaded) == {"default", "no_ccm", "no_p7", "no_loc", "bce_dice", "baseline"}
    assert loaded["default"] == LossConfig()
    changed = {
        name: {k: v for k, v in cfg.model_dump().items() if v != getattr(LossConfig(), k)}
        for name, cfg in loaded.items()
    }
    assert changed["no_ccm"] == {"lambda_ccm": 0.0}
    assert changed["no_p7"] == {"lambda_rrr": 0.0, "lambda_weak_mask": 0.0}
    assert changed["no_loc"] == {"lambda_dice": 0.0, "lambda_rrr": 0.0, "lambda_weak_mask": 0.0}
    assert changed["bce_dice"] == {"loc_loss_mode": "bce_dice"}
    assert changed["baseline"] == {"lambda_dice": 0.0, "lambda_ccm": 0.0, "lambda_rrr": 0.0, "lambda_weak_mask": 0.0}


def test_unknown_localization_variant_is_rejected():
    with pytest.raises(ConfigError, match="loc_loss_mode"):
        validate_config(LossConfig, {"loc_loss_mode": "focal"})
