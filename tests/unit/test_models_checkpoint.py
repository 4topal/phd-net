from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from phdnet.models import Meso4Config, ModelConfig, build_model
from phdnet.models.checkpoint import load_checkpoint, save_checkpoint

LEGACY_ARGS = {"model": "phdnet", "ablation": "full", "freq_drop_prob": 0.2, "disable_her": False,
               "disable_edge_guide": False}


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return build_model(ModelConfig().weights_from_file()).eval()


def legacy_payload(state, **changes):
    return {"model_state_dict": state, "args": LEGACY_ARGS, "ablation_mode": "full", "epoch": 3,
            "optimizer_state_dict": {}, "ema_state_dict": None, **changes}


def same_state(a, b):
    left, right = a.state_dict(), b.state_dict()
    assert list(left) == list(right)
    assert all(torch.equal(left[key], right[key]) for key in left)


def test_round_trip(tmp_path, model):
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, meta={"epoch": 7, "note": "x"})
    loaded = load_checkpoint(path)
    assert loaded.config == model.config and loaded.meta == {"epoch": 7, "note": "x"}
    assert not loaded.model.training
    same_state(loaded.model, model)
    assert not list(tmp_path.glob("*.tmp"))


def test_meso4_round_trip(tmp_path):
    meso = build_model(Meso4Config())
    save_checkpoint(tmp_path / "meso.pt", meso)
    loaded = load_checkpoint(tmp_path / "meso.pt")
    assert loaded.config == Meso4Config()
    same_state(loaded.model, meso)


def test_legacy_checkpoint(tmp_path, model):
    torch.save(legacy_payload(model.state_dict()), tmp_path / "old.pt")
    loaded = load_checkpoint(tmp_path / "old.pt")
    assert loaded.meta["epoch"] == 3 and "optimizer_state_dict" not in loaded.meta
    same_state(loaded.model, model)


@pytest.mark.parametrize("damage", ["missing", "extra"])
def test_state_dict_must_match_exactly(tmp_path, model, damage):
    state = dict(model.state_dict())
    if damage == "missing":
        del state["classifier.1.weight"]
    else:
        state["classifier.9.weight"] = torch.zeros(1)
    torch.save(legacy_payload(state), tmp_path / "bad.pt")
    with pytest.raises(RuntimeError, match="Missing key|Unexpected key"):
        load_checkpoint(tmp_path / "bad.pt")


def test_incomplete_or_contradicting_files_are_rejected(tmp_path, model):
    torch.save(model.state_dict(), tmp_path / "bare.pt")
    with pytest.raises(ValueError, match="model_state_dict"):
        load_checkpoint(tmp_path / "bare.pt")
    torch.save(legacy_payload(model.state_dict(), ablation_mode="no_dfsc"), tmp_path / "conflict.pt")
    with pytest.raises(ValueError, match="contradicts"):
        load_checkpoint(tmp_path / "conflict.pt")


@dataclass
class NotPlain:
    value: int = 1


def test_meta_the_safe_loader_rejects_fails_at_save_time(tmp_path, model):
    with pytest.raises(Exception, match="Weights only"):
        save_checkpoint(tmp_path / "m.pt", model, meta={"obj": NotPlain()})
    assert not list(tmp_path.iterdir())
