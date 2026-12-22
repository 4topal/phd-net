"""Every trained src_v3 run must load strictly and behave exactly as under evaluate_v3."""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"  # load_model_v3 builds a pretrained backbone first

import huggingface_hub.constants
import pytest
import torch

from phdnet.models.checkpoint import load_checkpoint
from phdnet.paths import outputs_root
from src_v3.evaluate_v3 import load_model_v3

huggingface_hub.constants.HF_HUB_OFFLINE = True

ABLATIONS = outputs_root() / "ablations"
RUNS = sorted(p for p in ABLATIONS.glob("*/seed*") if p.is_dir() and p.parent.name != "_archive")
FILES = [run / name for run in RUNS for name in ("best_cls.pt", "best_staged.pt")
         if name == "best_cls.pt" or (run / name).is_file()]

if not FILES:
    pytest.skip(f"no trained runs under {ABLATIONS}", allow_module_level=True)


@pytest.fixture(scope="module", autouse=True)
def deterministic():
    previous = torch.are_deterministic_algorithms_enabled(), torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    # run_all.sh runs parts side by side; the default of one thread per core then thrashes.
    torch.set_num_threads(4)
    yield
    torch.use_deterministic_algorithms(previous[0])
    torch.set_num_threads(previous[1])


@pytest.fixture(scope="module")
def batch():
    return torch.rand(2, 3, 224, 224, generator=torch.Generator().manual_seed(3))


def test_all_runs_are_found():
    assert len(RUNS) == 20


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.relative_to(ABLATIONS).as_posix())
def test_checkpoint_matches_evaluate_v3(path, batch):
    loaded = load_checkpoint(path)
    reference, info = load_model_v3("phdnet", loaded.meta["ablation_mode"], str(path), "cpu")
    assert not info["missing_keys"] and not info["unexpected_keys"]
    old_state, new_state = reference.state_dict(), loaded.model.state_dict()
    assert list(old_state) == list(new_state)
    assert all(torch.equal(old_state[k], new_state[k]) for k in old_state)
    with torch.no_grad():
        old, new = reference(batch), loaded.model(batch)
    for key in ("logits", "embedding", "mask_logits", "her_global", "fused_14", "pooled"):
        value = getattr(new, key)
        if old[key] is None:
            assert value is None, key
        else:
            assert torch.equal(value, old[key]), key
