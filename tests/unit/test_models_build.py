from __future__ import annotations

from pathlib import Path

import pytest
import timm
import torch

from phdnet.config import load_config
from phdnet.models import ModelConfig, build_model, parse_model_config
from phdnet.models.components.frequency import FREQUENCY_PATHS
from phdnet.models.components.phase import PHASE_ESTIMATORS
from phdnet.models.registry import MODEL_BUILDERS

MODEL_DIR = Path(__file__).resolve().parents[2] / "configs" / "model"
NAMES = sorted(path.stem for path in MODEL_DIR.glob("*.yaml"))


@pytest.fixture(scope="module")
def batch():
    torch.manual_seed(0)
    return torch.rand(2, 3, 224, 224)


@pytest.mark.parametrize("name", NAMES)
def test_output_shapes(name, batch):
    config = parse_model_config(load_config(MODEL_DIR / f"{name}.yaml")).weights_from_file()
    model = build_model(config).eval()
    with torch.no_grad():
        out = model(batch)
        unmasked = model(batch, compute_mask=False)
    assert out.logits.shape == (2, 1)
    assert unmasked.mask_logits is None
    if name == "meso4":
        assert all(v is None for v in (out.embedding, out.mask_logits, out.her_global, out.fused_14, out.pooled))
        return
    baseline = name == "baseline"
    assert out.embedding.shape == (2, 256 if baseline else 128)
    assert out.pooled.shape == (2, out.fused_14.shape[1])
    assert out.her_global.shape == (2,)
    assert out.fused_14.shape[-2:] == (14, 14)
    if baseline:
        assert out.mask_logits is None
    else:
        assert out.mask_logits.shape == (2, 1, 224, 224)
    assert torch.equal(model.classify_from_pooled(out.pooled), out.logits)


def test_precomputed_inputs_match_internal_ones(batch):
    model = build_model(ModelConfig().weights_from_file()).eval()
    with torch.no_grad():
        internal = model(batch)
        given = model(batch, qpc_map=model.preprocessor.qpc(batch), dct_blocks=model.preprocessor.block_dct(batch))
    assert torch.equal(internal.logits, given.logits)
    assert torch.equal(internal.mask_logits, given.mask_logits)


def test_pretrained_failure_raises_instead_of_using_random_weights(monkeypatch):
    calls = []

    def fail(name, **kwargs):
        calls.append(kwargs["pretrained"])
        raise OSError("weights unavailable")

    monkeypatch.setattr(timm, "create_model", fail)
    with pytest.raises(OSError, match="weights unavailable"):
        build_model(ModelConfig())
    assert calls == [True]


def test_registries_list_the_parts():
    assert MODEL_BUILDERS.names() == ["meso4", "phdnet"]
    assert PHASE_ESTIMATORS.names() == ["monochrome", "quaternion"]
    assert FREQUENCY_PATHS.names() == ["classical", "lfg", "zero"]
    with pytest.raises(KeyError, match="available"):
        MODEL_BUILDERS.get("xception")
