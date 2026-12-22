from __future__ import annotations

import math

import pytest
import torch

from phdnet.losses import CompositeLoss, LossConfig
from phdnet.losses.attribution import AttributionMap
from phdnet.models import ModelOutput

ALL_TERMS = {"bce", "ccm", "localization", "rrr", "weak_mask"}
HEAD = torch.nn.Linear(8, 1)


def make_outputs(n: int = 4, grad: bool = True) -> ModelOutput:
    torch.manual_seed(0)
    fused = torch.randn(n, 8, 14, 14, requires_grad=grad)
    pooled = fused.mean(dim=(2, 3))
    return ModelOutput(
        logits=HEAD(pooled),
        embedding=torch.randn(n, 6, requires_grad=grad),
        mask_logits=torch.randn(n, 1, 32, 32, requires_grad=grad),
        fused_14=fused,
        pooled=pooled,
    )


def make_targets(labels, has, positive=True):
    n = len(labels)
    masks = torch.zeros(n, 1, 32, 32)
    if positive:
        for i in range(n):
            if labels[i] == 1 and has[i]:
                masks[i, :, 8:20, 8:20] = 1.0
    return {"mask_targets": masks, "has_mask": torch.tensor(has)}


def run(labels, has, positive=True, config=LossConfig(), **kwargs):
    y = torch.tensor(labels, dtype=torch.float32)
    return CompositeLoss(config)(make_outputs(len(labels)), y, **make_targets(labels, has, positive), **kwargs)


def test_mixed_batch_evaluates_every_term():
    result = run([0, 0, 1, 1], [True, True, True, False], is_sbi=torch.tensor([False, False, True, False]))
    assert result.evaluated == ALL_TERMS
    assert torch.isfinite(result.total)
    result.total.backward()


@pytest.mark.parametrize(
    ("labels", "has", "positive", "expected"),
    [
        ([0, 0, 1, 1], [True, True, True, True], False, {"bce", "ccm", "localization"}),  # no positive masks
        ([1, 1, 1, 1], [True, True, False, False], True, ALL_TERMS),  # no reals
        ([0, 0, 0, 0], [True, True, True, True], True, {"bce", "ccm", "localization"}),  # no fakes
        ([0, 0, 1, 1], [False, False, False, False], True, {"bce", "ccm", "weak_mask"}),
    ],
)
def test_edge_batches(labels, has, positive, expected):
    result = run(labels, has, positive)
    assert result.evaluated == expected
    assert math.isfinite(result.total.item())
    assert (result.parts["localization"] is None) == ("localization" not in expected)
    assert result.parts["rrr"] is not None and result.parts["weak_mask"] is not None


def test_loc_only_uses_the_classifier_and_skips_classification_terms():
    result = run([0, 1, 1, 1], [True, True, False, False], loc_only=True, classifier=HEAD)
    assert result.evaluated == {"localization", "weak_mask"}
    assert result.parts["bce"] == 0.0 and result.parts["rrr"] == 0.0


def test_nothing_to_evaluate_gives_zero():
    out = make_outputs(2)
    result = CompositeLoss(LossConfig())(out, torch.zeros(2), loc_only=True)
    assert result.total.item() == 0.0 and not result.evaluated


def test_scales_multiply_single_terms():
    batch = ([0, 0, 1, 1], [True, True, True, False])
    base, scaled = run(*batch), run(*batch, scales={"ccm": 0.0})
    difference = base.total.item() - scaled.total.item()
    assert difference == pytest.approx(0.15 * base.parts["ccm"], abs=1e-5)
    assert scaled.parts["ccm"] == base.parts["ccm"]
    assert torch.equal(run(*batch, scales={"ccm": 1.0}).total, base.total)
    with pytest.raises(KeyError, match="unknown loss terms"):
        run(*batch, scales={"cmm": 1.0})


def test_attribution_is_computed_once(monkeypatch):
    calls = []
    original = AttributionMap._compute
    monkeypatch.setattr(AttributionMap, "_compute", lambda self: calls.append(1) or original(self))
    run([0, 0, 1, 1], [True, True, True, False])
    assert len(calls) == 1


def test_missing_embedding_is_an_error_only_when_ccm_has_weight():
    out = ModelOutput(logits=torch.zeros(2, 1))
    labels = torch.tensor([0.0, 1.0])
    with pytest.raises(ValueError, match="no embedding"):
        CompositeLoss(LossConfig())(out, labels)
    assert CompositeLoss(LossConfig(lambda_ccm=0.0))(out, labels).evaluated == {"bce"}
