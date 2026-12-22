from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"

import cv2
import numpy as np
import pytest
import torch

from phdnet.config import ConfigError
from phdnet.eval.scorer import ConstantMaskScorer, ModelScorer, parse_scorer, sigmoid_float32
from phdnet.models import ModelConfig, build_model


@pytest.fixture(scope="module")
def scorer():
    torch.manual_seed(0)
    return ModelScorer(build_model(ModelConfig().weights_from_file()), "cpu")


@pytest.fixture(scope="module")
def batch():
    return torch.rand(2, 3, 224, 224, generator=torch.Generator().manual_seed(1))


def test_model_scorer_contract(scorer, batch):
    out = scorer.score(batch, with_mask=True)
    assert out.logit.shape == (2,) and out.logit.dtype == np.float32
    assert out.mask_prob.shape == (2, 224, 224) and out.mask_prob.dtype == np.float32
    assert 0.0 <= out.mask_prob.min() <= out.mask_prob.max() <= 1.0
    assert out.embedding.shape == (2, 128) and out.her.shape == (2,)
    with torch.no_grad():
        direct = scorer.model(batch)
    assert np.array_equal(out.logit, direct.logits.numpy().reshape(-1))
    assert np.array_equal(out.embedding, direct.embedding.numpy())
    assert np.array_equal(out.mask_prob, sigmoid_float32(direct.mask_logits[:, 0].numpy()))
    assert not scorer.model.training


def test_without_mask_the_logits_are_the_same(scorer, batch):
    with_mask, without = scorer.score(batch, True), scorer.score(batch, False)
    assert without.mask_prob is None and np.array_equal(with_mask.logit, without.logit)


def test_bf16(scorer, batch):
    fast = ModelScorer(scorer.model, "cpu", precision="bf16").score(batch, True)
    assert fast.logit.dtype == np.float32 and fast.mask_prob.dtype == np.float32


def test_score_image_matches_the_dataset_preprocessing(scorer, tmp_path):
    image = np.random.default_rng(0).integers(0, 256, (256, 256, 3), dtype=np.uint8)
    path = tmp_path / "face.png"
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    from_array, from_path = scorer.score_image(image), scorer.score_image(path)
    resized = cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    expected = scorer.score(torch.from_numpy(resized.transpose(2, 0, 1).copy())[None], True)
    assert np.array_equal(from_array.logit, expected.logit) and np.array_equal(from_path.logit, expected.logit)
    with pytest.raises(FileNotFoundError):
        scorer.score_image(tmp_path / "missing.png")


@pytest.mark.parametrize("bad", [torch.zeros(3, 224, 224), torch.zeros(1, 3, 8, 8, dtype=torch.uint8)])
def test_bad_batches_fail(scorer, bad):
    with pytest.raises(ValueError):
        scorer.score(bad, True)


def test_constant_mask_scorer(batch):
    mask = np.linspace(0, 1, 224 * 224, dtype=np.float32).reshape(224, 224)
    scorer = ConstantMaskScorer(mask)
    out = scorer.score(batch, True)
    assert np.array_equal(out.logit, np.zeros(2, np.float32))
    assert np.array_equal(out.mask_prob[0], mask) and np.array_equal(out.mask_prob[1], mask)
    assert out.embedding is None and out.her is None
    assert scorer.score(batch, False).mask_prob is None
    with pytest.raises(ValueError, match="constant mask"):
        scorer.score(torch.zeros(1, 3, 64, 64), True)
    with pytest.raises(ValueError):
        ConstantMaskScorer(mask * 2)


@pytest.mark.parametrize("data", [{}, {"kind": "nope"}, {"kind": "checkpoint"}, {"kind": "constant_mask", "x": 1}])
def test_bad_scorer_configs(data):
    with pytest.raises((ConfigError, KeyError)):
        parse_scorer(data)
