"""XAI analyses on tiny linear models whose CAM, deletion curve and faithfulness are known."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from phdnet.config import ConfigError, validate_config
from phdnet.models import ModelConfig
from phdnet.models.components.dct import BlockDCT8x8
from phdnet.models.output import ModelOutput
from phdnet.xai.context import ModelParts, Predictor, SampleContext, SampleInfo, parse_analysis
from phdnet.xai.faithfulness import deletion_insertion, faithfulness_correlation, patch_irof
from phdnet.xai.frequency import dct_band_causality
from phdnet.xai.run import XaiConfig
from phdnet.xai.values import Undefined, to_json


class _MeanModel(nn.Module):
    """logit = gain * (mean pixel - 0.5); the "fused features" are the 16x16 block means."""

    def __init__(self, gain: float = 4.0) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.gain = gain

    def forward(self, rgb, compute_mask=True):
        fused = F.avg_pool2d(rgb, 16) * self.scale
        logits = self.gain * (fused.mean(dim=(1, 2, 3)) - 0.5)
        return ModelOutput(logits=logits[:, None], fused_14=fused)


class _LowBandModel(nn.Module):
    """Reads one low-frequency DCT coefficient only."""

    def __init__(self) -> None:
        super().__init__()
        self.preprocessor = nn.Module()
        self.preprocessor.block_dct = BlockDCT8x8()

    def forward(self, rgb, compute_mask=True, dct_blocks=None):
        if dct_blocks is None:
            dct_blocks = self.preprocessor.block_dct(rgb)
        return ModelOutput(logits=dct_blocks[..., 0, 1].mean(dim=(1, 2, 3))[:, None])


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _half_bright() -> torch.Tensor:
    rgb = torch.zeros(1, 3, 224, 224)
    rgb[..., :112] = 1.0
    return rgb


def _left_first() -> np.ndarray:
    cam = np.zeros((224, 224), dtype=np.float32)
    cam[:, :112] = 1.0
    return cam


def _context(model: nn.Module, rgb: torch.Tensor) -> SampleContext:
    info = SampleInfo(0, "real", 0, "v", 0, "processed:v.png")
    return SampleContext(Predictor(model, ModelParts(), batch_size=4), rgb, np.zeros((224, 224)), info, ("layercam", "gradcam", "gradcampp"), "layercam")


def test_cam_peaks_where_the_bright_block_is():
    rgb = torch.zeros(1, 3, 224, 224)
    rgb[..., 48:64, 80:96] = 1.0  # feature cell (3, 5)
    context = _context(_MeanModel(), rgb)
    for name, cam in context.clean.cams.items():
        y, x = np.unravel_index(int(cam.argmax()), cam.shape)
        assert (y // 16, x // 16) == (3, 5), name
        assert cam.max() == 1.0 and cam.min() == 0.0
    assert context.clean.prob == pytest.approx(_sigmoid(4.0 * (1 / 196 - 0.5)), rel=1e-6)
    assert context.clean.mask_prob is None and context.clean.her is None and context.clean.share is None


def test_deletion_and_insertion_curves():
    predictor = Predictor(_MeanModel(), ModelParts(), batch_size=2)
    out = deletion_insertion(predictor, _half_bright(), _left_first(), steps=2)
    mid = _sigmoid(0.0)
    np.testing.assert_allclose(out["del_curve"], [mid, _sigmoid(-1.0), mid], rtol=1e-6)
    np.testing.assert_allclose(out["ins_curve"], [mid, _sigmoid(1.0), mid], rtol=1e-6)
    assert out["del_auc"] == pytest.approx(0.5 * (mid + _sigmoid(-1.0)), rel=1e-6)
    assert out["ins_auc"] == pytest.approx(0.5 * (mid + _sigmoid(1.0)), rel=1e-6)


def test_faithfulness_is_one_for_the_true_attribution():
    predictor = Predictor(_MeanModel(gain=0.01), ModelParts(), batch_size=8)  # sigmoid is then linear
    rgb = torch.rand(1, 3, 224, 224, generator=torch.Generator().manual_seed(0))
    pixels = rgb[0].sum(dim=0)
    truth = (pixels - pixels.mean()).numpy()
    good = faithfulness_correlation(predictor, rgb, truth, n_subsets=8, grid=4)
    bad = faithfulness_correlation(predictor, rgb, -truth, n_subsets=8, grid=4)
    assert good["mu_f"] == pytest.approx(1.0, abs=1e-3) and bad["mu_f"] == pytest.approx(-1.0, abs=1e-3)


def test_irof_removes_the_most_important_patch_first():
    predictor = Predictor(_MeanModel(), ModelParts(), batch_size=8)
    out = patch_irof(predictor, _half_bright(), _left_first(), grid=2)
    # base colour 0.5: removing the two bright patches lowers the score, the two dark ones restore it
    expected = [_sigmoid(x) for x in (0.0, -0.5, -1.0, -0.5, 0.0)]
    np.testing.assert_allclose(out["curve"], expected, rtol=1e-6)
    auc = (expected[0] / 2 + sum(expected[1:4]) + expected[4] / 2) / 4
    assert out["del_patch_auc"] == pytest.approx(auc, rel=1e-6) and out["irof_score"] == pytest.approx(1 - auc, rel=1e-6)


def test_only_the_band_the_model_reads_has_an_effect():
    predictor = Predictor(_LowBandModel(), ModelParts(frequency="lfg"))
    out = dct_band_causality(predictor, _half_bright() * torch.linspace(0, 1, 224))
    assert out["masked_probs"]["low"] == 0.5 and out["abs_delta_low"] > 0.01
    assert out["delta_mid"] == 0.0 and out["delta_high"] == 0.0


def test_missing_parts_are_absent_with_a_reason():
    baseline = ModelParts.from_config(
        ModelConfig(phase=None, frequency=None, fusion=None, contrastive=None, localization=None)
    )
    assert baseline == ModelParts()
    assert parse_analysis({"kind": "phda"}).unavailable(baseline)
    assert parse_analysis({"kind": "dct_bands"}).unavailable(baseline)
    assert "block DCT" in parse_analysis({"kind": "dct_bands"}).unavailable(ModelParts(frequency="classical", fusion=True))
    assert parse_analysis({"kind": "phda"}).unavailable(ModelParts.from_config(ModelConfig())) is None

    context = _context(_MeanModel(), _half_bright())
    plain, reasons = to_json(parse_analysis({"kind": "anatomy"})(context))
    assert plain["her_global"] is None and reasons["her_global"] == "model has no frequency branch"
    assert plain["regions"]["eyes"]["qpc_ch2_dispersion"] is None
    assert plain["regions"]["eyes"]["mean_mask_prob"] is None and plain["regions"]["eyes"]["cam_energy_share"] > 0
    readout = parse_analysis({"kind": "readout"}).run(context.predictor, [context])
    assert isinstance(readout["phase_gate_alpha"], Undefined) and isinstance(readout["dfsc_14"]["gamma_s"], Undefined)


def test_a_flat_cam_gives_no_faithfulness_numbers():
    context = _context(_MeanModel(), torch.full((1, 3, 224, 224), 0.5))
    for kind, key in (("deletion_insertion", "del_auc"), ("faithfulness_correlation", "mu_f"), ("irof", "irof_score")):
        assert isinstance(parse_analysis({"kind": kind})(context)[key], Undefined), kind


def _config(**changes):
    data = {"checkpoint": "c.pt", "output": "o", "analyses": [{"kind": "method_agreement"}]}
    return validate_config(XaiConfig, {**data, **changes})


def test_config_validation():
    assert _config().per_group == 32
    for changes, message in (
        ({"analyses": [{"kind": "nope"}]}, "unknown analysis"),
        ({"analyses": [{"kind": "irof"}, {"kind": "irof", "grid": 4}]}, "appear once"),
        ({"analyses": [{"kind": "irof", "grid": 5}]}, "divide"),
        ({"analyses": [{"kind": "irof", "gird": 4}]}, "gird"),
        ({"analyses": []}, "analyses"),
        ({"primary_cam": "scorecam"}, "not in cams"),
        ({"cams": ["layercam", "scorecam"]}, "unknown CAM"),
        ({"typo": 1}, "typo"),
    ):
        with pytest.raises(ConfigError, match=message):
            _config(**changes)


def test_shipped_configs_are_valid():
    from phdnet.config import load_config
    from phdnet.paths import project_root

    for name, per_group in (("default", 32), ("quick", 2)):
        data = load_config(project_root() / "configs" / "xai" / f"{name}.yaml", ["checkpoint=c.pt", "output=o"])
        config = validate_config(XaiConfig, data)
        assert config.per_group == per_group and len(config.analyses) == 11
        assert config.batch_size <= 16
