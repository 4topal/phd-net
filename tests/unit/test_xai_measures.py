"""XAI measures that need no model: hand-checkable maps, regions, aggregation and frame selection."""

from __future__ import annotations

import random

import numpy as np
import pytest

from phdnet.data.schema import FrameRecord
from phdnet.eval.perturb import parse_perturbation
from phdnet.xai.agreement import dice, iou, pair_metrics, top20_iou, top_mask
from phdnet.xai.alignment import cam_alignment
from phdnet.xai.anatomy import BACKGROUND, FACE_REGIONS, energy_share, region_mask
from phdnet.xai.cam import CAMS, is_flat, minmax_norm
from phdnet.xai.frequency import BANDS, band_keep_mask
from phdnet.xai.sampling import select_frames
from phdnet.xai.stability import DEFAULT_PERTURBATIONS
from phdnet.xai.values import ALL_FAKES, Undefined, aggregate, summarise, to_json


def _ramp() -> np.ndarray:
    return minmax_norm(np.arange(224 * 224).reshape(224, 224))


def test_agreement_of_identical_and_opposite_maps():
    ramp = _ramp()
    same = pair_metrics(ramp, ramp)
    assert same["pearson"] == pytest.approx(1.0) and same["spearman"] == pytest.approx(1.0)
    assert same["ssim"] == pytest.approx(1.0) and same["top20_iou"] == 1.0
    opposite = pair_metrics(ramp, 1.0 - ramp)
    assert opposite["pearson"] == pytest.approx(-1.0) and opposite["spearman"] == pytest.approx(-1.0)
    assert opposite["top20_iou"] == 0.0 and opposite["ssim"] < 0.5


def test_flat_maps_give_no_agreement_value():
    flat = np.zeros((224, 224), dtype=np.float32)
    against_ramp = pair_metrics(flat, _ramp())
    for name in ("pearson", "spearman", "top20_iou"):
        assert isinstance(against_ramp[name], Undefined), name
    assert isinstance(against_ramp["ssim"], float)  # defined as long as one map has structure
    assert isinstance(pair_metrics(flat, flat)["ssim"], Undefined)
    assert isinstance(top20_iou(flat, flat), Undefined)


def test_overlap_of_binary_maps():
    a, b = np.zeros(10, bool), np.zeros(10, bool)
    a[:4], b[2:6] = True, True
    assert iou(a, b) == pytest.approx(2 / 6) and dice(a, b) == pytest.approx(0.5)
    assert isinstance(iou(a[6:], b[6:]), Undefined) and isinstance(dice(a[6:], b[6:]), Undefined)
    assert top_mask(np.arange(100).reshape(10, 10)).sum() == 20


def test_cam_methods_by_hand():
    import torch

    act = torch.tensor([[[[1.0, 2.0]], [[3.0, 4.0]]]])  # 2 channels, 1x2
    grad = torch.tensor([[[[1.0, 1.0]], [[-1.0, -1.0]]]])
    assert CAMS.get("layercam")(act, grad).tolist() == [[[1.0, 2.0]]]  # negative gradients are dropped
    assert CAMS.get("gradcam")(act, grad).tolist() == [[[0.0, 0.0]]]  # [1-3, 2-4] clipped at 0
    plus = CAMS.get("gradcampp")(act, grad)
    # channel 0 only: alpha = 1 / (2 + 1 * (1 + 2)) at both places, weight = 2 * 0.2
    np.testing.assert_allclose(plus.numpy(), [[[0.4, 0.8]]], rtol=1e-6)
    assert is_flat(minmax_norm(np.full((3, 3), 7.0))) and minmax_norm(np.array([2.0, 4.0])).tolist() == [0.0, 1.0]


def test_region_shares():
    cam = np.ones((224, 224), dtype=np.float32)
    central, background = region_mask("central_face"), region_mask(BACKGROUND)
    assert not (central & background).any() and (central | background).all()
    assert energy_share(cam, central) + energy_share(cam, background) == pytest.approx(1.0)
    for name in FACE_REGIONS:
        assert energy_share(cam, region_mask(name)) == pytest.approx(region_mask(name).mean())
    assert isinstance(energy_share(np.zeros((224, 224)), central), Undefined)


def test_alignment_with_ground_truth_and_on_a_real_face():
    cam = np.zeros((224, 224), dtype=np.float32)
    cam[100:120, 100:120] = 1.0
    gt = np.zeros_like(cam)
    gt[100:120, 100:140] = 1.0
    out = cam_alignment(cam, gt.copy(), gt)
    assert out["inside_gt_mask_frac"] == 1.0 and out["pointing_acc_exact"] == 1.0
    assert out["cam_gt_iou_0.5"] == pytest.approx(0.5) and out["mask_cam_dice_0.5"] == pytest.approx(2 / 3)
    assert out["pred_gt_iou"] == 1.0 and out["pred_mask_area"] == pytest.approx(gt.mean())
    assert out["central_face_frac"] == 1.0 and out["border_energy_frac"] == 0.0

    real = cam_alignment(cam, gt.copy(), np.zeros_like(cam))
    for key in ("pred_gt_iou", "pred_gt_dice", "inside_gt_mask_frac", "pointing_acc_exact", "cam_gt_iou_0.5"):
        assert isinstance(real[key], Undefined), key  # a CAM-mask score is never shown as mask quality
    assert real["pred_mask_area"] > 0

    headless = cam_alignment(cam, None, gt)
    assert isinstance(headless["mask_cam_pearson"], Undefined) and isinstance(headless["pred_mask_area"], Undefined)
    assert headless["inside_gt_mask_frac"] == 1.0

    empty = cam_alignment(np.zeros_like(cam), gt.copy(), gt)
    for key in ("central_face_frac", "border_energy_frac", "mask_cam_pearson", "pointing_acc_exact"):
        assert isinstance(empty[key], Undefined), key
    assert empty["pred_gt_iou"] == 1.0  # the mask head does not depend on the CAM


def test_dct_bands_are_disjoint_and_keep_the_dc_term():
    removed = [1.0 - band_keep_mask(name).numpy() for name in BANDS]
    total = sum(removed)
    assert total.max() == 1.0 and total[0, 0] == 0.0 and total.sum() == 63


def test_default_perturbations_are_the_src_levels():
    config = pytest.importorskip("phdnet.training.config")
    params = config.PERTURBATION_PARAMS
    assert parse_perturbation(DEFAULT_PERTURBATIONS["GNC"]).variance == params["GNC"][3]
    assert parse_perturbation(DEFAULT_PERTURBATIONS["GB"]).kernel == params["GB"][2]
    assert parse_perturbation(DEFAULT_PERTURBATIONS["JPEG"]).quality == params["JPEG"][3]
    assert FACE_REGIONS == {k: v for k, v in config.CANONICAL_FACE_REGIONS_224.items() if k != BACKGROUND}


def test_undefined_values_are_null_and_never_count_as_zero():
    plain, reasons = to_json({"a": Undefined("why"), "b": {"c": float("nan"), "d": 2}, "e": [1.0, np.float32(2.0)]})
    assert plain == {"a": None, "b": {"c": None, "d": 2}, "e": [1.0, 2.0]}
    assert reasons == {"a": "why", "b.c": "not a finite number"}
    assert summarise([1.0, None, 3.0]) == {"n": 2, "n_undefined": 1, "mean": 2.0, "std": pytest.approx(np.sqrt(2))}
    assert summarise([None]) == {"n": 0, "n_undefined": 1, "mean": None, "std": None}


def test_aggregation_per_group_and_all_fakes():
    samples = [
        ("real", 0, {"m": {"x": 0.0, "curve": [1, 2], "name": "eyes"}}),
        ("Deepfakes", 1, {"m": {"x": 1.0}}),
        ("Face2Face", 1, {"m": {"x": None}}),
        ("Face2Face", 1, {"m": {"x": 5.0}}),
    ]
    out = aggregate(samples, ("real", "Deepfakes", "Face2Face"))
    assert list(out) == ["real", "Deepfakes", "Face2Face", ALL_FAKES]
    assert list(out["real"]) == ["m.x"]  # curves and texts are not averaged
    assert out["real"]["m.x"]["mean"] == 0.0
    assert out["Face2Face"]["m.x"] == {"n": 1, "n_undefined": 1, "mean": 5.0, "std": None}
    assert out[ALL_FAKES]["m.x"]["mean"] == 3.0 and out[ALL_FAKES]["m.x"]["n"] == 2  # no real face in it


def _record(label: int, manipulation: str, video: str, frame: int) -> FrameRecord:
    return FrameRecord(
        dataset="ffpp", label=label, manipulation=manipulation, compression="c23", video_id=video,
        frame_index=frame, face_idx=0, face_root="processed", face_path=f"{manipulation}/{video}_{frame}.png",
    )


def test_frame_selection_is_seeded():
    records = [_record(0, "youtube", f"{v}", f) for v in range(6) for f in (20, 10, 30)]
    records += [_record(1, "Deepfakes", f"{v}", f) for v in range(4) for f in (1, 2)]
    chosen = select_frames(records, ("real", "Deepfakes"), 3, seed=7)
    assert chosen == select_frames(list(records), ("real", "Deepfakes"), 3, seed=7)
    assert [group for group, _ in chosen] == ["real"] * 3 + ["Deepfakes"] * 3
    assert len({(group, record.video_id) for group, record in chosen}) == 6  # one frame per video

    rng = random.Random(7)
    ids = [str(v) for v in range(6)]
    rng.shuffle(ids)
    assert [r.video_id for g, r in chosen if g == "real"] == ids[:3]
    assert chosen[0][1].frame_index == rng.choice([10, 20, 30])

    with pytest.raises(ValueError, match="FaceSwap"):
        select_frames(records, ("FaceSwap",), 1, seed=7)
    with pytest.raises(ValueError, match="4 videos, 5 requested"):
        select_frames(records, ("Deepfakes",), 5, seed=7)


def test_reset_restores_the_untrained_gates():
    import torch

    from phdnet.models.components.fusion import DynamicFreqSpatialCalibration
    from phdnet.xai.sanity import reset_weights

    block = DynamicFreqSpatialCalibration(spatial_dim=8, freq_dim=4, out_dim=6)
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.fill_(3.0)
    reset_weights(block)
    assert not block.gamma_s.any() and not block.gamma_f.any()
    assert all(p.std() > 0 for n, p in block.named_parameters() if n.endswith("weight") and p.dim() == 4)
    stray = torch.nn.Module()
    stray.scale = torch.nn.Parameter(torch.ones(2))
    with pytest.raises(ValueError, match="scale"):
        reset_weights(stray)
