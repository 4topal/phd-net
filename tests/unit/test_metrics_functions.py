"""Metric functions against hand-computed values."""

from __future__ import annotations

import math

import numpy as np
import pytest

from phdnet.eval.metrics.binary import binary_metrics
from phdnet.eval.metrics.calibration import fit_temperature, fit_thresholds
from phdnet.eval.metrics.geometry import embedding_geometry
from phdnet.eval.metrics.her import her_stats
from phdnet.eval.metrics.pixel import histogram_auc, pixel_metrics
from phdnet.eval.metrics.video import aggregate_videos
from phdnet.eval.pixel_stats import compute_pixel_stats

LABEL = np.array([0, 0, 1, 1])
PROB = np.array([0.1, 0.4, 0.35, 0.8])


def test_binary_values():
    m = binary_metrics(LABEL, PROB, val_threshold=0.3, eer_threshold=0.4)
    assert m["auc"] == 0.75
    assert m["ap"] == pytest.approx(0.5 * 1.0 + 0.5 * 2 / 3)
    assert (m["eer"], m["eer_threshold_internal"]) == (0.5, 0.4)
    assert m["tpr_at_fpr"]["tpr_at_fpr_1e-1"] == 0.5
    cal = m["calibration"]
    assert cal["ece"] == pytest.approx((0.1 + 0.4 + 0.65 + 0.2) / 4)
    assert cal["mce"] == pytest.approx(0.65)
    assert cal["brier_score"] == pytest.approx((0.01 + 0.16 + 0.4225 + 0.04) / 4)
    assert cal["log_loss"] == pytest.approx(-(math.log(0.9) + math.log(0.6) + math.log(0.35) + math.log(0.8)) / 4)
    at = m["at_0.50"]
    assert (at["tp"], at["fp"], at["tn"], at["fn"]) == (1, 0, 2, 1)
    assert (at["precision"], at["recall"], at["specificity"], at["balanced_acc"], at["acc"]) == (1.0, 0.5, 1.0, 0.75, 0.75)
    assert at["f1"] == pytest.approx(2 / 3)
    assert at["mcc"] == pytest.approx(2 / math.sqrt(12))
    assert m["at_val_thresh"]["threshold"] == 0.3 and m["at_eer_thresh"]["threshold"] == 0.4
    assert "calibrated_ece" not in cal


def test_temperature_changes_only_the_calibrated_values():
    logits = np.log(PROB / (1 - PROB))
    m = binary_metrics(LABEL, PROB, logits=logits, temperature=2.0)["calibration"]
    scaled = 1 / (1 + np.exp(-logits / 2.0))
    assert m["calibrated_brier_score"] == pytest.approx(float(np.mean((scaled - LABEL) ** 2)))
    assert m["brier_score"] == pytest.approx(float(np.mean((PROB - LABEL) ** 2)))


@pytest.mark.parametrize("label", [np.array([1, 1, 1]), np.array([0, 0, 0])])
def test_single_class_is_nan_with_reason(label):
    m = binary_metrics(label, np.array([0.2, 0.6, 0.9]))
    for key in ("auc", "ap", "eer"):
        assert math.isnan(m[key]) and m["reasons"][key]
    assert math.isnan(m["tpr_at_fpr"]["tpr_at_fpr_1e-2"])
    assert math.isnan(m["at_0.50"]["balanced_acc"]) and math.isnan(m["at_0.50"]["mcc"])
    missing = "recall" if label[0] == 0 else "specificity"
    assert math.isnan(m["at_0.50"][missing]) and missing in m["at_0.50"]["reasons"]
    assert math.isfinite(m["calibration"]["brier_score"])


def test_no_predicted_positive_has_no_precision_but_f1_zero():
    at = binary_metrics(np.array([0, 1]), np.array([0.1, 0.2]))["at_0.50"]
    assert math.isnan(at["precision"]) and at["f1"] == 0.0 and at["recall"] == 0.0


def test_empty_group():
    m = binary_metrics(np.empty(0, dtype=np.int64), np.empty(0))
    assert m["n_samples"] == 0 and math.isnan(m["auc"]) and math.isnan(m["calibration"]["ece"])
    assert math.isnan(m["at_0.50"]["acc"]) and m["at_0.50"]["reasons"]["acc"] == "no samples"


KEYS = np.array(["a", "a", "a", "b", "b"])
Y = np.array([1, 1, 1, 0, 0])
P = np.array([0.4, 0.9, 0.2, 0.3, 0.7])
FRAMES = np.array([0, 0, 1, 0, 1])


@pytest.mark.parametrize("name,expected", [("mean", [0.5, 0.5]), ("median", [0.4, 0.5]), ("max", [0.9, 0.7])])
def test_video_aggregators(name, expected):
    scores = aggregate_videos(KEYS, Y, P, P, FRAMES, name)
    np.testing.assert_allclose(scores.prob, expected, rtol=0, atol=1e-12)
    assert scores.label.tolist() == [1, 0] and scores.n_frames.tolist() == [3, 2]


def test_multi_face_max_reduces_faces_of_a_frame_first():
    scores = aggregate_videos(KEYS, Y, P, P, FRAMES, "mean", multi_face_max=True)
    np.testing.assert_allclose(scores.prob, [0.55, 0.5], rtol=0, atol=1e-12)
    assert scores.n_frames.tolist() == [2, 2]


def test_video_is_fake_if_any_frame_is():
    scores = aggregate_videos(np.array(["a", "a"]), np.array([0, 1]), P[:2], P[:2], FRAMES[:2], "mean")
    assert scores.label.tolist() == [1]


def test_thresholds_and_temperature():
    y = np.array([0, 0, 1, 1])
    assert fit_thresholds(y, np.array([0.1, 0.2, 0.7, 0.8])) == {"youden": 0.7, "eer": 0.7, "f1_opt": 0.7}
    assert all(math.isnan(v) for v in fit_thresholds(np.ones(3), np.array([0.1, 0.2, 0.3])).values())
    # logits of +-2 that are right 9 times in 10: the best temperature gives sigmoid(2 / T) = 0.9.
    labels = np.array([1] * 9 + [0] + [0] * 9 + [1])
    logits = np.array([2.0] * 10 + [-2.0] * 10)
    assert fit_temperature(labels, logits) == pytest.approx(2.0 / math.log(9.0), abs=1e-4)
    assert fit_temperature(labels, 3.0 * logits) == pytest.approx(6.0 / math.log(9.0), abs=1e-4)
    assert math.isnan(fit_temperature(np.ones(4), np.arange(4.0)))


def _frame_stats():
    target = np.zeros((2, 8, 8), dtype=bool)
    target[0, :4, :4] = True  # 16 target pixels
    prob = np.zeros((2, 8, 8), dtype=np.float32)
    prob[0, :4, :2] = 0.9  # 8 hits
    prob[0, 4:, :2] = 0.9  # 8 false alarms
    prob[1, 0, 0] = 0.6  # authentic frame with one false alarm
    return compute_pixel_stats(prob, target)


def test_pixel_values():
    m = pixel_metrics(_frame_stats(), np.array([1, 0]))
    tampered = m["tampered_only"]
    assert (m["n_tampered"], m["n_authentic"]) == (1, 1)
    assert tampered["dice_at_0.50"] == 0.5
    assert tampered["iou_at_0.50"] == pytest.approx(8 / 24)
    assert tampered["miou_at_0.50"] == pytest.approx(0.5 * (8 / 24 + 40 / 56))
    assert tampered["pbca_at_0.50"] == pytest.approx(48 / 64)
    assert tampered["mpa_at_0.50"] == pytest.approx(0.5 * (8 / 16 + 40 / 48))
    assert tampered["best_f1"] == 0.5 and tampered["best_f1_thresh"] == 0.1
    # 16 positives (8 high), 48 negatives (8 high): wins + half ties.
    assert tampered["pixel_auc"] == pytest.approx((8 * 40 + 0.5 * (8 * 8 + 8 * 40)) / (16 * 48))
    authentic = m["authentic_only"]
    assert authentic["real_mask_fp_pixel_rate"] == pytest.approx(1 / 64)
    assert authentic["real_mask_mean_prob"] == pytest.approx(float(np.float32(0.6)) / 64)
    assert m["all_images"]["image_auc_from_mask_mean"] == 1.0


def test_empty_pixel_groups():
    stats = _frame_stats()
    only_real = pixel_metrics(stats.select(np.array([1])), np.array([0]))
    assert math.isnan(only_real["tampered_only"]["dice_at_0.50"]) and only_real["tampered_only"]["reasons"]
    assert math.isnan(only_real["all_images"]["image_auc_from_mask_mean"])
    unannotated = pixel_metrics(stats.select(np.array([1])), np.array([1]))
    assert unannotated["n_fake_without_target"] == 1 and math.isnan(unannotated["authentic_only"]["real_mask_mean_prob"])
    assert math.isnan(histogram_auc(np.zeros(4), np.ones(4)))


def test_pixel_stats_rejects_bad_input():
    with pytest.raises(ValueError):
        compute_pixel_stats(np.zeros((1, 4, 4)), np.zeros((1, 4, 4), dtype=bool))
    with pytest.raises(ValueError):
        compute_pixel_stats(np.full((1, 4, 4), 1.5, dtype=np.float32), np.zeros((1, 4, 4), dtype=bool))


def test_her_and_geometry_nan_rules():
    her = her_stats(np.array([1.0, 3.0, 2.0, np.nan]), np.array([0, 0, 0, 1]))
    assert her["real_mean"] == 2.0 and math.isnan(her["cohens_d"]) and math.isnan(her["fake_mean"])
    geo = embedding_geometry(np.eye(3), np.zeros(3), np.array(["Real"] * 3))
    assert math.isnan(geo["silhouette_binary"]) and math.isnan(geo["fake_fake_cos_mean"])
    assert geo["real_real_cos_mean"] == pytest.approx(0.0)
