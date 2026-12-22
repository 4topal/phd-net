"""phdnet metrics against src_v3/metrics_v3 (the authoritative definitions) on synthetic data.

Everything is compared for exact equality. Intentional differences, asserted here:
* a value that cannot be computed is NaN with a reason (metrics_v3 has 0.0 or 0.5 in some places);
* pixel AUC uses 256-bin histograms of all pixels instead of the raw values of at most 2M pixels.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from phdnet.eval.calibrate import calibrate
from phdnet.eval.evaluate import MetricsConfig, evaluate
from phdnet.eval.metrics.binary import binary_metrics
from phdnet.eval.metrics.calibration import fit_temperature, fit_thresholds
from phdnet.eval.metrics.geometry import embedding_geometry
from phdnet.eval.metrics.her import her_stats
from phdnet.eval.metrics.pixel import pixel_metrics
from phdnet.eval.metrics.video import aggregate_videos
from phdnet.eval.pixel_stats import compute_pixel_stats
from phdnet.eval.predictions import save_predictions
from tests.metrics_fixtures import blob_masks, make_predictions, meta, synthetic_set

AUC_BIN_TOLERANCE = 2e-3  # largest effect of 256 bins on these sets is checked below this


@pytest.fixture
def v3(reference):
    return reference("metrics_v3")


def assert_same(ours, theirs, path="") -> int:
    """Every value of ``theirs`` that exists in ``ours`` is equal; returns the number of values compared."""
    if isinstance(ours, dict):
        compared = 0
        for key, value in ours.items():
            if key == "reasons" or key not in theirs:
                continue
            if isinstance(value, float) and math.isnan(value) and key in ours.get("reasons", {}):
                other = theirs[key]
                placeholder = math.isnan(other) or other == 0.0
                if key == "balanced_acc":  # src_v3 averages the undefined side as 0
                    placeholder = other == 0.5 * theirs["acc"]
                assert placeholder, f"{path}/{key}: {other} is replaced by NaN"
                continue
            compared += assert_same(value, theirs[key], f"{path}/{key}")
        return compared
    if isinstance(ours, float) and math.isnan(ours):
        assert math.isnan(theirs), f"{path}: NaN vs {theirs}"
    else:
        assert ours == theirs, f"{path}: {ours!r} != {theirs!r}"
    return 1


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


def _scores(kind: str):
    rng = np.random.default_rng(11)
    if kind == "single_fake":
        y = np.ones(40, dtype=np.int64)
    elif kind == "single_real":
        y = np.zeros(40, dtype=np.int64)
    elif kind == "imbalanced":
        y = (rng.random(3000) < 0.02).astype(np.int64)
    else:
        y = (rng.random(700) < 0.55).astype(np.int64)
    z = rng.normal(0.0, 1.5, y.size) + 2.0 * y - 1.0
    if kind == "ties":
        z = np.round(z)
    if kind == "low_scores":
        z = z - 9.0  # nothing is predicted fake at 0.5
    return y, z


KINDS = ["plain", "ties", "imbalanced", "single_fake", "single_real", "low_scores"]


@pytest.mark.parametrize("kind", KINDS)
def test_binary_metrics(v3, kind):
    y, z = _scores(kind)
    p = _sigmoid(z)
    ours = binary_metrics(y, p, logits=z, val_threshold=0.37, eer_threshold=0.42, temperature=1.7, with_curves=True)
    theirs = v3.compute_binary_metrics(
        y, p, logits=z, val_thresh=0.37, eer_thresh=0.42, temperature=1.7, return_curves=True
    )
    ours_curves = ours.pop("curves")
    theirs_curves = theirs.pop("curves")
    for key, values in ours_curves.items():
        expected = np.asarray(theirs_curves[key], dtype=np.float64)
        expected[~np.isfinite(expected)] = np.nan
        np.testing.assert_array_equal(np.asarray(values), expected, err_msg=key)
    assert assert_same(ours, theirs) >= 30


@pytest.mark.parametrize("seed,multi_face,ties", [(0, False, False), (1, True, False), (2, False, True), (3, True, True)])
def test_video_aggregation_and_metrics(v3, seed, multi_face, ties):
    data = synthetic_set(seed, videos=40, multi_face=multi_face, ties=ties)
    keys = np.array([f"{m}/{v}" for m, v in zip(data["manipulation"], data["video"])])
    z = data["logit"].astype(np.float64)
    p = _sigmoid(z)
    theirs = v3.aggregate_video_scores(keys, data["label"], p, logits=z, frame_indices=data["frame_index"], multi_face_max=multi_face)
    for name in ("mean", "median"):
        ours = aggregate_videos(keys, data["label"], p, z, data["frame_index"], name, multi_face)
        np.testing.assert_array_equal(ours.video_key, theirs["video_ids"])
        np.testing.assert_array_equal(ours.label, theirs["y_true"])
        np.testing.assert_array_equal(ours.n_frames, theirs["frames_per_video"])
        np.testing.assert_array_equal(ours.prob, theirs[f"probs_{name}"])
        if name == "mean":
            np.testing.assert_array_equal(ours.logit, theirs["logits_mean"])
    ours = aggregate_videos(keys, data["label"], p, z, data["frame_index"], "max", multi_face)
    np.testing.assert_array_equal(ours.prob, [p[keys == k].max() for k in ours.video_key])
    video = v3.compute_video_metrics(
        keys, data["label"], p, logits=z, frame_indices=data["frame_index"], multi_face_max=multi_face,
        val_thresh=0.4, eer_thresh=0.6, temperature=1.3,
    )
    mean = aggregate_videos(keys, data["label"], p, z, data["frame_index"], "mean", multi_face)
    ours = binary_metrics(mean.label, mean.prob, logits=mean.logit, val_threshold=0.4, eer_threshold=0.6, temperature=1.3)
    assert assert_same(ours, video["mean_pooling"]) >= 30


@pytest.mark.parametrize("kind", ["plain", "ties", "imbalanced", "low_scores"])
def test_thresholds_and_temperature(v3, kind):
    y, z = _scores(kind)
    p = _sigmoid(z)
    theirs = v3.find_val_thresholds(y, p)
    ours = fit_thresholds(y, p)
    assert ours == {"youden": theirs["youden_thresh"], "eer": theirs["eer_thresh"], "f1_opt": theirs["f1_opt_thresh"]}
    assert fit_temperature(y, z) == v3.fit_temperature_scaling(y, z)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pixel_metrics(v3, seed):
    rng = np.random.default_rng(seed)
    labels = (rng.random(60) < 0.6).astype(np.int64)
    prob, target = blob_masks(rng, labels, size=56)
    if seed == 2:
        prob[:, :8] = np.round(prob[:, :8] * 4) / 4  # many ties, values on 0 and 1
    stats = compute_pixel_stats(prob, target)
    theirs = v3.compute_pixel_localization_metrics(prob, target, is_fake_flags=labels, threshold=0.5)
    ours = pixel_metrics(stats, labels)
    assert ours["n_fake_without_target"] > 0
    ours_auc = ours["tampered_only"].pop("pixel_auc")
    their_auc = theirs["tampered_only"].pop("pixel_auc")
    assert assert_same(ours, theirs) >= 18
    tampered = (labels == 1) & target.any(axis=(1, 2))
    exact = roc_auc_score(target[tampered].ravel(), prob[tampered].ravel())
    assert their_auc == exact  # below the 2M pixel cap src_v3 uses every pixel
    assert abs(ours_auc - exact) < AUC_BIN_TOLERANCE
    for i in range(0, 60, 7):
        assert stats.dssim[i] == (1.0 - v3.compute_ssim_2d(prob[i], target[i])) / 2.0


@pytest.mark.parametrize("subset", ["only_real", "only_fake", "no_annotation"])
def test_pixel_metrics_of_one_sided_groups(v3, subset):
    rng = np.random.default_rng(5)
    labels = np.zeros(12, dtype=np.int64) if subset == "only_real" else np.ones(12, dtype=np.int64)
    prob, target = blob_masks(rng, labels, size=40, empty_fakes=1.0 if subset == "no_annotation" else 0.0)
    theirs = v3.compute_pixel_localization_metrics(prob, target, is_fake_flags=labels)
    ours = pixel_metrics(compute_pixel_stats(prob, target), labels)
    auc, their_auc = ours["tampered_only"].pop("pixel_auc"), theirs["tampered_only"].pop("pixel_auc")
    if math.isnan(their_auc):
        assert math.isnan(auc)
    else:
        assert abs(auc - their_auc) < AUC_BIN_TOLERANCE
    assert_same(ours, theirs)


def test_pixel_auc_difference_on_many_pixels(v3):
    """The 256-bin AUC against every raw pixel: the only approximation of the pixel metrics."""
    rng = np.random.default_rng(9)
    labels = np.ones(30, dtype=np.int64)
    worst = 0.0
    for scale in (1.0, 0.05):  # the second squeezes the probabilities into 13 bins
        prob, target = blob_masks(rng, labels, size=224, empty_fakes=0.0)
        prob *= np.float32(scale)
        ours = pixel_metrics(compute_pixel_stats(prob, target), labels)["tampered_only"]["pixel_auc"]
        difference = abs(ours - roc_auc_score(target.ravel(), prob.ravel()))
        print(f"pixel AUC difference at scale {scale}: {difference:.2e}")
        worst = max(worst, difference / (1.0 if scale == 1.0 else 20.0))
    assert worst < 1e-4


@pytest.mark.parametrize("cap", [4000, 150])
def test_geometry_and_her(v3, cap):
    rng = np.random.default_rng(21)
    data = synthetic_set(4, videos=80)
    n = data["label"].size
    embedding = (rng.normal(size=(n, 16)) + data["label"][:, None] * 0.7).astype(np.float32)
    theirs = v3.compute_embedding_geometry(embedding, data["label"], manipulations=data["manipulation"], max_samples=cap, seed=42)
    ours = embedding_geometry(embedding, data["label"], data["manipulation"], cap, 42)
    assert assert_same(ours, theirs) >= 14
    her = rng.normal(size=n) + data["label"]
    real, fake = her[data["label"] == 0], her[data["label"] == 1]
    out = her_stats(her, data["label"])
    assert out["cohens_d"] == v3.compute_cohens_d(real, fake)
    assert (out["real_mean"], out["fake_std"]) == (real.mean(), fake.std())


@pytest.mark.parametrize("with_groups", [False, True])
def test_per_manipulation_frame_metrics(reference, with_groups):
    v3_eval = reference("evaluate_v3")
    data = synthetic_set(6, videos=60)
    rng = np.random.default_rng(6)
    groups = None
    if with_groups:
        by_name = {"Deepfakes": "ff", "Face2Face": "ff", "FaceSwap": "cdf", "NeuralTextures": "cdf"}
        groups = [by_name.get(m) or str(rng.choice(["ff", "cdf"])) for m in data["manipulation"]]
    predictions = make_predictions(
        data["logit"], data["label"], data["video"], manipulation=data["manipulation"], real_group=groups,
        frame_index=data["frame_index"], info=meta("ffpp_c23"),
    )
    calibration = {
        "checkpoint_sha256": predictions.meta["checkpoint"]["sha256"],
        "frame": {"thresholds": {"youden": 0.4, "eer": 0.55}, "temperature": 1.4},
        "video": {"mean": {"thresholds": {"youden": 0.4, "eer": 0.55}, "temperature": 1.4}},
    }
    ours = evaluate(predictions, calibration, MetricsConfig(video_agg=["mean"]))["per_manipulation"]
    theirs = v3_eval._per_manip_frame_metrics(
        data["manipulation"], data["label"], predictions.prob, predictions.logit.astype(np.float64),
        0.4, 0.55, 1.4, real_groups=groups,
    )
    assert set(ours) == set(theirs) and len(ours) == 4
    for name, entry in ours.items():
        for key in ("auc", "eer", "ap"):
            assert entry["frame"][key] == theirs[name][key], f"{name}/{key}"
        assert (entry["n_fake_frames"], entry["n_real_frames"]) == (theirs[name]["n_fake_frames"], theirs[name]["n_real_frames"])


def test_calibration_file_matches_src_v3(v3, tmp_path):
    data = synthetic_set(8, videos=50)
    predictions = make_predictions(
        data["logit"], data["label"], data["video"], manipulation=data["manipulation"],
        frame_index=data["frame_index"], info=meta("ffpp_c23_val", split="val"),
    )
    result = calibrate(save_predictions(predictions, tmp_path))
    z = predictions.logit.astype(np.float64)
    videos = v3.aggregate_video_scores(predictions.video_key, data["label"], predictions.prob, logits=z)
    for entry, y, p, logits in (
        (result["frame"], data["label"], predictions.prob, z),
        (result["video"]["mean"], videos["y_true"], videos["probs_mean"], videos["logits_mean"]),
    ):
        thresholds = v3.find_val_thresholds(y, p)
        assert entry["thresholds"] == {name: thresholds[f"{name}_thresh"] for name in ("youden", "eer", "f1_opt")}
        assert entry["temperature"] == v3.fit_temperature_scaling(y, logits)
