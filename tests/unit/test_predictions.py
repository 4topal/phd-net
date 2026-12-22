from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from phdnet.eval.predictions import (
    META_FILE, PIXEL_BINS, PIXEL_THRESHOLDS, PixelStats, PredictionError, Predictions, load_predictions, save_predictions,
)


def make(n=4, pixel=True, **overrides) -> Predictions:
    text = lambda value: np.array([value] * n)  # noqa: E731
    k = len(PIXEL_THRESHOLDS)
    stats = PixelStats(
        n_pixels=np.full(n, 16, np.int32), n_positive=np.arange(n, dtype=np.int32),
        true_positive=np.zeros((n, k), np.int32), predicted_positive=np.zeros((n, k), np.int32),
        boundary_f1=np.full(n, np.nan), dssim=np.zeros(n), prob_sum=np.zeros(n), prob_max=np.zeros(n), prob_top5_mean=np.zeros(n),
        hist_positive=np.zeros((n, PIXEL_BINS), np.uint16), hist_negative=np.zeros((n, PIXEL_BINS), np.uint16),
    )
    values = dict(
        logit=np.linspace(-2, 2, n, dtype=np.float32), label=np.arange(n) % 2, video_key=text("d/m/c23/v"), dataset=text("d"),
        manipulation=text("m"), compression=text("c23"), video_id=text("v"), frame_index=np.arange(n), face_idx=np.zeros(n, np.int64),
        face_file=text("processed:a.png"), real_group=text(""), category=text(""), has_mask=np.ones(n, bool),
        pixel=stats if pixel else None, meta={"dataset": "x"},
    )
    return Predictions(**{**values, **overrides})


def test_round_trip(tmp_path):
    original = make(her=np.ones(4, np.float32), embedding=np.ones((2, 8), np.float32), embedding_index=np.array([0, 3]))
    back = load_predictions(save_predictions(original, tmp_path / "p"))
    for f in dataclasses.fields(Predictions):
        if f.name not in ("pixel", "meta"):
            np.testing.assert_array_equal(getattr(back, f.name), getattr(original, f.name))
    for f in dataclasses.fields(PixelStats):
        np.testing.assert_array_equal(getattr(back.pixel, f.name), getattr(original.pixel, f.name))
    assert back.meta["dataset"] == "x" and back.meta["num_frames"] == 4
    np.testing.assert_allclose(back.prob, 1 / (1 + np.exp(-original.logit.astype(np.float64))))


def test_without_masks(tmp_path):
    assert load_predictions(save_predictions(make(pixel=False), tmp_path)).pixel is None


def test_unfinished_folder_is_an_error(tmp_path):
    save_predictions(make(), tmp_path)
    (tmp_path / META_FILE).unlink()
    with pytest.raises(FileNotFoundError, match="no finished predictions"):
        load_predictions(tmp_path)


@pytest.mark.parametrize("bad", [
    {"logit": np.array([0.0, np.nan, 0.0, 0.0], np.float32)},
    {"label": np.array([0, 1, 2, 0])},
    {"video_id": np.array(["v"] * 3)},
    {"her": np.ones(3, np.float32)},
    {"embedding": np.ones((2, 8), np.float32)},
])
def test_invalid_values_are_rejected(bad):
    with pytest.raises(PredictionError):
        make(**bad)


def test_pixel_select_and_concatenate():
    stats = make().pixel
    joined = PixelStats.concatenate([stats.select(np.array([0, 1])), stats.select(np.array([2, 3]))])
    np.testing.assert_array_equal(joined.n_positive, stats.n_positive)
    assert len(stats.select(np.array([True, False, True, False]))) == 2
