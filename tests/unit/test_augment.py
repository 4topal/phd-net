from __future__ import annotations

import random

import numpy as np

from phdnet.data.augment import apply_synchronized_augmentations, simulate_jpeg


def _inputs():
    rng = np.random.RandomState(0)
    rgb = rng.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:30, 10:30] = 255
    return rgb, mask


def test_shapes_dtypes_and_binary_mask():
    rgb, mask = _inputs()
    for seed in range(20):
        random.seed(seed)
        out_rgb, out_mask = apply_synchronized_augmentations(rgb, mask, 0.5)
        assert out_rgb.shape == (64, 64, 3) and out_rgb.dtype == np.uint8
        assert out_mask.shape == (64, 64) and out_mask.dtype == np.uint8
        assert set(np.unique(out_mask)) <= {0, 255}


def test_deterministic_and_inputs_not_mutated():
    rgb, mask = _inputs()
    rgb0, mask0 = rgb.copy(), mask.copy()
    random.seed(3)
    a = apply_synchronized_augmentations(rgb, mask, 1.0)
    random.seed(3)
    b = apply_synchronized_augmentations(rgb, mask, 1.0)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert np.array_equal(rgb, rgb0) and np.array_equal(mask, mask0)


def test_jpeg_prob_zero_vs_one_consumes_rng_differently():
    rgb, mask = _inputs()
    random.seed(9)
    apply_synchronized_augmentations(rgb, mask, 0.0)
    after_zero = random.random()
    random.seed(9)
    apply_synchronized_augmentations(rgb, mask, 1.0)
    after_one = random.random()
    assert after_zero != after_one


def test_simulate_jpeg_changes_pixels_keeps_shape():
    rgb, _ = _inputs()
    random.seed(0)
    out = simulate_jpeg(rgb)
    assert out.shape == rgb.shape and not np.array_equal(out, rgb)


def test_float_mask_in_unit_range_is_scaled():
    rgb, mask = _inputs()
    random.seed(0)
    _, out_mask = apply_synchronized_augmentations(rgb, (mask > 0).astype(np.float32), 0.0)
    assert out_mask.max() in (0, 255)
