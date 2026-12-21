from __future__ import annotations

import random

import numpy as np
import pytest

from phdnet.data.sbi import face_hull_mask, generate_sbi_pair, rounded_rect_mask, smooth_sbi_mask


@pytest.fixture
def face():
    rng = np.random.RandomState(0)
    return rng.randint(0, 255, (224, 224, 3), dtype=np.uint8)


@pytest.mark.parametrize("mode", ["multi_region", "full_face"])
def test_generate_sbi_pair_shapes(face, mode):
    random.seed(1)
    rgb, mask = generate_sbi_pair(face, mode)
    assert rgb.shape == face.shape and rgb.dtype == np.uint8
    assert mask.shape == face.shape[:2] and mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 255}
    assert mask.any()


def test_none_mode_is_identity(face):
    rgb, mask = generate_sbi_pair(face, "none")
    assert np.array_equal(rgb, face) and rgb is not face and not mask.any()


def test_real_on_real_blend_is_identity_and_mask_empty(face):
    random.seed(2)
    rgb, mask = generate_sbi_pair(face, "full_face", real_on_real=True)
    assert not mask.any()
    assert np.abs(rgb.astype(int) - face.astype(int)).max() <= 1


def test_deterministic_under_seed(face):
    random.seed(5)
    a = generate_sbi_pair(face)
    random.seed(5)
    b = generate_sbi_pair(face)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_grayscale_input_promoted():
    random.seed(0)
    rgb, _ = generate_sbi_pair(np.full((64, 64), 120, dtype=np.uint8))
    assert rgb.shape == (64, 64, 3)


def test_helpers():
    hull = face_hull_mask(100, 100)
    assert hull.dtype == np.uint8 and hull[50, 50] == 255 and hull[0, 0] == 0
    assert not rounded_rect_mask(50, 50, 10, 10, 10, 30, 3).any()
    assert rounded_rect_mask(50, 50, 5, 5, 40, 40, 6)[20, 20] == 255
    random.seed(0)
    alpha = smooth_sbi_mask(hull)
    assert alpha.dtype == np.float32 and 0.0 <= alpha.min() and alpha.max() <= 1.0
