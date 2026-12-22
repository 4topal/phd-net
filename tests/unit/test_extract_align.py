from __future__ import annotations

import numpy as np
import pytest

from phdnet.extract.align import (
    ARCFACE_DST_112,
    MASK_REDUCERS,
    align_crop,
    fallback_square_affine,
)


def _magenta() -> np.ndarray:
    mask = np.zeros((8, 8, 3), dtype=np.uint8)
    mask[2:6, 2:6] = (255, 0, 255)  # BGR magenta, grey value ~105
    return mask


def test_registry_names():
    assert MASK_REDUCERS.names() == ["gray", "max"]


def test_gray_empties_magenta_and_max_keeps_it():
    mask = _magenta()
    assert MASK_REDUCERS.get("gray").reduce(mask).sum() == 0
    kept = MASK_REDUCERS.get("max").reduce(mask)
    assert kept.dtype == np.uint8 and set(np.unique(kept)) == {0, 255}
    assert (kept > 0).sum() == 16


def test_gray_threshold_and_layouts():
    gray = MASK_REDUCERS.get("gray")
    plane = np.array([[127, 128], [0, 255]], dtype=np.uint8)
    assert gray.reduce(plane).tolist() == [[0, 255], [0, 255]]
    bgra = np.dstack([plane, plane, plane, np.zeros_like(plane)])
    assert gray.reduce(bgra).tolist() == [[0, 255], [0, 255]]
    two = np.dstack([plane, np.zeros_like(plane)])
    assert gray.reduce(two).tolist() == [[0, 255], [0, 255]]  # first channel
    with pytest.raises(ValueError):
        gray.reduce(np.zeros((2, 2, 2, 2), dtype=np.uint8))
    assert MASK_REDUCERS.get("max").reduce(plane).tolist() == [[0, 255], [0, 255]]


def test_identity_alignment_at_scale_one():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[:, 128:] = 255
    landmarks = ARCFACE_DST_112.astype(np.float64) * (256.0 / 112.0)
    face, aligned_mask, matrix = align_crop(img, landmarks, out_size=(256, 256), scale=1.0, mask=mask)
    assert np.allclose(matrix, [[1, 0, 0], [0, 1, 0]], atol=1e-6)
    assert np.array_equal(face, img)
    assert np.array_equal(aligned_mask, mask)


def test_align_shape_and_binary_mask():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(120, 160, 3), dtype=np.uint8)
    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[30:90, 40:120] = 255
    landmarks = ARCFACE_DST_112.astype(np.float64) * 1.2 + 10.0
    face, aligned_mask, matrix = align_crop(img, landmarks, out_size=(64, 48), scale=1.3, mask=mask)
    assert face.shape == (48, 64, 3) and aligned_mask.shape == (48, 64)
    assert matrix.shape == (2, 3)
    assert set(np.unique(aligned_mask)) <= {0, 255} and aligned_mask.any()
    assert align_crop(img, landmarks, out_size=(64, 48), scale=1.3)[1] is None


def test_align_rejects_bad_arguments():
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    ok = np.zeros((5, 2))
    with pytest.raises(ValueError):
        align_crop(img, ok, out_size=(0, 8))
    with pytest.raises(ValueError):
        align_crop(img, ok, scale=0.0)
    with pytest.raises(ValueError):
        align_crop(img, np.zeros((4, 2)))
    with pytest.raises(ValueError):
        align_crop(img, ARCFACE_DST_112, mask=np.zeros((16, 16, 3), dtype=np.uint8))


def test_fallback_affine_centres_the_points():
    src = np.array([[10, 10], [30, 10], [20, 20], [12, 30], [28, 30]], dtype=np.float64)
    matrix = fallback_square_affine(src, 64, 64, 1.0)
    centre = matrix @ np.array([20.0, 20.0, 1.0])
    assert np.allclose(centre, [32.0, 32.0])
