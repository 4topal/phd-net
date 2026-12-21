from __future__ import annotations

import cv2
import numpy as np

from phdnet.data.image_io import load_binary_mask, read_rgb, resize_mask, resize_rgb


def test_read_rgb_swaps_channels(tmp_path):
    bgr = np.zeros((10, 12, 3), dtype=np.uint8)
    bgr[..., 0] = 200  # blue in BGR
    cv2.imwrite(str(tmp_path / "a.png"), bgr)
    rgb = read_rgb(tmp_path / "a.png")
    assert rgb.shape == (10, 12, 3) and rgb.dtype == np.uint8
    assert int(rgb[0, 0, 2]) == 200 and int(rgb[0, 0, 0]) == 0


def test_read_rgb_missing_returns_none(tmp_path):
    assert read_rgb(tmp_path / "nope.png") is None


def test_resize_rgb_shapes():
    for shape in [(300, 300), (100, 100), (300, 100), (224, 224)]:
        out = resize_rgb(np.zeros((*shape, 3), dtype=np.uint8), 224)
        assert out.shape == (224, 224, 3)


def test_resize_mask_nearest_keeps_values():
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:5] = 255
    out = resize_mask(mask, 20)
    assert out.shape == (20, 20) and set(np.unique(out)) == {0, 255}


def test_load_binary_mask_threshold_and_invert(tmp_path):
    raw = np.full((8, 8), 127, dtype=np.uint8)
    raw[:4] = 128
    cv2.imwrite(str(tmp_path / "m.png"), raw)
    out = load_binary_mask(tmp_path / "m.png", False, 8)
    assert out.dtype == np.uint8 and set(np.unique(out)) == {0, 255}
    assert out[:4].min() == 255 and out[4:].max() == 0
    inv = load_binary_mask(tmp_path / "m.png", True, 16)
    assert inv.shape == (16, 16)
    assert inv[:8].max() == 0 and inv[8:].min() == 255  # 255-128=127 -> 0 ; 255-127=128 -> 255


def test_load_binary_mask_none_and_missing(tmp_path):
    assert load_binary_mask(None, False, 8) is None
    assert load_binary_mask(tmp_path / "x.png", False, 8) is None
