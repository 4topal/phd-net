from __future__ import annotations

import numpy as np
import pytest

from phdnet.extract.config import ExtractConfig
from phdnet.extract.detect import FaceDetection
from phdnet.extract.select import SELECTORS, AllSelector, LargestSelector, MaskOverlapSelector, mask_overlap

KPS = np.zeros((5, 2), dtype=np.float32)


def det(x, y, w, h, score, kps=KPS) -> FaceDetection:
    return FaceDetection((float(x), float(y), float(w), float(h)), float(score), kps)


def test_registry_names():
    assert SELECTORS.names() == ["all", "largest", "mask_overlap"]


def test_largest_by_area_then_score_then_first():
    selector = LargestSelector()
    small, big = det(0, 0, 10, 10, 0.99), det(0, 0, 20, 20, 0.6)
    assert selector.select([small, big], None)[0].detection is big
    same_area_low, same_area_high = det(0, 0, 10, 20, 0.6), det(5, 5, 20, 10, 0.9)
    assert selector.select([same_area_low, same_area_high], None)[0].detection is same_area_high
    first, second = det(0, 0, 10, 10, 0.8), det(50, 50, 10, 10, 0.8)
    picked = selector.select([first, second], None)
    assert len(picked) == 1 and picked[0].detection is first and picked[0].mask_overlap is None
    assert selector.select([], None) == []


def test_largest_keeps_face_without_landmarks():
    nokps, kps = det(0, 0, 30, 30, 0.9, kps=None), det(0, 0, 10, 10, 0.9)
    assert SELECTORS.get("largest").from_config(ExtractConfig()).select([kps, nokps], None)[0].detection is nokps


def test_all_ranks_by_score_stably_and_caps():
    a, b, c, d = det(0, 0, 9, 9, 0.7), det(0, 0, 9, 9, 0.9), det(0, 0, 9, 9, 0.7), det(0, 0, 9, 9, 0.5)
    picked = [s.detection for s in AllSelector(max_faces=3).select([a, b, c, d], None)]
    assert picked == [b, a, c]
    assert [s.detection for s in AllSelector(max_faces=0).select([a, b], None)] == [b]
    assert AllSelector().select([], None) == []
    assert AllSelector.from_config(ExtractConfig(max_faces=2)).max_faces == 2


def _mask():
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:60, 20:60] = 255
    return mask


def test_mask_overlap_value_and_clipping():
    mask = _mask()
    assert mask_overlap(mask, (20, 20, 40, 40)) == 1.0
    assert mask_overlap(mask, (0, 0, 40, 40)) == pytest.approx(400 / 1600)
    assert mask_overlap(mask, (90, 90, 50, 50)) == 0.0
    assert mask_overlap(mask, (-30, -30, 20, 20)) == 0.0


def test_mask_overlap_picks_best_and_reports_overlap():
    selector = MaskOverlapSelector(0.05)
    outside, inside = det(70, 70, 20, 20, 0.99), det(25, 25, 20, 20, 0.5)
    picked = selector.select([outside, inside], _mask())
    assert len(picked) == 1 and picked[0].detection is inside and picked[0].mask_overlap == 1.0


def test_mask_overlap_tie_goes_to_first_and_ignores_faces_without_landmarks():
    selector = MaskOverlapSelector(0.05)
    a, b = det(20, 20, 10, 10, 0.5), det(30, 30, 10, 10, 0.9)
    assert selector.select([a, b], _mask())[0].detection is a
    nokps = det(20, 20, 40, 40, 0.9, kps=None)
    assert selector.select([nokps, b], _mask())[0].detection is b
    assert selector.select([nokps], _mask()) is None


def test_mask_overlap_drops_frame_below_threshold():
    face = det(55, 55, 40, 40, 0.9)  # 25 of 1600 px covered = 0.0156
    assert MaskOverlapSelector(0.05).select([face], _mask()) is None
    assert MaskOverlapSelector(0.01).select([face], _mask())[0].detection is face
    assert MaskOverlapSelector(0.05).select([], _mask()) is None
    far = det(80, 80, 10, 10, 0.9)
    assert MaskOverlapSelector(0.0).select([far], _mask()) is None  # zero overlap never selected


def test_mask_overlap_requires_a_mask():
    assert MaskOverlapSelector.requires_mask
    with pytest.raises(ValueError):
        MaskOverlapSelector().select([det(0, 0, 9, 9, 0.9)], None)
