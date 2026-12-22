from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from phdnet.extract.config import ExtractConfig
from phdnet.extract.detect import DETECTORS, _nms, build_detector
from phdnet.paths import ProjectPaths


def test_registry_names():
    assert DETECTORS.names() == ["retinaface", "scrfd", "yunet"]


def test_nms_keeps_best_of_overlapping_boxes():
    dets = np.array(
        [[0, 0, 10, 10, 0.9], [1, 1, 11, 11, 0.8], [50, 50, 60, 60, 0.7]],
        dtype=np.float32,
    )
    assert _nms(dets, 0.4) == [0, 2]
    assert _nms(np.zeros((0, 5), dtype=np.float32), 0.4) == []


def test_missing_model_file_is_an_error(tmp_path):
    paths = dataclasses.replace(ProjectPaths.from_env(), project=tmp_path)
    with pytest.raises(FileNotFoundError, match="detector model not found"):
        build_detector(ExtractConfig(detector="scrfd"), paths)
    with pytest.raises(FileNotFoundError, match="detector model not found"):
        build_detector(ExtractConfig(detector="yunet"), paths)


def test_unknown_detector_is_an_error():
    with pytest.raises(KeyError, match="unknown detector"):
        build_detector(ExtractConfig(detector="nope"), ProjectPaths.from_env())


def test_retinaface_backend_is_restricted_by_the_schema():
    with pytest.raises(ValueError):
        ExtractConfig(retinaface_backend="auto")
