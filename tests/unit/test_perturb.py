from __future__ import annotations

import shutil

import numpy as np
import pytest

from phdnet.config import ConfigError
from phdnet.eval import perturb
from phdnet.eval.perturb import PERTURBATIONS, PerturbationError, parse_perturbation

IN_PROCESS = [
    {"kind": "none"},
    {"kind": "saturation", "factor": 0.2},
    {"kind": "contrast", "factor": 0.6},
    {"kind": "blockwise", "count": 16},
    {"kind": "gaussian_noise", "variance": 0.01},
    {"kind": "gaussian_blur", "kernel": 7},
    {"kind": "jpeg", "quality": 35},
]


@pytest.fixture(scope="module")
def image():
    return np.random.default_rng(0).integers(0, 256, (64, 48, 3), dtype=np.uint8)


def test_every_registered_perturbation_is_covered():
    assert {d["kind"] for d in IN_PROCESS} | {"h264_crf"} == set(PERTURBATIONS.names())


@pytest.mark.parametrize("data", IN_PROCESS, ids=lambda d: d["kind"])
def test_shape_dtype_determinism(data, image):
    original = image.copy()
    perturbation = parse_perturbation(data)
    first, second = perturbation(image), perturbation(image)
    assert first.dtype == np.uint8 and first.shape == image.shape
    assert np.array_equal(first, second)
    assert np.array_equal(image, original), "input was modified"
    assert np.array_equal(first, image) == (data["kind"] == "none")


@pytest.mark.parametrize(("kind", "key", "value"), [("blockwise", "count", 4), ("gaussian_noise", "variance", 0.01)])
def test_seed_tag_and_image_content_change_the_noise(kind, key, value, image):
    a = parse_perturbation({"kind": kind, key: value, "seed_tag": "A"})(image)
    b = parse_perturbation({"kind": kind, key: value, "seed_tag": "B"})(image)
    assert not np.array_equal(a, b)
    other = image.copy()
    other[-1, -1] ^= 1
    noise = parse_perturbation({"kind": kind, key: value, "seed_tag": "A"})(other)
    assert not np.array_equal(noise, a)


@pytest.mark.parametrize("data", [
    {"kind": "nope"},
    {"factor": 1.0},
    {"kind": "saturation"},
    {"kind": "saturation", "factor": -1},
    {"kind": "contrast", "factor": 0.5, "level": 1},
    {"kind": "blockwise", "count": -1},
    {"kind": "gaussian_noise", "variance": -0.1},
    {"kind": "gaussian_blur", "kernel": 8},
    {"kind": "jpeg", "quality": 0},
    {"kind": "h264_crf", "crf": 52},
])
def test_bad_parameters_fail(data):
    with pytest.raises((ConfigError, KeyError)):
        parse_perturbation(data)


@pytest.mark.parametrize("bad", [np.zeros((8, 8, 3), np.float32), np.zeros((8, 8), np.uint8)])
def test_only_uint8_rgb(bad):
    with pytest.raises(ValueError, match="uint8"):
        parse_perturbation({"kind": "none"})(bad)


def test_missing_ffmpeg_raises(monkeypatch, image):
    monkeypatch.setattr(perturb.shutil, "which", lambda name: None)
    perturbation = parse_perturbation({"kind": "h264_crf", "crf": 23})
    with pytest.raises(PerturbationError, match="ffmpeg"):
        perturbation.check_available()
    with pytest.raises(PerturbationError, match="ffmpeg"):
        perturbation(image)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg binary")
def test_h264_round_trip(image):
    out = parse_perturbation({"kind": "h264_crf", "crf": 40})(image[:63, :47])
    assert out.shape == (63, 47, 3) and out.dtype == np.uint8
