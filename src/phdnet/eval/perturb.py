"""Robustness perturbations: uint8 RGB in, uint8 RGB out, deterministic per image.

The arithmetic is that of ``apply_perturbation_rgb`` / ``_apply_h264_crf`` in the reference (byte-identical
outputs, except JPEG: see there), but each perturbation takes its strength as an explicit value instead of a level index.
New perturbations are added by registering a :class:`Perturbation` subclass in ``PERTURBATIONS``.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import Field, field_validator

from phdnet.config import ConfigError, StrictModel, validate_config
from phdnet.registry import Registry


class PerturbationError(RuntimeError):
    """A perturbation could not be applied. Returning the clean image would fake robustness."""


class Perturbation(StrictModel):
    def check_available(self) -> None:
        """Raise before any work when an external tool is missing."""

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"perturbations take uint8 HxWx3 RGB, got {rgb.dtype} {rgb.shape}")
        return self._apply(rgb)

    def _apply(self, rgb: np.ndarray) -> np.ndarray:
        raise NotImplementedError


PERTURBATIONS: Registry[type[Perturbation]] = Registry("perturbation")


def parse_perturbation(data: dict[str, Any]) -> Perturbation:
    if "kind" not in data:
        raise ConfigError(f"perturbation needs a 'kind'; available: {', '.join(PERTURBATIONS.names())}")
    return validate_config(PERTURBATIONS.get(data["kind"]), data)


def _unit(rgb: np.ndarray) -> np.ndarray:
    return np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    return (np.clip(arr, 0.0, 1.0) * 255.0).round().clip(0, 255).astype(np.uint8)


def _image_rng(rgb: np.ndarray, seed_tag: str) -> np.random.Generator:
    """Seeded by image content and tag, so an image gets the same noise in every run and order."""
    seed = zlib.crc32(np.ascontiguousarray(rgb).tobytes()) ^ zlib.crc32(seed_tag.encode("utf-8"))
    return np.random.default_rng(seed & 0xFFFFFFFF)


@PERTURBATIONS.register("none")
class NoPerturbation(Perturbation):
    kind: Literal["none"] = "none"

    def _apply(self, rgb: np.ndarray) -> np.ndarray:
        return rgb


@PERTURBATIONS.register("saturation")
class Saturation(Perturbation):
    """CS: HSV saturation multiplied by ``factor``."""

    kind: Literal["saturation"] = "saturation"
    factor: float = Field(ge=0.0)

    def _apply(self, rgb: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(_unit(rgb), cv2.COLOR_RGB2HSV)
        hsv[..., 1] = np.clip(hsv[..., 1] * float(self.factor), 0.0, 1.0)
        return _to_uint8(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))


@PERTURBATIONS.register("contrast")
class Contrast(Perturbation):
    """CC: distance from the image mean multiplied by ``factor``."""

    kind: Literal["contrast"] = "contrast"
    factor: float = Field(ge=0.0)

    def _apply(self, rgb: np.ndarray) -> np.ndarray:
        arr = _unit(rgb)
        mean = float(arr.mean())
        return _to_uint8((arr - mean) * float(self.factor) + mean)


@PERTURBATIONS.register("blockwise")
class Blockwise(Perturbation):
    """BW: ``count`` random 16x16 blocks painted with the mean colour."""

    kind: Literal["blockwise"] = "blockwise"
    count: int = Field(ge=0)
    seed_tag: str = "BW"  # The reference used "BW<level index>"

    def _apply(self, rgb: np.ndarray) -> np.ndarray:
        arr = _unit(rgb)
        height, width = arr.shape[:2]
        block = min(16, height, width)
        rng = _image_rng(rgb, self.seed_tag)
        mean_color = arr.reshape(-1, 3).mean(axis=0)
        for _ in range(self.count):
            y0 = int(rng.integers(0, height - block + 1))
            x0 = int(rng.integers(0, width - block + 1))
            arr[y0 : y0 + block, x0 : x0 + block] = mean_color
        return _to_uint8(arr)


@PERTURBATIONS.register("gaussian_noise")
class GaussianNoise(Perturbation):
    """GNC: independent Gaussian noise per channel, ``variance`` on the [0, 1] scale."""

    kind: Literal["gaussian_noise"] = "gaussian_noise"
    variance: float = Field(ge=0.0)
    seed_tag: str = "GNC"  # The reference used "GNC<level index>"

    def _apply(self, rgb: np.ndarray) -> np.ndarray:
        arr = _unit(rgb)
        noise = _image_rng(rgb, self.seed_tag).normal(0.0, math.sqrt(self.variance), size=arr.shape)
        return _to_uint8(arr + noise.astype(np.float32))


@PERTURBATIONS.register("gaussian_blur")
class GaussianBlur(Perturbation):
    """GB: Gaussian blur with an odd ``kernel`` size and the sigma OpenCV derives from it."""

    kind: Literal["gaussian_blur"] = "gaussian_blur"
    kernel: int = Field(ge=1)

    @field_validator("kernel")
    @classmethod
    def _odd(cls, value: int) -> int:
        if value % 2 == 0:
            raise ValueError(f"kernel must be odd, got {value}")
        return value

    def _apply(self, rgb: np.ndarray) -> np.ndarray:
        return _to_uint8(cv2.GaussianBlur(_unit(rgb), (self.kernel, self.kernel), 0))


@PERTURBATIONS.register("jpeg")
class Jpeg(Perturbation):
    kind: Literal["jpeg"] = "jpeg"
    quality: int = Field(ge=1, le=100)

    def _apply(self, rgb: np.ndarray) -> np.ndarray:
        # The reference passed RGB to OpenCV, which expects BGR: red and blue were swapped inside the codec, so
        # the chroma was compressed with the wrong weights. Intentional difference.
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if ok else None
        if decoded is None:
            raise PerturbationError(f"JPEG round trip failed at quality {self.quality}")
        return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


@PERTURBATIONS.register("h264_crf")
class H264Crf(Perturbation):
    """One-frame H.264 (libx264, yuv420p) round trip through the ``ffmpeg`` binary."""

    kind: Literal["h264_crf"] = "h264_crf"
    crf: int = Field(ge=0, le=51)

    def check_available(self) -> None:
        if shutil.which("ffmpeg") is None:
            raise PerturbationError("h264_crf needs the ffmpeg binary, which is not on PATH")

    def _apply(self, rgb: np.ndarray) -> np.ndarray:
        self.check_available()
        with tempfile.TemporaryDirectory(prefix="phdnet_h264_") as folder:
            source, video, frame = (str(Path(folder) / name) for name in ("in.png", "tmp.mp4", "out.png"))
            if not cv2.imwrite(source, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise PerturbationError(f"cannot write {source}")
            _ffmpeg("-i", source, "-c:v", "libx264", "-crf", str(self.crf), "-pix_fmt", "yuv420p",
                    "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", video)
            _ffmpeg("-i", video, "-frames:v", "1", frame)
            decoded = cv2.imread(frame, cv2.IMREAD_COLOR)
        if decoded is None:
            raise PerturbationError(f"ffmpeg produced no frame at crf {self.crf}")
        out = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        if out.shape[:2] != rgb.shape[:2]:  # odd sizes are truncated to even ones by the encoder
            out = cv2.resize(out, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        return out


def _ffmpeg(*args: str) -> None:
    result = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise PerturbationError(f"ffmpeg failed ({result.returncode}): {result.stderr.strip()}")
