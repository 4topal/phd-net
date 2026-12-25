"""Rival detectors behind the phdnet Scorer interface, measured by the same queue as PHD-Net.

    .\\benchmarks\\rivals\\run.ps1 --list          then without --list; every option of `phdnet measure` works

The models of dgx.yaml are the default; `--config benchmarks/rivals/official.yaml` takes the authors' own weights.

The architectures come from the authors' repositories (/sota/repos), the weights from /sota/weights. Preprocessing follows
the wrapper delivered with the DGX weights: bilinear resize to the model's input, then the model's own normalisation.
Masks are judged at 224 px like those of PHD-Net and the blind mask, whatever the size of the input crops.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from phdnet.data import dataset
from phdnet.eval import measure, predict
from phdnet.eval.pixel_stats import compute_pixel_stats
from phdnet.eval.predictions import PixelStats
from phdnet.eval.scorer import SCORERS, Precision, ScoreBatch, ScorerConfig, _check_batch, _host, resolve_path, sigmoid_float32
from phdnet.paths import ProjectPaths

REPOS = Path("/sota/repos")
MASK_SIZE = 224


def _pixel_stats_224(prob: np.ndarray, target: np.ndarray) -> PixelStats:
    """``target`` comes at the crop size; nearest resize of it is what FrameDataset gives PHD-Net at 224 px."""
    side = (MASK_SIZE, MASK_SIZE)
    small = [cv2.resize(t.astype(np.uint8), side, interpolation=cv2.INTER_NEAREST) > 0 for t in target]
    return compute_pixel_stats(prob, np.stack(small))


predict.compute_pixel_stats = _pixel_stats_224

_read_with_cv2 = dataset.read_rgb


def _read_rgb(path: Path | str) -> np.ndarray | None:
    """OpenCV 4.10 of this image has no GIF reader (247 MidJourney fakes of DF40); that of PHD-Net has."""
    if str(path).lower().endswith(".gif"):
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB")).copy()
    return _read_with_cv2(path)


dataset.read_rgb = _read_rgb


def _import_path(repo: str) -> None:
    sys.path.insert(0, str(REPOS / repo))


def _mdlnet() -> nn.Module:
    _import_path("MDL-Net")
    from model.MDL_Model import MDL_Model

    return MDL_Model(num_classes=2, backbone_name="efficientnet-b4", pretrained=False)


class _Sbi(nn.Module):
    """``Detector`` of SelfBlendedImages without its constructor, which downloads ImageNet weights."""

    def __init__(self) -> None:
        super().__init__()
        from efficientnet_pytorch import EfficientNet

        self.net = EfficientNet.from_name("efficientnet-b4", num_classes=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _laanet() -> nn.Module:
    _import_path("LAA-Net")
    from models.networks.pose_efficientNet import PoseEfficientNet

    return PoseEfficientNet(
        model_name="efficientnet-b4", in_channels=3, num_layers="B4", include_top=False, include_hm_decoder=True, head_conv=64,
        use_c2=False, use_c3=True, use_c4=True, use_c51=True, efpn=True, tfpn=False, se_layer=False,
        heads={"hm": 1, "cls": 1, "cstency": 256},
    )


# arch -> (constructor, input size, mean, std)
_IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
ARCHS: dict[str, tuple[Any, int, tuple[float, ...], tuple[float, ...]]] = {
    "mdlnet": (_mdlnet, 256, *_IMAGENET),
    "sbi": (_Sbi, 380, (0.0,) * 3, (1.0,) * 3),
    "laanet": (_laanet, 384, (0.5,) * 3, (0.5,) * 3),
}


class RivalScorer:
    def __init__(self, arch: str, state: dict[str, torch.Tensor], device: torch.device, precision: Precision, info: dict[str, Any]) -> None:
        build, self.size, mean, std = ARCHS[arch]
        model = build()
        model.load_state_dict(state, strict=True)
        self.arch, self.device, self.precision, self.model_config = arch, device, precision, info
        self.model = model.to(device).eval()
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    def score(self, rgb: torch.Tensor, with_mask: bool) -> ScoreBatch:
        _check_batch(rgb)
        side = rgb.shape[-2:]
        mask = None
        with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.precision == "bf16"):
            x = rgb.to(self.device, non_blocking=True)
            if tuple(side) != (self.size, self.size):
                x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
            x = (x - self.mean) / self.std
            if self.arch == "mdlnet":
                two, _, seg = self.model(x, mask=None)  # never the ground-truth mask
                logit = two[:, 1].float() - two[:, 0].float()
                if with_mask:
                    mask = seg[:, 1:2].float() - seg[:, 0:1].float()
                    mask = F.interpolate(mask, size=(MASK_SIZE, MASK_SIZE), mode="bilinear", align_corners=False)
            elif self.arch == "sbi":
                two = self.model(x).float()
                logit = two[:, 1] - two[:, 0]
            else:  # its heatmap marks blending points, not the manipulated region: no mask is reported
                logit = self.model(x)[0]["cls"].float()
        return ScoreBatch(
            logit=_host(logit).reshape(rgb.shape[0]),
            mask_prob=None if mask is None else sigmoid_float32(_host(mask[:, 0])),
        )


@SCORERS.register("rival")
class RivalScorerConfig(ScorerConfig):
    kind: Literal["rival"] = "rival"
    arch: Literal["mdlnet", "sbi", "laanet"]
    checkpoint: str
    precision: Precision = "fp32"

    def files(self, paths: ProjectPaths) -> dict[str, Path]:
        return {"checkpoint": resolve_path(self.checkpoint, paths)}

    def build(self, device: torch.device, paths: ProjectPaths, input_size: int) -> RivalScorer:
        # weights_only: the file may hold tensors and plain values, never code
        data = torch.load(resolve_path(self.checkpoint, paths), map_location="cpu", weights_only=True)
        # DGX: model_state_dict, SelfBlendedImages: model, LAA-Net: state_dict
        key = next(k for k in ("model_state_dict", "model", "state_dict") if k in data)
        state = {k.removeprefix("module."): v for k, v in data[key].items()}
        info = {k: v for k, v in data.items() if isinstance(v, (str, int, float, bool))}
        return RivalScorer(self.arch, state, device, self.precision, {"arch": self.arch, **info})


if __name__ == "__main__":
    sys.exit(measure.main(["--config", "benchmarks/rivals/dgx.yaml", *sys.argv[1:]]))
