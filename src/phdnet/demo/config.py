"""Demo settings (``configs/demo/*.yaml``)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from phdnet.config import StrictModel, load_config, validate_config
from phdnet.extract.jobs import MaskLookup, ffpp_mask_video
from phdnet.paths import ProjectPaths

DEFAULT_CONFIG = "configs/demo/demo.yaml"


class DemoConfig(StrictModel):
    checkpoint: str = "weights/phdnet_v3_seed42.pt"
    calibration: str = "configs/seed42/calibration.json"
    extract_config: str = "configs/extract/retinaface_32f.yaml"
    examples: str = "configs/demo/examples.yaml"
    expected: str = "configs/seed42/expected.json"  # measured results shown on the page
    device: Literal["auto", "cuda", "cpu"] = "auto"
    input_size: int = Field(224, gt=0)
    batch_size: int = Field(32, gt=0)
    display_max_side: int = Field(1280, gt=0)  # longest side of the images shown, not of the analysed frames
    max_upload_mb: int = Field(200, gt=0)
    max_kept_results: int = Field(10, gt=0)


class Example(StrictModel):
    """One FF++ or Celeb-DF v2 test video, named by class and id; the file stays in the dataset folder."""

    id: str = Field(pattern=r"^[a-z0-9_-]+$")
    manipulation: Literal[
        "youtube", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures",  # FF++
        "Celeb-real", "YouTube-real", "Celeb-synthesis",  # Celeb-DF v2
    ]
    video_id: str = Field(pattern=r"^[a-z0-9]+(_[a-z0-9]+)*$")
    compression: Literal["c23", "c40"] = "c23"  # FF++ only
    failure: bool = False  # the model decides this one wrongly; shown to illustrate a limit

    @property
    def label(self) -> int:
        return 0 if self.manipulation in ("youtube", "Celeb-real", "YouTube-real") else 1

    @property
    def dataset(self) -> Literal["ffpp", "celebdf"]:
        return "celebdf" if self.manipulation in ("Celeb-real", "YouTube-real", "Celeb-synthesis") else "ffpp"

    @property
    def group(self) -> Literal["ffpp", "hard"]:
        """``hard``: conditions the model was not trained on, and known errors."""
        return "ffpp" if self.dataset == "ffpp" and self.compression == "c23" and not self.failure else "hard"


class ExampleList(StrictModel):
    examples: tuple[Example, ...]


def resolve(value: str, paths: ProjectPaths) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else paths.project / path


def load_demo_config(path: str, overrides: list[str], paths: ProjectPaths) -> DemoConfig:
    return validate_config(DemoConfig, load_config(resolve(path, paths), overrides))


def load_examples(config: DemoConfig, paths: ProjectPaths) -> ExampleList:
    examples = validate_config(ExampleList, load_config(resolve(config.examples, paths)))
    ids = [example.id for example in examples.examples]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{config.examples}: example ids must be unique")
    return examples


def example_mask(example: Example, paths: ProjectPaths) -> Path | None:
    """The dataset's own mask video (the region that was really changed); None when there is none."""
    if example.dataset != "ffpp" or example.label == 0:
        return None
    return ffpp_mask_video(MaskLookup(), paths.ffpp, example.manipulation, example.video_id)


def example_video(example: Example, paths: ProjectPaths) -> Path | None:
    """The video of an example (FF++ in either folder layout); None when it is not on this computer."""
    if example.dataset == "celebdf":
        path = paths.celebdf / example.manipulation / f"{example.video_id}.mp4"
        return path if path.is_file() else None
    group = "original_sequences" if example.label == 0 else "manipulated_sequences"
    for folder in (paths.ffpp / group / example.manipulation, paths.ffpp / example.manipulation):
        path = folder / example.compression / "videos" / f"{example.video_id}.mp4"
        if path.is_file():
            return path
    return None
