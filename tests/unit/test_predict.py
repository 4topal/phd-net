"""The predict step on a tiny synthetic catalog, with a scorer whose outputs identify the image."""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"

from dataclasses import replace
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import pytest
import torch
import yaml

from phdnet.config import ConfigError, load_config, validate_config
from phdnet.data.catalog import Catalog
from phdnet.data.schema import FrameRecord, write_manifest
from phdnet.eval.blind_mask import BlindMaskConfig, build_blind_mask
from phdnet.eval.perturb import parse_perturbation
from phdnet.eval.predict import PredictConfig, PredictError, evenly_spaced_indices, predict
from phdnet.eval.predictions import load_predictions
from phdnet.eval.scorer import SCORERS, ScoreBatch, ScorerConfig, parse_scorer
from phdnet.models import ModelConfig, build_model
from phdnet.models.checkpoint import save_checkpoint
from tests.data_fixtures import make_paths

N = 10
BUILDS: list[int] = []


class _BrightnessScorer:
    def score(self, rgb: torch.Tensor, with_mask: bool) -> ScoreBatch:
        # One image at a time: a batched reduction may round differently with the batch position.
        mean = np.array([float(x.mean()) for x in rgb], dtype=np.float32)
        return ScoreBatch(
            logit=mean,
            mask_prob=rgb.mean(dim=1).numpy() if with_mask else None,
            embedding=np.stack([mean, 2 * mean], axis=1),
            her=-mean,
        )


@SCORERS.register("test_brightness")
class _BrightnessConfig(ScorerConfig):
    kind: Literal["test_brightness"] = "test_brightness"

    def files(self, paths):
        return {}

    def build(self, device, paths, input_size):
        BUILDS.append(1)
        return _BrightnessScorer()


def _image(i: int) -> np.ndarray:
    rng = np.random.default_rng(i)
    return np.clip(rng.integers(0, 60, (224, 224, 3)) + 18 * i, 0, 255).astype(np.uint8)


def _mask_of(i: int) -> np.ndarray:
    mask = np.zeros((224, 224), np.uint8)
    mask[20 : 40 + i * 10, 30:120] = 255
    return mask


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """Records 0..3 are real, 4..9 fake; fakes 4..8 have masks."""
    paths = make_paths(tmp_path_factory.mktemp("project"))
    records = []
    for i in range(N):
        face = f"faces/{i}.png"
        (paths.processed / "faces").mkdir(parents=True, exist_ok=True)
        (paths.processed / "masks").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(paths.processed / face), cv2.cvtColor(_image(i), cv2.COLOR_RGB2BGR))
        mask = None
        if 4 <= i <= 8:
            mask = f"masks/{i}.png"
            cv2.imwrite(str(paths.processed / mask), _mask_of(i))
        records.append(FrameRecord(
            dataset="toy", label=int(i >= 4), manipulation="Deepfakes" if i >= 4 else "youtube", compression="c23",
            video_id=f"v{i // 2}", frame_index=i, face_idx=i % 2, face_root="processed", face_path=face, split="test",
            mask_root="processed" if mask else None, mask_path=mask,
        ))
    write_manifest(paths.manifests / "toy.json", records, source={})
    (paths.project / "catalog.yaml").write_text(
        yaml.safe_dump({"entries": {"toy": {"parts": [{"manifest": "toy"}]}, "real_on_real": {"parts": [{"manifest": "toy"}]}}}),
        encoding="utf-8",
    )
    return paths, records


def _config(out: Path, **values) -> PredictConfig:
    base = {
        "catalog": "toy", "catalog_file": "catalog.yaml", "scorer": {"kind": "test_brightness"},
        "device": "cpu", "batch_size": 3, "num_workers": 0, "output": str(out),
    }
    return validate_config(PredictConfig, {**base, **values})


def _expected_logit(i: int) -> float:
    return float(torch.from_numpy(_image(i).astype(np.float32) / 255.0).mean())


def test_order_metadata_and_pixel_statistics(project, tmp_path):
    paths, records = project
    result = load_predictions(predict(_config(tmp_path / "out", num_workers=2), paths))
    assert len(result) == N
    np.testing.assert_allclose(result.logit, [_expected_logit(i) for i in range(N)], rtol=1e-6)
    np.testing.assert_array_equal(result.her, -result.logit)
    assert result.label.tolist() == [r.label for r in records]
    assert result.video_key.tolist() == [r.video_key for r in records]
    assert result.face_file.tolist() == [f"processed:{r.face_path}" for r in records]
    assert result.frame_index.tolist() == list(range(N)) and result.face_idx.tolist() == [i % 2 for i in range(N)]
    assert result.has_mask.tolist() == [4 <= i <= 8 for i in range(N)]
    assert result.real_group.tolist() == [""] * N and result.category.tolist() == [""] * N
    expected_positive = [int((_mask_of(i) > 0).sum()) if 4 <= i <= 8 else 0 for i in range(N)]
    assert result.pixel.n_positive.tolist() == expected_positive
    assert result.embedding.shape == (N, 2) and result.embedding_index.tolist() == list(range(N))
    meta = result.meta
    assert meta["catalog"] == "toy" and meta["perturbation"] == {"kind": "none"} and meta["checkpoint"] is None
    assert set(meta["manifests"]) == {"toy"} and meta["pixel_statistics"] == "computed"
    assert meta["frames_per_second"] > 0 and "git_commit" in meta


def test_max_frames_embedding_cap_and_no_masks(project, tmp_path):
    paths, _ = project
    result = load_predictions(predict(_config(tmp_path / "o", max_frames=5, max_embeddings=3, masks="none"), paths))
    keep = evenly_spaced_indices(N, 5)
    assert result.frame_index.tolist() == keep.tolist() == [0, 2, 4, 7, 9]
    assert result.embedding_index.tolist() == evenly_spaced_indices(5, 3).tolist() == [0, 2, 4]
    np.testing.assert_array_equal(result.embedding[:, 0], result.logit[result.embedding_index])
    assert result.pixel is None and result.meta["pixel_statistics"] == "not requested"
    none = load_predictions(predict(_config(tmp_path / "n", max_embeddings=0), paths))
    assert none.embedding is None and none.embedding_index is None


def test_perturbation_is_applied_to_the_uint8_image(project, tmp_path):
    paths, _ = project
    spec = {"kind": "gaussian_noise", "variance": 0.01}
    result = load_predictions(predict(_config(tmp_path / "o", perturbation=spec, masks="none"), paths))
    noisy = [parse_perturbation(spec)(_image(i)) for i in range(N)]
    expected = [float(torch.from_numpy(x.astype(np.float32) / 255.0).mean()) for x in noisy]
    np.testing.assert_allclose(result.logit, expected, rtol=1e-6)


def test_reuse_overwrite_and_mismatch(project, tmp_path):
    paths, _ = project
    out = tmp_path / "o"
    predict(_config(out), paths)
    built, stamp = len(BUILDS), (out / "predictions.npz").stat().st_mtime_ns
    predict(_config(out, num_workers=1), paths)  # worker count does not change the content
    assert len(BUILDS) == built and (out / "predictions.npz").stat().st_mtime_ns == stamp
    with pytest.raises(PredictError, match="max_frames"):
        predict(_config(out, max_frames=4), paths)
    predict(_config(out, max_frames=4, overwrite=True), paths)
    assert len(load_predictions(out)) == 4


def test_a_changed_checkpoint_is_not_silently_reused(project, tmp_path):
    paths, _ = project
    torch.manual_seed(0)
    model = build_model(ModelConfig().weights_from_file())
    checkpoint = tmp_path / "model.pt"
    save_checkpoint(checkpoint, model)
    config = _config(tmp_path / "o", scorer={"kind": "checkpoint", "checkpoint": str(checkpoint)}, max_frames=3)
    result = load_predictions(predict(config, paths))
    assert result.meta["checkpoint"]["sha256"] and result.meta["model_config"]["kind"] == "phdnet"
    assert result.embedding.shape == (3, 128) and len(result.pixel) == 3
    save_checkpoint(checkpoint, model, meta={"changed": True})
    with pytest.raises(PredictError, match="files_sha256"):
        predict(config, paths)


def test_multiple_runs_share_one_scorer(project, tmp_path):
    paths, _ = project
    runs = [
        {"catalog": "toy"},
        {"catalog": "toy", "perturbation": {"kind": "jpeg", "quality": 20}},
        {"name": "fakes", "filters": {"labels": [1]}, "masks": "none"},
    ]
    built = len(BUILDS)
    out = predict(_config(tmp_path / "o", runs=runs), paths)
    assert len(BUILDS) == built + 1
    assert sorted(p.name for p in out.iterdir()) == ["fakes", "toy", "toy__jpeg_quality20"]
    assert len(load_predictions(out / "fakes")) == 6 and load_predictions(out / "toy").pixel is not None
    predict(_config(tmp_path / "o", runs=runs), paths)
    assert len(BUILDS) == built + 1, "finished runs must not load the scorer"


def test_runs_with_the_same_folder_fail_before_scoring(project, tmp_path):
    paths, _ = project
    built = len(BUILDS)
    with pytest.raises(ConfigError, match="same folder"):
        predict(_config(tmp_path / "o", runs=[{}, {"max_frames": 2}]), paths)
    assert len(BUILDS) == built and not (tmp_path / "o").exists()


def test_real_on_real(project, tmp_path):
    paths, _ = project
    with pytest.raises(ConfigError, match="real_on_real"):
        predict(_config(tmp_path / "x", catalog="real_on_real"), paths)

    def run(name, **extra):
        config = _config(tmp_path / name, catalog="real_on_real", real_on_real={"seed": 3}, **extra)
        return load_predictions(predict(config, paths))

    first, again, subset = run("a"), run("b", num_workers=2), run("c", max_frames=2)
    assert len(first) == 4 and first.label.tolist() == [0] * 4 and first.has_mask.all()
    assert set(first.manipulation) == {"real_on_real"} and first.video_key[0] == "toy/real_on_real/c23/v0"
    assert first.pixel.n_positive.sum() == 0
    np.testing.assert_array_equal(first.logit, again.logit)
    np.testing.assert_array_equal(subset.logit, first.logit[[0, 3]])


def test_blind_mask(project, tmp_path):
    paths, records = project
    config = BlindMaskConfig(catalog="toy", catalog_file="catalog.yaml", count=3, output=str(tmp_path / "blind.npy"))
    mask = np.load(build_blind_mask(config, paths))
    masked = [i for i, r in enumerate(records) if r.has_mask]
    pick = np.random.default_rng(42).choice(len(masked), size=3, replace=False)
    expected = sum((_mask_of(masked[int(i)]) > 0).astype(np.float32) for i in pick) / np.float32(3)
    assert mask.dtype == np.float32 and np.array_equal(mask, expected)
    info = yaml.safe_load((tmp_path / "blind.json").read_text(encoding="utf-8"))
    assert info["used"] == 3 and info["seed"] == 42 and set(info["manifests"]) == {"toy"}
    result = load_predictions(predict(_config(tmp_path / "o", scorer={"kind": "constant_mask", "mask": config.output}), paths))
    assert not result.logit.any() and result.embedding is None
    np.testing.assert_allclose(result.pixel.prob_sum, np.full(N, mask.astype(np.float64).sum()))
    with pytest.raises(ValueError, match="no masked fakes"):
        build_blind_mask(config.model_copy(update={"manipulations": ("FaceSwap",)}), paths)


@pytest.mark.parametrize("name", ["ffpp_test", "val", "cross_dataset", "robustness", "robustness_crf"])
def test_shipped_configs_are_valid(name):
    data = load_config(f"configs/eval/{name}.yaml", ["scorer.checkpoint=x.pt", "output=out"])
    config = validate_config(PredictConfig, data)
    parse_scorer(config.scorer)
    catalog = Catalog.from_yaml("configs/data/catalog.yaml", make_paths(Path("unused")))
    for run in config.runs:
        catalog.entry(run.catalog or config.catalog)
        parse_perturbation(run.perturbation or config.perturbation)
    if name == "cross_dataset":
        listed = {run.catalog for run in config.runs}
        train_or_val = {n for n in catalog.names() if n.endswith(("_train", "_val"))}
        assert listed == set(catalog.names()) - train_or_val - {"ffpp_c23", "ffpp_c40", "celebdf_v2"}


def test_shipped_blind_mask_config_is_valid():
    validate_config(BlindMaskConfig, load_config("configs/eval/blind_mask.yaml", ["output=x.npy"]))


def test_pixel_metrics_need_at_least_one_mask(project, tmp_path):
    paths, records = project
    bare = [replace(r, mask_root=None, mask_path=None) for r in records]
    write_manifest(paths.manifests / "bare.json", bare, source={})
    (paths.project / "bare.yaml").write_text(
        yaml.safe_dump({"entries": {"bare": {"parts": [{"manifest": "bare"}]}}}), encoding="utf-8")
    selection = {"catalog": "bare", "catalog_file": "bare.yaml"}
    with pytest.raises(PredictError, match="no fake of 'bare' has a mask"):
        predict(_config(tmp_path / "a", **selection), paths)
    assert load_predictions(predict(_config(tmp_path / "b", masks="none", **selection), paths)).pixel is None
    # Reals alone have nothing to localise, but their false-positive pixels are measured.
    reals = predict(_config(tmp_path / "c", filters={"labels": [0]}, **selection), paths)
    assert load_predictions(reals).pixel is not None
