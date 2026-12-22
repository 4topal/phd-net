"""phdnet perturbations, blind mask and predict step vs src_v3/evaluate_v3 on real data.

Model outputs are compared on the CPU with the same batch composition on both sides, so equality
is exact. Embeddings are compared with the model's own `embedding` output: evaluate_v3 looks for
other names and never collects it.
"""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"  # load_model_v3 builds a pretrained backbone first

import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields

import huggingface_hub.constants
import numpy as np
import pytest
import torch

import phdnet.eval.predict as predict_module
from phdnet.config import load_config, validate_config
from phdnet.eval.blind_mask import BlindMaskConfig, build_blind_mask
from phdnet.eval.perturb import parse_perturbation
from phdnet.eval.pixel_stats import compute_pixel_stats
from phdnet.eval.predict import PredictConfig, predict
from phdnet.eval.predictions import PixelStats, load_predictions
from phdnet.paths import ProjectPaths
from tests.legacy_io import warm_processed

huggingface_hub.constants.HF_HUB_OFFLINE = True
pytestmark = pytest.mark.equivalence

PATHS = ProjectPaths.from_env()
CHECKPOINT = PATHS.outputs / "ablations" / "00_full" / "seed42" / "best_staged.pt"
BATCH = 16
# catalog entry -> number of evenly spaced frames
SUBSETS = {"ffpp_c23": 64, "dfd_c23": 32, "ffiw10k": 32}
PERTURBED_FRAMES = 32  # of FF++; the CPU forward passes dominate the run time
# phdnet perturbation -> (src type, src level index)
PERTURBED = {
    "noise": ({"kind": "gaussian_noise", "variance": 0.005, "seed_tag": "GNC2"}, "GNC", 2),
    "jpeg": ({"kind": "jpeg", "quality": 50}, "JPEG", 2),
}
SRC_CODES = {"saturation": "CS", "contrast": "CC", "blockwise": "BW", "gaussian_noise": "GNC", "gaussian_blur": "GB", "jpeg": "JPEG"}

if not CHECKPOINT.is_file() or not (PATHS.manifests / "ffpp.json").is_file():
    pytest.skip("trained checkpoint or manifests missing", allow_module_level=True)


@pytest.fixture(scope="module", autouse=True)
def deterministic():
    previous = torch.are_deterministic_algorithms_enabled(), torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    yield
    torch.use_deterministic_algorithms(previous[0])
    torch.set_num_threads(previous[1])


@pytest.fixture(scope="module")
def ev():
    return pytest.importorskip("src_v3.evaluate_v3")


@pytest.fixture(scope="module")
def legacy_data(ev):
    import src_v3.dataset_v3 as ds

    warm_processed(ds, PATHS.processed, "ffpp", "dfd", "ffiw10k")
    return ds


@pytest.fixture(scope="module")
def subsets(ev, legacy_data):
    args = None
    out = {}
    for name, count in SUBSETS.items():
        base = ev._load_benchmark_dataset(name, args, PATHS.processed)
        out[name] = ev._SubsetDataset(base, ev._cap_indices(len(base), count))
    return out


@pytest.fixture(scope="module")
def src_model(ev):
    model, info = ev.load_model_v3("phdnet", "full", str(CHECKPOINT), "cpu")
    assert not info["missing_keys"] and not info["unexpected_keys"]
    return model


def _u8(tensor: torch.Tensor) -> np.ndarray:
    return (tensor.numpy() * 255.0).round().astype(np.uint8).transpose(1, 2, 0).copy()


def _src_perturbation(ev, image, code, level):
    """src_v3's perturbation; for JPEG with the channel order it should have used (known src bug)."""
    if code == "JPEG":
        return ev.apply_perturbation_rgb(np.ascontiguousarray(image[..., ::-1]), code, level)[..., ::-1]
    return ev.apply_perturbation_rgb(image, code, level)


def test_perturbations_are_byte_identical(ev, subsets):
    """Every run of robustness.yaml against src_v3 at the same level, on real face crops."""
    ffpp = subsets["ffpp_c23"]
    images = [ev._tensor_to_rgb_np(ffpp[i]["rgb"]) for i in range(0, len(ffpp), 3)]
    assert len(images) >= 20
    runs = load_config("configs/eval/robustness.yaml")["runs"]
    levels = Counter()
    for run in runs:
        if "perturbation" not in run:
            continue
        spec = run["perturbation"]
        code, level = SRC_CODES[spec["kind"]], int(run["name"].rsplit("_l", 1)[1]) - 1
        value = next(v for k, v in spec.items() if k not in ("kind", "seed_tag"))
        assert value == ev._perturb_values(code)[level]
        perturbation = parse_perturbation(spec)
        for image in images:
            assert np.array_equal(perturbation(image), _src_perturbation(ev, image, code, level)), (code, level)
        levels[code] += 1
    assert levels == {code: 5 for code in SRC_CODES.values()}


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg binary")
def test_h264_is_byte_identical(ev, subsets):
    image = ev._tensor_to_rgb_np(subsets["ffpp_c23"][0]["rgb"])
    for crf in (0, 23, 40):
        assert np.array_equal(parse_perturbation({"kind": "h264_crf", "crf": crf})(image), ev._apply_h264_crf(image, crf))


def test_blind_mask_matches_evaluate_v3(ev, legacy_data, tmp_path):
    items = ev._loader_items(
        legacy_data.load_ffpp_v3_items("train", ["c23"], list(ev.FFPP_MANIPULATIONS), [], PATHS.processed), "train"
    )
    # The arithmetic of calibrate_on_ffpp_val (only the reads are threaded here).
    masked = [
        item for item in items
        if int(item.get("label", 0)) == 1
        and str(item.get("manipulation", "")) in ev.CLEAN_MASKED_MANIPULATIONS
        and item.get("mask_path")
    ]
    pick = np.random.default_rng(42).choice(len(masked), size=min(500, len(masked)), replace=False)
    dataset = ev.UnifiedForensicsDatasetV3(
        items=[masked[int(i)] for i in pick], target_size=224, is_train=False, sbi_mode="none", sbi_prob=0.0,
        include_nt_mask=False, invert_mask_polarity=False, transform_fn=None,
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        samples = list(pool.map(dataset.__getitem__, range(len(dataset))))
    masks = [m for m, _ in map(ev._sample_mask_label, samples) if m is not None and float(m.sum()) > 0]
    expected = ev._mean_masks_array(masks, None, only_positive=True)

    config = BlindMaskConfig(output=str(tmp_path / "blind.npy"))
    actual = np.load(build_blind_mask(config, PATHS))
    assert len(masks) > 400 and actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def _predict(monkeypatch, out, catalog, perturbation, max_frames):
    """Run predict and also return the mask probabilities it handed to the pixel statistics."""
    masks = []

    def spy(prob, target):
        masks.append(prob.copy())
        return compute_pixel_stats(prob, target)

    monkeypatch.setattr(predict_module, "compute_pixel_stats", spy)
    config = validate_config(PredictConfig, {
        "catalog": catalog, "scorer": {"kind": "checkpoint", "checkpoint": str(CHECKPOINT)},
        "perturbation": perturbation, "max_frames": max_frames, "batch_size": BATCH,
        "num_workers": 2, "device": "cpu", "output": str(out),
    })
    return load_predictions(predict(config, PATHS)), np.concatenate(masks)


def _reference(ev, model, dataset):
    return ev.run_inference_on_dataset(
        model=model, dataset=dataset, device="cpu", batch_size=BATCH, num_workers=2,
        collect_masks=True, collect_embeddings=True, max_embeddings=4000,
    )


def _compare(result, masks, info):
    normalise = os.path.normpath
    files = [normalise(PATHS.to_dict()[root] + "/" + rel) for root, _, rel in (f.partition(":") for f in result.face_file)]
    assert files == [normalise(p) for p in info["rgb_paths"]]
    np.testing.assert_array_equal(result.logit, info["logits"])
    np.testing.assert_array_equal(result.her, info["her_global"])
    np.testing.assert_array_equal(result.label, info["labels"])
    np.testing.assert_array_equal(result.video_id, info["raw_video_ids"])
    np.testing.assert_array_equal(result.manipulation, info["manipulations"])
    np.testing.assert_array_equal(masks, info["pred_mask_probs"])
    expected = compute_pixel_stats(info["pred_mask_probs"], info["target_masks"] > 0.5)
    for f in fields(PixelStats):
        np.testing.assert_array_equal(getattr(result.pixel, f.name), getattr(expected, f.name), err_msg=f.name)


@pytest.mark.parametrize("catalog", list(SUBSETS))
def test_predict_matches_evaluate_v3(ev, subsets, src_model, catalog, tmp_path, monkeypatch):
    result, masks = _predict(monkeypatch, tmp_path / "out", catalog, {"kind": "none"}, SUBSETS[catalog])
    info = _reference(ev, src_model, subsets[catalog])
    assert len(result) == SUBSETS[catalog]
    if catalog == "ffpp_c23":
        assert set(result.manipulation) >= {"Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"} and (result.label == 0).any()
    _compare(result, masks, info)
    assert info["z_ccm"] is None  # the known evaluate_v3 omission
    with torch.inference_mode():
        items = [subsets[catalog][i]["rgb"] for i in range(len(subsets[catalog]))]
        embeddings = torch.cat([src_model(torch.stack(items[i : i + BATCH]))["embedding"] for i in range(0, len(items), BATCH)])
    np.testing.assert_array_equal(result.embedding, embeddings.numpy())
    assert result.embedding_index.tolist() == list(range(len(result)))


@pytest.mark.parametrize("name", list(PERTURBED))
def test_perturbed_predict_matches_evaluate_v3(ev, subsets, src_model, name, tmp_path, monkeypatch):
    spec, code, level = PERTURBED[name]
    result, masks = _predict(monkeypatch, tmp_path / "out", "ffpp_c23", spec, PERTURBED_FRAMES)
    base = ev._load_benchmark_dataset("ffpp_c23", None, PATHS.processed)
    base = ev._SubsetDataset(base, ev._cap_indices(len(base), PERTURBED_FRAMES))
    perturbed = ev._PerturbedDataset(base, lambda rgb, lvl: _src_perturbation(ev, rgb, code, lvl), level)
    _compare(result, masks, _reference(ev, src_model, perturbed))
