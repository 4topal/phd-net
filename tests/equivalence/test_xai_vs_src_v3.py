"""phdnet.xai vs src_v3/xai_v3 on real FF++ c23 test faces with the trained full model (CPU).

Everything is compared for exact equality. Two things are aligned on the reference side:
- its forward chunks are cut to the phdnet batch size (float results depend on batch composition);
- its perturbed image is made 8-bit, and JPEG is encoded in BGR order (both intentional differences:
  src_v3 perturbs a float image and swaps red and blue inside the JPEG codec).
Two formulas differ on purpose and are checked by unit tests instead: Grad-CAM++ (src_v3's alpha is not the
published one) and the reset of the DFSC gates in the last sanity stage.
Curves are compared with cheaper parameters than the defaults; the code path is the same.
"""

from __future__ import annotations

import inspect
import os

os.environ["HF_HUB_OFFLINE"] = "1"  # load_model_v3 builds a pretrained backbone first

import huggingface_hub.constants
import numpy as np
import pytest
import torch

from phdnet.config import validate_config
from phdnet.data.catalog import Catalog
from phdnet.models.checkpoint import load_checkpoint
from phdnet.paths import ProjectPaths
from phdnet.xai.context import ModelParts, Predictor, parse_analysis
from phdnet.xai.readout import intrinsic_readout
from phdnet.xai.run import XaiConfig, _contexts
from phdnet.xai.sampling import select_frames
from phdnet.xai.sanity import cascading_randomisation
from phdnet.xai.values import Undefined
from tests.legacy_io import warm_processed

huggingface_hub.constants.HF_HUB_OFFLINE = True
pytestmark = pytest.mark.equivalence

PATHS = ProjectPaths.from_env()
CHECKPOINT = PATHS.outputs / "ablations" / "00_full" / "seed42" / "best_staged.pt"
BATCH = 16
FACES = (0, 1, 3)  # of the one-per-group selection: real, Deepfakes, FaceSwap
CHEAP = {"steps": 4, "n_subsets": 8, "grid": 4}  # the defaults take five times as long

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
def xv():
    """src_v3/xai_v3 with its batch size and perturbation input aligned (see module docstring)."""
    xai = pytest.importorskip("src_v3.xai_v3")
    original_probs, original_perturb = xai._predict_probs_batch, xai.apply_perturbation_rgb
    perturbed: list[str] = []

    def chunked(model, x, device):
        return np.concatenate([original_probs(model, chunk, device) for chunk in x.split(BATCH)])

    def eight_bit(rgb, kind, level):
        image = (rgb * 255.0).round().astype(np.uint8)
        perturbed.append(kind)  # src silently falls back to other strengths if this call ever fails
        if kind == "JPEG":
            return np.ascontiguousarray(original_perturb(np.ascontiguousarray(image[..., ::-1]), kind, level)[..., ::-1])
        return original_perturb(image, kind, level)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(xai, "_predict_probs_batch", chunked)
        patch.setattr(xai, "apply_perturbation_rgb", eight_bit)
        xai.perturbed_calls = perturbed
        yield xai


@pytest.fixture(scope="module")
def legacy_data(xv):
    import src_v3.dataset_v3 as ds

    warm_processed(ds, PATHS.processed, "ffpp")
    return ds


def _config(per_group: int) -> XaiConfig:
    return validate_config(
        XaiConfig,
        {"checkpoint": str(CHECKPOINT), "output": "unused", "per_group": per_group, "batch_size": BATCH,
         "device": "cpu", "analyses": [{"kind": "method_agreement"}]},
    )


@pytest.fixture(scope="module")
def predictor():
    loaded = load_checkpoint(CHECKPOINT)
    return Predictor(loaded.model, ModelParts.from_config(loaded.config), "cpu", BATCH)


@pytest.fixture(scope="module")
def src_model(xv):
    model, info = xv.load_model_v3("phdnet", "full", str(CHECKPOINT), "cpu")
    assert not info["missing_keys"] and not info["unexpected_keys"]
    return model


@pytest.fixture(scope="module")
def faces(xv, legacy_data, predictor):
    """``[(src sample, phdnet context)]``."""
    src = xv._load_real_samples(PATHS.processed, 1, 42, "cpu")
    contexts = _contexts(_config(1), predictor, PATHS)
    pairs = [(src[i], contexts[i]) for i in FACES]
    for sample, context in pairs:
        assert sample["meta"]["video_id"] == context.info.video_id
        np.testing.assert_array_equal(context.rgb[0].numpy().transpose(1, 2, 0), sample["rgb"])
        np.testing.assert_array_equal(context.gt_mask, sample["mask"])
    return pairs


@pytest.fixture(scope="module")
def src_results(xv, src_model, faces):
    out = []
    for sample, _ in faces:
        rgb, tensor = sample["rgb"], xv._rgb_to_tensor(sample["rgb"], "cpu")
        cams = xv.compute_multi_cam_and_phda(src_model, tensor, "cpu")
        cam = cams["layercam"]
        out.append(
            {
                "cams": cams,
                "alignment": xv.compute_mask_cam_alignment(cam, cams["pred_mask_224"], sample["mask"]),
                "deletion": xv.compute_deletion_insertion_auc(src_model, rgb, cam, "cpu", steps=CHEAP["steps"]),
                "faithfulness": xv.compute_faithfulness_correlation(
                    src_model, rgb, cam, "cpu", n_subsets=CHEAP["n_subsets"], grid=CHEAP["grid"]
                ),
                "irof": xv.compute_patch_irof(src_model, rgb, cam, "cpu", grid=CHEAP["grid"]),
                "dct": xv.compute_dct_band_causality(src_model, tensor, "cpu"),
                "stability": xv.compute_perturbation_ecs(src_model, rgb, cam, "cpu"),
                "anatomy": xv.compute_anatomical_evidence(
                    cam, cams["pred_mask_224"], cams["qpc_map_224"], cams["her_global"], cams["prob"]
                ),
            }
        )
    assert xv.perturbed_calls == ["GNC", "GB", "JPEG"] * len(faces)
    return out


class _ItemsOnly:
    """Stands in for the src_v3 dataset: the selection is compared without decoding 160 images."""

    def __init__(self, items, **_):
        self.items = items

    def __getitem__(self, index):
        item = self.items[index]
        return {
            "rgb": np.zeros((3, 224, 224), dtype=np.float32), "mask": torch.zeros(1, 224, 224),
            "label": item["label"], "manipulation": item["manipulation"], "video_id": item["video_id"],
            "frame_index": item["frame_index"], "rgb_path": item["rgb_path"], "has_mask": False,
        }


def test_same_frames_are_selected_for_seed_42(xv, legacy_data):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(xv, "UnifiedForensicsDatasetV3", _ItemsOnly)
        src = xv._load_real_samples(PATHS.processed, 32, 42, "cpu")
    catalog = Catalog.from_yaml(PATHS.project / "configs" / "data" / "catalog.yaml", PATHS)
    config = _config(32)
    ours = select_frames(catalog.records(config.catalog), config.groups, config.per_group, config.seed)
    assert len(src) == len(ours) == 160
    for sample, (group, record) in zip(src, ours):
        meta = sample["meta"]
        assert (meta["group"], meta["video_id"], meta["frame_index"]) == (group, record.video_id, record.frame_index)
        assert meta["rgb_path"].replace("\\", "/").endswith(record.face_path)


def test_cams_shares_and_method_agreement(faces, src_results):
    assert [context.info.group for _, context in faces] == ["real", "Deepfakes", "FaceSwap"]
    agreement = parse_analysis({"kind": "method_agreement"})
    for (_, context), src in zip(faces, src_results):
        src, clean = src["cams"], context.clean
        for name in ("layercam", "gradcam"):
            np.testing.assert_array_equal(clean.cams[name], src[name], err_msg=name)
        np.testing.assert_array_equal(clean.share.spatial_map, src["spatial_map"])
        np.testing.assert_array_equal(clean.share.frequency_map, src["freq_map"])
        np.testing.assert_array_equal(clean.mask_prob, src["pred_mask_224"])
        np.testing.assert_array_equal(clean.phase_map, src["qpc_map_224"])
        assert (clean.share.spatial, clean.logit, clean.prob, clean.her) == (
            src["spatial_share"], src["logit"], src["prob"], src["her_global"])
        shares = parse_analysis({"kind": "phda"})(context)
        assert (shares["spatial_share"], shares["freq_share"]) == (src["spatial_share"], src["freq_share"])
        ours = agreement(context)
        assert ours["pairs"]["layercam_gradcam"] == src["ecs_methods"]["pairs"]["layercam_gradcam"]


def _assert_matches(ours: dict, src: dict, keys) -> None:
    """Equal, except that src_v3 writes None where phdnet names the reason."""
    for key in keys:
        if isinstance(ours[key], Undefined):
            assert src[key] is None, (key, src[key])
        else:
            assert ours[key] == src[key], key


def test_alignment_and_anatomy(faces, src_results):
    for (_, context), src in zip(faces, src_results):
        ours = parse_analysis({"kind": "alignment"})(context)
        _assert_matches(ours, src["alignment"], src["alignment"])
        ours = parse_analysis({"kind": "anatomy"})(context)
        assert ours == src["anatomy"]


def _check_curves(context, deletion: dict, faithfulness: dict, irof: dict, params: dict) -> None:
    ours = parse_analysis({"kind": "deletion_insertion", "steps": params["steps"]})(context)
    assert ours == deletion
    ours = parse_analysis(
        {"kind": "faithfulness_correlation", "n_subsets": params["n_subsets"], "grid": params["grid"]}
    )(context)
    assert (ours["mu_f"], ours["attribution_sums"], ours["prob_drops"]) == (
        faithfulness["mu_f"], faithfulness["attr_sums"], faithfulness["prob_drops"])
    ours = parse_analysis({"kind": "irof", "grid": params["grid"]})(context)
    assert (ours["irof_score"], ours["del_patch_auc"], ours["curve"]) == (
        irof["irof_score"], irof["del_patch_auc"], irof["curve"])


def test_faithfulness_curves(faces, src_results):
    for (_, context), src in zip(faces, src_results):
        _check_curves(context, src["deletion"], src["faithfulness"], src["irof"], CHEAP)


def test_default_parameters_are_those_of_src(xv):
    def default(function, name):
        return inspect.signature(function).parameters[name].default

    assert parse_analysis({"kind": "deletion_insertion"}).steps == default(xv.compute_deletion_insertion_auc, "steps")
    faithfulness = parse_analysis({"kind": "faithfulness_correlation"})
    for name in ("n_subsets", "grid", "seed"):
        assert getattr(faithfulness, name) == default(xv.compute_faithfulness_correlation, name), name
    assert parse_analysis({"kind": "irof"}).grid == default(xv.compute_patch_irof, "grid")


def test_dct_causality_and_stability(faces, src_results):
    for (_, context), src in zip(faces, src_results):
        ours = parse_analysis({"kind": "dct_bands"})(context)
        assert ours == src["dct"]
        ours = parse_analysis({"kind": "stability"})(context)
        assert ours == src["stability"]


def test_sanity_and_readout(xv, src_model, predictor, faces):
    tensors = [xv._rgb_to_tensor(sample["rgb"], "cpu") for sample, _ in faces]
    src = xv.compute_adebayo_sanity(src_model, tensors, "cpu")
    names, rows = cascading_randomisation(predictor, [context for _, context in faces])
    assert names == list(src["stages"])
    for name, stage_rows in list(zip(names, rows))[:-1]:  # the last stage resets the gates differently
        for key in ("pearson", "spearman", "ssim"):
            values = [row[key] for row in stage_rows]
            assert not any(isinstance(v, Undefined) for v in values)
            assert float(np.mean(values)) == src["stages"][name][key], (name, key)

    src, ours = xv.extract_intrinsic_xai_readout(src_model), intrinsic_readout(predictor.model)
    assert ours["freq_gate_logits_3x8x8"] == src["freq_gate_8x8"]
    assert ours["band_scales"] == src["band_scales"] and ours["phase_gate_alpha"] == src["phase_gate_alpha"]
    for block in ("dfsc_28", "dfsc_14"):
        for gamma in ("gamma_s", "gamma_f"):
            np.testing.assert_array_equal(ours[block][gamma], np.ravel(src[block][gamma]))
