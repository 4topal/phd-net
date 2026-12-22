"""``phdnet xai`` from the command line on a tiny synthetic catalog with random weights."""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml

from phdnet.data.schema import FrameRecord, write_manifest
from phdnet.models import ModelConfig, build_model
from phdnet.models.checkpoint import save_checkpoint
from phdnet.xai.run import main
from tests.data_fixtures import make_paths

# Small parameters: only the plumbing is under test here.
ANALYSES = [
    {"kind": "method_agreement"},
    {"kind": "deletion_insertion", "steps": 2},
    {"kind": "faithfulness_correlation", "n_subsets": 3, "grid": 2},
    {"kind": "irof", "grid": 2},
    {"kind": "stability", "perturbations": {"GB": {"kind": "gaussian_blur", "kernel": 13}}},
    {"kind": "alignment"},
    {"kind": "phda"},
    {"kind": "dct_bands"},
    {"kind": "anatomy"},
    {"kind": "sanity", "n_samples": 2},
    {"kind": "readout"},
]


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("xai")
    paths = make_paths(root)
    records = []
    for index, (label, manipulation) in enumerate([(0, "youtube"), (1, "Deepfakes")]):
        face = paths.processed / "faces" / f"{index}.png"
        face.parent.mkdir(parents=True, exist_ok=True)
        image = np.random.default_rng(index).integers(0, 255, (224, 224, 3)).astype(np.uint8)
        cv2.imwrite(str(face), image)
        mask_path = None
        if label:
            mask_path = f"masks/{index}.png"
            mask = np.zeros((224, 224), dtype=np.uint8)
            mask[80:160, 70:150] = 255
            (paths.processed / "masks").mkdir(exist_ok=True)
            cv2.imwrite(str(paths.processed / mask_path), mask)
        records.append(
            FrameRecord(
                dataset="ffpp", label=label, manipulation=manipulation, compression="c23", video_id=str(index),
                frame_index=0, face_idx=0, face_root="processed", face_path=f"faces/{index}.png", split="test",
                mask_root=None if mask_path is None else "processed", mask_path=mask_path,
            )
        )
    paths.manifests.mkdir(parents=True)
    write_manifest(paths.manifests / "toy.json", records, {"converter": "test"})
    catalog = root / "catalog.yaml"
    catalog.write_text(yaml.safe_dump({"entries": {"toy": {"parts": [{"manifest": "toy"}]}}}), encoding="utf-8")
    config = root / "xai.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "catalog": "toy", "catalog_file": str(catalog), "groups": ["real", "Deepfakes"], "per_group": 1,
                "device": "cpu", "batch_size": 4, "analyses": ANALYSES, "panels": {"per_group": 1, "dpi": 50},
            }
        ),
        encoding="utf-8",
    )
    return paths, config, root


def _run(workspace, monkeypatch, name: str, model_config: ModelConfig) -> tuple[Path, dict]:
    paths, config, root = workspace
    monkeypatch.setenv("PHD_NET_PROCESSED_V3", str(paths.processed))
    monkeypatch.setenv("PHD_NET_MANIFESTS", str(paths.manifests))
    torch.manual_seed(0)
    checkpoint = root / f"{name}.pt"
    save_checkpoint(checkpoint, build_model(model_config.weights_from_file()))
    output = root / name
    arguments = ["--config", str(config), f"checkpoint={checkpoint}", f"output={output}"]
    assert main(arguments) == 0
    return output, json.loads((output / "xai.json").read_text(encoding="utf-8"))


def test_full_model(workspace, monkeypatch, capsys):
    output, result = _run(workspace, monkeypatch, "full", ModelConfig())
    assert result["absent"] == {} and len(result["meta"]["checkpoint"]["sha256"]) == 64
    assert [s["group"] for s in result["samples"]] == ["real", "Deepfakes"]
    assert set(result["groups"]) == {"real", "Deepfakes", "all_fakes"}
    real, fake = result["samples"]
    assert real["undefined"]["alignment.pred_gt_iou"] and real["results"]["alignment"]["pred_gt_iou"] is None
    assert fake["results"]["alignment"]["pred_gt_iou"] is not None
    assert result["groups"]["real"]["alignment.pred_gt_iou"] == {"n": 0, "n_undefined": 1, "mean": None, "std": None}
    share = fake["results"]["phda"]
    assert share["spatial_share"] + share["freq_share"] == pytest.approx(1.0)
    assert list(result["model"]["sanity"]["stages"]) == [
        "classifier", "classifier+shared_neck", "classifier+shared_neck+dfsc_14"
    ]
    readout = json.loads((output / "readout.json").read_text(encoding="utf-8"))
    assert np.shape(readout["values"]["freq_gate_logits_3x8x8"]) == (3, 8, 8)
    assert sorted(p.name for p in (output / "panels").iterdir()) == ["0000_real.png", "0001_Deepfakes.png"]
    assert (output / "config.resolved.yaml").is_file()

    # results are never overwritten silently
    paths, config, root = workspace
    assert main(["--config", str(config), f"checkpoint={root / 'full.pt'}", f"output={output}"]) == 1
    assert "exists" in capsys.readouterr().err


def test_baseline_model_reports_the_missing_parts(workspace, monkeypatch):
    baseline = ModelConfig(phase=None, frequency=None, fusion=None, contrastive=None, localization=None)
    output, result = _run(workspace, monkeypatch, "baseline", baseline)
    assert set(result["absent"]) == {"phda", "dct_bands"}
    sample = result["samples"][1]
    assert "phda" not in sample["results"]
    assert sample["undefined"]["alignment.mask_cam_iou_0.5"] == "model has no localisation head"
    assert sample["undefined"]["anatomy.her_global"]
    assert list(result["model"]["sanity"]["stages"]) == ["classifier", "classifier+shared_neck"]
    assert result["model_undefined"]["readout.phase_gate_alpha"] == "model has no phase input"


def test_a_missing_checkpoint_fails(workspace, capsys):
    _, config, root = workspace
    assert main(["--config", str(config), "checkpoint=does_not_exist.pt", f"output={root / 'none'}"]) == 1
    assert "does_not_exist" in capsys.readouterr().err
