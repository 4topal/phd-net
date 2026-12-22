from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from phdnet.eval.calibrate import calibrate
from phdnet.eval.jsonio import write_json
from phdnet.eval.predictions import save_predictions
from phdnet.stats.compare import CompareError, Settings, align, compare, compare_pair, main
from tests.metrics_fixtures import make_predictions, meta


def _predictions(separation: float, seed: int, *, catalog: str = "ffpp_c23", sha: str = "a" * 64, split="test"):
    rng = np.random.default_rng(seed)
    videos = [f"{i:03d}" for i in range(40)]
    video = np.repeat(videos, 4)
    label = np.repeat(np.arange(40) % 2, 4)
    logit = separation * (2 * label - 1) + np.repeat(rng.normal(0, 1.5, 40), 4) + rng.normal(0, 0.3, 160)
    return make_predictions(logit, label, video, frame_index=np.tile(np.arange(4), 40),
                            info=meta(catalog, sha=sha, split=split))


def _shuffled(predictions, seed=1):
    order = np.random.default_rng(seed).permutation(len(predictions))
    fields = ("logit", "label", "video_key", "dataset", "manipulation", "compression", "video_id",
              "frame_index", "face_idx", "face_file", "real_group", "category", "has_mask")
    return dataclasses.replace(predictions, **{f: getattr(predictions, f)[order] for f in fields})


def test_pairs_by_face_file_not_by_position():
    base = _predictions(1.0, 0)
    result = compare_pair(base, _shuffled(base), Settings(n_boot=200))
    assert result["auc_diff"] == 0.0
    assert result["delong"]["p_value"] == 1.0 and result["bootstrap"]["p_value"] == 1.0
    assert result["wilcoxon"]["p_value"] == 1.0
    assert (result["n_videos"], result["n_clusters"]) == (40, 40)


def test_pairing_errors():
    base = _predictions(1.0, 0)
    shorter = dataclasses.replace(
        base, **{f: getattr(base, f)[:-1] for f in
                 ("logit", "label", "video_key", "dataset", "manipulation", "compression", "video_id",
                  "frame_index", "face_idx", "face_file", "real_group", "category", "has_mask")}
    )
    with pytest.raises(CompareError, match="1 of the baseline are missing"):
        align(base, shorter)
    flipped = base.label.copy()
    flipped[0] = 1 - flipped[0]
    with pytest.raises(CompareError, match="label differs"):
        align(base, dataclasses.replace(base, label=flipped))
    with pytest.raises(CompareError, match="more than once"):
        align(base, dataclasses.replace(base, face_file=np.repeat(base.face_file[:1], len(base))))


def test_compare_holm_tables_and_calibration(tmp_path):
    shas = ("a" * 64, "b" * 64, "c" * 64)
    for name, separation, sha in zip(("base", "weak", "strong"), (0.5, 0.4, 2.5), shas):
        for catalog in ("ffpp_c23", "ffpp_c40"):
            save_predictions(_predictions(separation, 0, catalog=catalog, sha=sha), tmp_path / name / catalog)
        val = tmp_path / name / "val"
        save_predictions(_predictions(separation, 5, catalog="ffpp_c23_val", sha=sha, split="val"), val / "p")
        write_json(tmp_path / f"{name}.json", calibrate(val / "p"))
    runs = [tmp_path / "weak", tmp_path / "strong"]
    for folder in (tmp_path / "base", *runs):  # the val sets are not part of the comparison
        (folder / "val" / "p" / "predictions.meta.json").unlink()

    result = compare(tmp_path / "base", runs, Settings(n_boot=300))
    assert result["error"] == "squared_error_of_uncalibrated_probability"
    assert set(result["benchmarks"]) == {"ffpp_c23", "ffpp_c40"}
    block = result["benchmarks"]["ffpp_c23"]
    assert block["family_size"] == 2
    strong = block["comparisons"][1]
    assert strong["auc_diff"] > 0.1
    assert strong["delong"]["p_holm"] >= strong["delong"]["p_value"]
    assert strong["wilcoxon"]["mean_error_run"] < strong["wilcoxon"]["mean_error_baseline"]

    code = main([
        "--baseline", str(tmp_path / "base"), "--runs", *map(str, runs), "--out", str(tmp_path / "out"),
        "--n-boot", "300", "--cluster", "ffpp_identity",
        "--baseline-calibration", str(tmp_path / "base.json"),
        "--run-calibrations", str(tmp_path / "weak.json"), str(tmp_path / "strong.json"),
    ])
    assert code == 0
    written = json.loads((tmp_path / "out" / "comparison.json").read_text(encoding="utf-8"))
    assert written["error"] == "squared_error_of_calibrated_probability"
    assert written["cluster"] == "ffpp_identity"
    assert {b["cluster"] for b in written["benchmarks"].values()} == {"ffpp_identity"}
    for suffix in ("csv", "md", "tex"):
        assert (tmp_path / "out" / f"comparison.{suffix}").stat().st_size > 0

    with pytest.raises(CompareError, match="calibration of checkpoint"):
        compare(tmp_path / "base", runs[:1], Settings(n_boot=50), baseline_calibration=tmp_path / "base.json",
                run_calibrations=[tmp_path / "strong.json"])


def test_compare_needs_the_same_benchmarks(tmp_path, capsys):
    save_predictions(_predictions(1.0, 0), tmp_path / "base" / "a")
    save_predictions(_predictions(1.0, 0, catalog="ffpp_c40"), tmp_path / "run" / "a")
    assert main(["--baseline", str(tmp_path / "base"), "--runs", str(tmp_path / "run"), "--out", str(tmp_path)]) == 1
    assert "different benchmarks" in capsys.readouterr().err


def test_auto_cluster_unit_depends_on_the_benchmark(tmp_path):
    for name, seed in (("base", 0), ("run", 0)):
        for catalog in ("ffpp_c23", "dfdc"):
            save_predictions(_predictions(1.0, seed, catalog=catalog), tmp_path / name / catalog)
    units = {"ffpp_c23": "ffpp_identity"}
    result = compare(tmp_path / "base", [tmp_path / "run"], Settings(n_boot=50, cluster="auto"), cluster_units=units)
    assert {k: v["cluster"] for k, v in result["benchmarks"].items()} == {"ffpp_c23": "ffpp_identity", "dfdc": "video"}
    with pytest.raises(KeyError):
        compare(tmp_path / "base", [tmp_path / "run"], Settings(cluster="auto"), cluster_units={"dfdc": "typo"})
