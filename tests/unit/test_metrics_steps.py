"""calibrate -> metrics -> report on small synthetic prediction folders."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from phdnet.eval import calibrate, evaluate, report
from phdnet.eval.jsonio import json_safe
from phdnet.eval.pixel_stats import compute_pixel_stats
from phdnet.eval.predictions import save_predictions
from tests.metrics_fixtures import blob_masks, make_predictions, meta, synthetic_set


def _predictions(info, *, seed=1, pixel=True):
    data = synthetic_set(seed)
    n = len(data["label"])
    rng = np.random.default_rng(seed)
    stats = compute_pixel_stats(*blob_masks(rng, data["label"], size=32)) if pixel else None
    return make_predictions(
        data["logit"], data["label"], data["video"], manipulation=data["manipulation"],
        frame_index=data["frame_index"], her=rng.random(n), embedding=rng.normal(size=(n, 8)), pixel=stats, info=info,
    )


@pytest.fixture(scope="module")
def folders(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    val = save_predictions(_predictions(meta("ffpp_c23_val", split="val"), seed=3, pixel=False), root / "val")
    assert calibrate.main(["--predictions", str(val), "--out", str(root / "calibration.json")]) == 0
    preds = root / "preds"
    save_predictions(_predictions(meta("ffpp_c23")), preds / "c23")
    save_predictions(_predictions(meta("ffpp_c40"), seed=2), preds / "c40")
    save_predictions(_predictions(meta("ffpp_c23", perturbation={"kind": "jpeg", "quality": 50}), seed=4), preds / "jpeg")
    save_predictions(_predictions(meta("ffpp_c23", scorer="constant_mask"), seed=5), preds / "blind")
    return root


def _metrics(root, tmp_path, *extra, names=("c23", "c40", "jpeg", "blind")):
    paths = [str(root / "preds" / n) for n in names]
    out = tmp_path / "metrics"
    code = evaluate.main(["--predictions", *paths, "--calibration", str(root / "calibration.json"), "--out", str(out), *extra])
    assert code == 0
    return out


def test_full_chain(folders, tmp_path):
    out = _metrics(folders, tmp_path)
    m = json.loads((out / "c23" / "metrics.json").read_text(encoding="utf-8"))
    assert m["calibration"]["status"] == "calibrated" and m["benchmark"] == "ffpp_c23"
    assert set(m["video"]) == {"mean", "median", "max"}
    assert set(m["per_manipulation"]) == {"Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"}
    assert m["ffpp_pixel"]["avg_3_clean"]["dice_at_0.50"] == pytest.approx(
        np.mean([m["per_manipulation"][k]["pixel"]["tampered_only"]["dice_at_0.50"]
                 for k in ("Deepfakes", "Face2Face", "FaceSwap")])
    )
    worst = m["failure_cases"]["false_negatives"]
    assert worst == sorted(worst, key=lambda r: r["prob"]) and all(r["label"] == 1 for r in worst)
    assert json.loads((out / "blind" / "metrics.json").read_text(encoding="utf-8"))["calibration"]["status"] == "not_applicable"

    assert report.main(["--runs", str(out), "--out", str(tmp_path / "report")]) == 0
    loc = (tmp_path / "report" / "localization.md").read_text(encoding="utf-8")
    assert "Blind_Center_Mask" in loc and "Avg-3 (clean)" in loc
    assert (tmp_path / "report" / "cross_compression.csv").read_text(encoding="utf-8").count("\n") == 2
    robust = (tmp_path / "report" / "robustness.csv").read_text(encoding="utf-8").splitlines()
    assert "jpeg,quality=50" in robust[1]
    # The jpeg set was built from other frames than any clean run, so there is no reference for a delta.
    assert "–" in robust[1]
    assert r"\toprule" in (tmp_path / "report" / "benchmarks.tex").read_text(encoding="utf-8")


def test_changing_the_aggregator_changes_the_video_result(folders, tmp_path):
    a = _metrics(folders, tmp_path / "a", "video_agg=mean", names=("c23",))
    b = _metrics(folders, tmp_path / "b", "video_agg=[max]", names=("c23",))
    first = json.loads((a / "metrics.json").read_text(encoding="utf-8"))
    second = json.loads((b / "metrics.json").read_text(encoding="utf-8"))
    assert list(first["video"]) == ["mean"] and list(second["video"]) == ["max"]
    assert first["video"]["mean"]["calibration"]["brier_score"] != second["video"]["max"]["calibration"]["brier_score"]
    assert first["frame"] == second["frame"]


def test_uncalibrated(folders, tmp_path):
    assert evaluate.main(["--predictions", str(folders / "preds" / "c23"), "--uncalibrated", "--out", str(tmp_path)]) == 0
    m = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert m["calibration"] == {"status": "uncalibrated"}
    assert m["frame"]["at_val_thresh"]["threshold"] == 0.5 and "at_eer_thresh" not in m["frame"]
    assert "calibrated_ece" not in m["frame"]["calibration"]


def test_other_checkpoint_is_refused(folders, tmp_path, capsys):
    other = save_predictions(_predictions(meta("ffpp_c23", sha="b" * 64), pixel=False), tmp_path / "other")
    code = evaluate.main(["--predictions", str(other), "--calibration", str(folders / "calibration.json")])
    assert code == 1 and "checkpoint" in capsys.readouterr().err
    assert not (other / "metrics.json").exists()


@pytest.mark.parametrize(
    "info",
    [
        meta("ffpp_c23", split="test"),
        meta("ffpp_c23_val", split="test"),
        meta("ffpp_c23_val", split="val", perturbation={"kind": "jpeg", "quality": 50}),
        meta("ffpp_c23_val", split="val", scorer="constant_mask"),
    ],
)
def test_calibration_refuses_other_predictions(info, tmp_path):
    folder = save_predictions(_predictions(info, pixel=False), tmp_path / "p")
    assert calibrate.main(["--predictions", str(folder), "--out", str(tmp_path / "c.json")]) == 1
    assert not (tmp_path / "c.json").exists()


def test_perturbed_run_is_compared_with_the_clean_run_of_the_same_frames(tmp_path):
    clean = _predictions(meta("ffpp_c23"), pixel=False)
    noisy = make_predictions(
        clean.logit[::-1].copy(), clean.label, clean.video_id, manipulation=clean.manipulation,
        frame_index=clean.frame_index, info=meta("ffpp_c23", perturbation={"kind": "gaussian_blur", "kernel": 7}),
    )
    results = [report.Result("r", evaluate.evaluate(p, None, evaluate.MetricsConfig())) for p in (clean, noisy)]
    table = report.robustness_table(results)
    row = dict(zip(table.columns, table.rows[0]))
    assert row["delta"] == pytest.approx(results[1].data["frame"]["auc"] - results[0].data["frame"]["auc"])
    assert row["rAUC"] == pytest.approx(results[1].data["frame"]["auc"] / results[0].data["frame"]["auc"])


def test_df40_groups_and_categories():
    # Two methods with their own reals: each is compared with its group only.
    logit = [2.0, 3.0, -1.0, 0.0, -2.0, -3.0, 1.0, 0.5]
    label = [1, 1, 0, 0, 1, 1, 0, 0]
    manipulation = ["m1", "m1", "Real", "Real", "m2", "m2", "Real", "Real"]
    group = ["g1"] * 4 + ["g2"] * 4
    category = ["FS", "FS", "", "", "FR", "FR", "", ""]
    p = make_predictions(logit, label, list("abcdefgh"), manipulation=manipulation, real_group=group,
                         category=category, info=meta("df40"))
    out = evaluate.evaluate(p, None, evaluate.MetricsConfig())
    assert out["per_manipulation"]["m1"]["frame"]["auc"] == 1.0
    assert out["per_manipulation"]["m2"]["frame"]["auc"] == 0.0
    assert out["per_manipulation"]["m1"]["n_real_frames"] == 2
    assert out["categories"]["FS"]["frame"]["auc"] == 1.0 and out["categories"]["FR"]["manipulations"] == ["m2"]
    assert out["pixel"] is None and out["her"] is None and "ffpp_pixel" not in out


def test_real_on_real():
    p = make_predictions([1.0, -1.0, -2.0, -3.0], [0, 0, 0, 0], list("abcd"), manipulation=["real_on_real"] * 4,
                         info=meta("real_on_real"))
    out = evaluate.evaluate(p, None, evaluate.MetricsConfig())
    assert out["real_on_real"]["fpr_at_0.50"] == 0.25 and math.isnan(out["frame"]["auc"])
    assert math.isnan(out["real_on_real"]["real_mask_fp_pixel_rate"])


def test_table_formats_show_missing_values_as_dash():
    table = report.Table("t", "T", ("a_b", "x"), [["r", None], ["s", 0.5]])
    assert "| r | – |" in report.to_markdown(table)
    assert "r,–" in report.to_csv(table)
    latex = report.to_latex(table)
    assert r"a\_b" in latex and r"r & -- \\" in latex and "0.5000" in latex and r"\begin{tabular}{lr}" in latex


def test_config_rejects_unknown_aggregator():
    with pytest.raises(ValueError):
        evaluate.MetricsConfig(video_agg=["mode"])


def test_clean_subset_is_not_reported_twice_and_checkpoints_are_told_apart(tmp_path):
    for name, frames, sha in (("full", None, "a" * 64), ("subset", 10, "a" * 64), ("other", None, "b" * 64)):
        data = evaluate.evaluate(_predictions(meta("ffpp_c23", sha=sha), pixel=False), None, evaluate.MetricsConfig())
        data["num_frames"] = frames or data["num_frames"]
        target = tmp_path / "run" / name
        target.mkdir(parents=True)
        (target / "metrics.json").write_text(json.dumps(json_safe(data)), encoding="utf-8")
    table = report.main_table(report.collect([tmp_path / "run"]))
    assert [row[0] for row in table.rows] == ["run [aaaaaaaa]", "run [bbbbbbbb]"]
