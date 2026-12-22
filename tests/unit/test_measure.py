"""The measurement queue: its plan, its stopping rules and a complete run on a toy catalog."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from phdnet.config import ConfigError, load_config, validate_config
from phdnet.eval import measure
from phdnet.eval.evaluate import METRICS_FILE, MetricsConfig
from phdnet.eval.measure import MeasureConfig, plan, run_queue, run_task, write_tables
from phdnet.eval.predictions import save_predictions
from phdnet.paths import ProjectPaths
from tests.metrics_fixtures import make_predictions, meta

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def v3():
    config = validate_config(MeasureConfig, load_config(REPO / "configs/measure/v3.yaml"))
    return config, plan(config, ProjectPaths.from_env())


def test_v3_plan_measures_every_trained_model_on_every_benchmark(v3):
    config, tasks = v3
    trained = [m for m in config.models if m not in ("07_no_stage2", "blind_center_mask")]
    assert len(trained) == 20
    cross = {r["catalog"] for r in load_config(REPO / "configs/eval/cross_dataset.yaml")["runs"]}
    for model in trained:
        test = [t for t in tasks if t.model == model and t.folder.parts[-3] == "test"]
        assert {t.config.catalog for t in test} == cross | {"ffpp_c23", "ffpp_c40"}, model
    assert [t.stage for t in tasks[:21]] == ["calibration"] * 21
    assert len({(t.config.batch_size, t.config.max_frames) for t in tasks if t.folder.parts[-3] == "test"}) == 1
    blind = [t for t in tasks if t.model == "blind_center_mask"]
    assert blind and all(t.calibration is None and t.config.scorer["kind"] == "constant_mask" for t in blind)
    control = next(t for t in tasks if t.name == "real_on_real")
    assert control.config.real_on_real is not None and control.config.masks == "summary"
    crf = [t for t in tasks if t.stage == "robustness_crf" and t.model == "16_baseline"]
    assert [t.config.perturbation["crf"] for t in crf] == [0, 23, 30, 35, 40]
    assert crf[0].config.max_frames == 2000 and crf[0].name == "h264_crf0"


def test_v3_seeds_and_comparison_cover_the_trained_models(v3):
    config, _ = v3
    covered = {*config.seeds, *config.comparison.runs}
    assert covered == set(config.models) - {"07_no_stage2", "blind_center_mask"}
    for name in config.models:
        checkpoint = config.models[name].scorer.get("checkpoint")
        assert checkpoint is None or (name.split("_seed")[0] in checkpoint) or name == "07_no_stage2"


def test_overrides_and_trial_runs(v3):
    config, _ = v3
    config = config.model_copy(update={"predict": {"num_workers": 6}})
    tasks = plan(config, ProjectPaths.from_env(), max_frames=64)
    assert {t.config.num_workers for t in tasks} == {6} and {t.config.max_frames for t in tasks} == {64}


def test_overrides_may_follow_an_option_with_several_values(tmp_path, capsys):
    out = f"output={tmp_path.as_posix()}"
    assert measure.main(["--list", "--stages", "ffpp", "--models", "16_baseline", out]) == 0
    listed = capsys.readouterr().out
    assert "ffpp / 16_baseline / ffpp_c40" in listed and "0 of 3 scored" in listed and "cross" not in listed


def test_unknown_names_are_rejected(v3):
    config, _ = v3
    data = config.model_dump()
    with pytest.raises(ConfigError, match="unknown models"):
        validate_config(MeasureConfig, {**data, "seeds": ["nope"]})
    data["stages"]["cross"]["only"] = ["ffpp_c23_train"]
    with pytest.raises(ConfigError, match="ffpp_c23_train"):
        plan(validate_config(MeasureConfig, data), ProjectPaths.from_env())


def test_queue_stops_at_the_time_limit_and_after_repeated_failures(v3):
    tasks = v3[1][:8]
    now = [0.0]

    def one_hour(_):
        now[0] += 3600.0

    left, failures = run_queue(tasks, one_hour, hours=2.5, clock=lambda: now[0])
    assert (len(left), failures) == (5, [])

    def flaky(task):
        if task in (tasks[1], tasks[3]):
            raise RuntimeError("broken")

    left, failures = run_queue(tasks, flaky)
    assert left == [] and [t for t, _ in failures] == [tasks[1], tasks[3]]

    def broken(_):
        raise RuntimeError("no GPU")

    left, failures = run_queue(tasks, broken)
    assert (len(left), len(failures)) == (5, 3)


def _toy(tmp_path) -> MeasureConfig:
    predict_config = tmp_path / "test.yaml"
    predict_config.write_text("scorer: {kind: checkpoint}\nruns:\n  - {catalog: ffpp_c23}\n  - {catalog: dfdc}\n")
    val = tmp_path / "val.yaml"
    val.write_text("scorer: {kind: checkpoint}\nruns:\n  - {catalog: ffpp_c23_val}\n")
    return MeasureConfig(
        output=str(tmp_path / "out"),
        models={n: {"scorer": {"checkpoint": n}} for n in ("a", "b", "c")},
        calibration={"config": str(val), "folder": "val"},
        stages={"all": {"config": str(predict_config), "folder": "test"}},
        table_folders=("test",), statistics_folder="test", seeds=("a", "b"),
        comparison={"baseline": "a", "runs": ("b", "c")},
    )


def _fake_predict(calls):
    def predict(config, paths):
        folder, model = Path(config.output), config.scorer["checkpoint"]
        calls.append((config.catalog, model))
        rng = np.random.default_rng(ord(model))
        ids = np.repeat([f"{i:03d}" for i in range(40)], 2)
        label = np.repeat(np.arange(40) % 2, 2)
        split = "val" if config.catalog.endswith("_val") else "test"
        save_predictions(
            make_predictions(2.0 * label - 1 + rng.normal(0, 1.5, 80), label, ids, frame_index=np.tile([0, 1], 40),
                             info=meta(config.catalog, sha=model * 64, split=split)), folder)
    return predict


def test_complete_run_tables_and_restart(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(measure, "predict", _fake_predict(calls))
    config, paths, metrics = _toy(tmp_path), ProjectPaths.from_env(), MetricsConfig(clusters={"ffpp_c23": "ffpp_identity"})
    tasks = plan(config, paths)
    assert [t.label for t in tasks[:4]] == [
        "calibration / a / ffpp_c23_val", "calibration / b / ffpp_c23_val", "calibration / c / ffpp_c23_val",
        "all / a / ffpp_c23"]
    assert run_queue(tasks, lambda t: run_task(t, metrics, paths)) == ([], [])
    files = [t.folder / METRICS_FILE for t in tasks]
    data = json.loads(files[3].read_text(encoding="utf-8"))
    assert data["calibration"]["status"] == "calibrated"

    before = [f.stat().st_mtime_ns for f in files]
    assert run_queue(tasks, lambda t: run_task(t, metrics, paths)) == ([], [])
    assert [f.stat().st_mtime_ns for f in files] == before  # nothing changed, nothing recomputed
    run_task(tasks[3], metrics.model_copy(update={"failure_cases": 3}), paths)
    assert files[3].stat().st_mtime_ns != before[3]
    run_task(tasks[3], metrics, paths)

    names = {p.relative_to(tmp_path / "out" / "tables").as_posix() for p in write_tables(config, metrics, paths)}
    assert {"seeds/seeds.json", "comparison/comparison.json", "comparison/comparison.md"} <= names
    comparison = json.loads((tmp_path / "out/tables/comparison/comparison.json").read_text(encoding="utf-8"))
    assert [c["run"] for c in comparison["benchmarks"]["ffpp_c23"]["comparisons"]] == ["b", "c"]
    assert comparison["benchmarks"]["ffpp_c23"]["cluster"] == "ffpp_identity"


def test_no_measurement_without_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(measure, "predict", _fake_predict([]))
    tasks = plan(_toy(tmp_path), ProjectPaths.from_env())
    with pytest.raises(FileNotFoundError, match="calibration of a"):
        run_task(tasks[3], MetricsConfig(), ProjectPaths.from_env())
