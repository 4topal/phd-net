"""``phdnet reproduce``: verdicts, the missing-data messages and the integrity of configs/seed42."""

from __future__ import annotations

import json

import pytest

from phdnet.config import load_config, validate_config
from phdnet.data.schema import FrameRecord, write_manifest
from phdnet.eval import reproduce
from phdnet.eval.measure import MeasureConfig, plan
from phdnet.paths import ProjectPaths, project_root
from phdnet.utils.hashing import sha256_file
from tests.data_fixtures import make_paths, touch

REPO = project_root()
EXPECTED = json.loads((REPO / "configs/seed42/expected.json").read_text(encoding="utf-8"))


def _numbers(value=0.9, frames=100, videos=10, sha="a"):
    return {"metric": "video AUC", "value": value, "num_frames": frames, "num_videos": videos, "frames_sha256": sha}


@pytest.mark.parametrize(
    ("measured", "verdict", "note"),
    [
        (_numbers(), "OK", ""),
        (_numbers(value=0.9009), "OK", ""),
        (_numbers(value=0.9011), "DIFFERENT", ""),
        (_numbers(value=None), "DIFFERENT", ""),
        (_numbers(frames=99), "DIFFERENT", "99 frames"),
        (_numbers(videos=9), "DIFFERENT", "face crops differ"),
        (_numbers(sha="b"), "OK", "frames_sha256"),
        (None, "skipped", ""),
    ],
)
def test_verdict(measured, verdict, note):
    row = reproduce.judge("x", _numbers(), measured)
    assert row.verdict == verdict
    assert note in row.note and (note or not row.note)


def test_exit_code_needs_one_measurement_and_no_mismatch():
    ok = reproduce.judge("a", _numbers(), _numbers())
    skipped = reproduce.judge("b", _numbers(), None)
    failed = reproduce.judge("c", _numbers(), _numbers(), "boom")
    assert failed.verdict == "FAILED" and failed.measured is None
    assert reproduce.exit_code([ok, skipped]) == 0
    assert reproduce.exit_code([skipped]) == 1
    assert reproduce.exit_code([ok, failed]) == 1
    assert reproduce.exit_code([ok, reproduce.judge("d", _numbers(), _numbers(value=0.5))]) == 1


def test_headline_follows_the_reports():
    frame = {"auc": 0.6}
    base = {"video": {"mean": {"auc": 0.7, "eer": 0.3}}, "frame": frame, "num_frames": 1, "num_videos": 1,
            "frames_sha256": "a", "pixel": None}
    methods = {name: {"video": {"mean": {"auc": auc}}} for name, auc in (("p", 0.6), ("q", 1.0))}
    assert reproduce.summarize({**base, "benchmark": "dfdc"})["value"] == 0.7
    df40 = reproduce.summarize({**base, "benchmark": "df40", "per_manipulation": methods})
    assert (df40["value"], df40["video_auc"]) == (0.8, 0.7)
    control = reproduce.summarize({**base, "benchmark": "real_on_real", "real_on_real": {"fpr_at_0.50": 0.1}})
    assert (control["metric"], control["value"]) == (reproduce.REAL_FPR, 0.1)


def _manifest(paths: ProjectPaths, name: str, root: str, path: str) -> None:
    record = FrameRecord(dataset=name, label=0, manipulation="real", compression="raw", video_id="1",
                         frame_index=0, face_idx=0, face_root=root, face_path=path, split="test")
    write_manifest(paths.manifests / f"{name}.json", [record], {"inputs": ["x" * 100_000]})


def test_missing_data_says_what_to_do(tmp_path):
    paths = make_paths(tmp_path)
    message = reproduce.manifest_problem("celebdf", paths)
    assert "datasets/celebdf_v2/" in message and "extract" in message and "build-manifest --source celebdf" in message
    message = reproduce.manifest_problem("wilddeepfake_16f", paths)
    assert "datasets/wilddeepfake/" in message and "build-manifest --source wilddeepfake" in message
    assert "extract" not in message
    (paths.wilddeepfake / "real_test").mkdir(parents=True)
    assert "is not built" in reproduce.manifest_problem("wilddeepfake_16f", paths)
    assert "datasets/FF_Dataset/" in reproduce.manifest_problem("dfd", paths)


def test_a_manifest_without_its_files_is_missing_data(tmp_path):
    paths = make_paths(tmp_path)
    _manifest(paths, "dolos", "dolos", "real/1.png")  # the header is longer than one read
    assert "real/1.png" in reproduce.manifest_problem("dolos", paths)
    touch(paths.dolos / "real/1.png")
    assert reproduce.manifest_problem("dolos", paths) is None


def test_reference_belongs_to_the_weight_in_git():
    weight = REPO / EXPECTED["checkpoint"]["path"]
    assert sha256_file(weight) == EXPECTED["checkpoint"]["sha256"]
    calibration = json.loads((REPO / "configs/seed42/calibration.json").read_text(encoding="utf-8"))
    assert calibration["checkpoint_sha256"] == EXPECTED["checkpoint"]["sha256"]


def test_reference_covers_every_benchmark_of_the_config():
    config = validate_config(MeasureConfig, load_config(REPO / reproduce.DEFAULT_MEASURE))
    tasks = plan(config, ProjectPaths.from_env())
    assert config.models[reproduce.MODEL].scorer["checkpoint"] == EXPECTED["checkpoint"]["path"]
    assert [t.name for t in tasks if not t.fits_calibration] == list(EXPECTED["benchmarks"])
    assert {(t.config.batch_size, t.config.input_size) for t in tasks} == {(32, 224)}
    headline = {name: round(entry["value"], 3) for name, entry in EXPECTED["benchmarks"].items()}
    assert (headline["ffpp_c23"], headline["ffpp_c40"], headline["celebdf_v2"]) == (0.975, 0.813, 0.775)


def test_reference_holds_no_local_paths():
    for file in (REPO / "configs/seed42").rglob("*.json"):
        text = file.read_text(encoding="utf-8")
        assert not any(mark in text for mark in ("\\\\", "Users", "/workspace", "D:/", "@")), file


def test_compare_only_reads_the_results_and_writes_to_the_output(tmp_path, capsys):
    results, out = tmp_path / "results", tmp_path / "out"
    entry = EXPECTED["benchmarks"]["dfdcp"]
    folder = results / "test" / reproduce.MODEL / "dfdcp"
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps({
        "benchmark": "dfdcp", "checkpoint_sha256": EXPECTED["checkpoint"]["sha256"],
        "video": {"mean": {"auc": entry["value"]}}, "frame": {"auc": 0.5}, "pixel": None,
        **{k: entry[k] for k in ("num_frames", "num_videos", "frames_sha256")},
    }), encoding="utf-8")
    argv = ["--compare-only", str(results), "--benchmarks", "dfdcp", "dfdc", f"output={out.as_posix()}"]
    assert reproduce.main(argv) == 0
    assert "1 OK, 0 DIFFERENT, 0 FAILED, 1 skipped" in capsys.readouterr().out
    assert [r["verdict"] for r in json.loads((out / "comparison.json").read_text())["rows"]] == ["skipped", "OK"]
    assert not (results / "comparison.json").exists()
