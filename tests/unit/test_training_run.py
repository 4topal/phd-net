from __future__ import annotations

import dataclasses
import json
import shutil

import pytest

from phdnet.training import run as lt
from phdnet.data.splits import is_valid_split_cache
from phdnet.paths import ProjectPaths, project_root
from tests.data_fixtures import write_official_split


def test_the_twenty_reported_runs():
    runs = lt.load_runs(project_root())
    jobs = runs.jobs()
    assert len(jobs) == len(set(jobs)) == 20
    assert [seed for name, seed in jobs if name == "00_full"] == [42, 123, 456, 789, 1024]
    assert all(seed == 42 for name, seed in jobs if name != "00_full")


def test_the_trainer_accepts_every_run(monkeypatch):
    trainer = pytest.importorskip("phdnet.training.trainer")
    runs = lt.load_runs(project_root())
    for name, seed in runs.jobs():
        monkeypatch.setattr("sys.argv", ["trainer", *runs.arguments(name, seed), "--output_dir", "x"])
        args = trainer._parse_args()
        assert (args.model, args.seed, args.epochs, args.batch_size) == ("phdnet", seed, 20, 64)


@pytest.fixture
def paths(tmp_path, monkeypatch):
    """A clone in tmp_path with the config and the official split, but no data."""
    (tmp_path / "configs" / "train").mkdir(parents=True)
    shutil.copyfile(project_root() / lt.RUNS_CONFIG, tmp_path / lt.RUNS_CONFIG)
    fake = dataclasses.replace(
        ProjectPaths.from_env(), project=tmp_path, outputs=tmp_path / "outputs_v3", processed=tmp_path / "data",
        ffpp=tmp_path / "ffpp", deepfakebench_jsons=tmp_path / "none",
    )
    monkeypatch.setattr(lt, "OFFICIAL_SPLIT_HASH", write_official_split(fake))
    monkeypatch.setattr(ProjectPaths, "from_env", classmethod(lambda cls: fake))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    return fake


def _with_data(paths):
    (paths.processed / "ffpp" / "faces").mkdir(parents=True)
    (paths.processed / lt.MANIFEST_FILE).write_text("{}", encoding="utf-8")


@pytest.mark.parametrize("output", [
    "outputs_v3/ablations/00_full/seed42",
    "outputs_v3\\Ablations\\new",
    "outputs_v3/reproduce_train/../ablations",
])
def test_refuses_the_reported_models(paths, output, capsys):
    assert lt.main(["--run", "00_full", "--output", output, "--dry-run"]) == 1
    assert "reported models" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [["--output_dir", "x"], ["--out=x"], ["--seed", "1"]])
def test_extra_arguments_cannot_move_the_run(paths, extra, capsys):
    assert lt.main(["--run", "00_full", "--dry-run", "--", *extra]) == 1
    assert "--output and --seed" in capsys.readouterr().err


def test_dry_run_command_resume_and_notice(paths, capsys):
    assert lt.main(["--run", "01_no_qpc", "--seed", "7", "--dry-run", "--", "--epochs", "1"]) == 0
    out = capsys.readouterr().out
    assert "not one of the reported seeds" in out
    assert "--ablation no_qpc --seed 7" in out
    assert out.split("command:")[1].splitlines()[1].endswith("reproduce_train/01_no_qpc/seed7 --epochs 1")
    assert "--resume" not in out
    assert "extract --config" in out  # no data yet
    assert not paths.outputs.exists()

    folder = lt.default_output(paths, "01_no_qpc", 7)
    folder.mkdir(parents=True)
    (folder / "latest.pt").touch()
    assert lt.main(["--run", "01_no_qpc", "--seed", "7", "--dry-run"]) == 0
    assert "--resume auto" in capsys.readouterr().out


def test_missing_data_stops_before_training(paths, capsys):
    assert lt.main(["--run", "00_full"]) == 1
    assert "--dataset ffpp" in capsys.readouterr().err
    assert not paths.outputs.exists()


def test_offline_without_backbone_weights(paths, monkeypatch):
    _with_data(paths)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(lt, "_backbone_cached", lambda: False)
    assert "without -Offline" in lt.missing_requirements(paths, [])[0]
    assert lt.missing_requirements(paths, ["--no_pretrained"]) == []
    monkeypatch.setattr(lt, "_backbone_cached", lambda: True)
    assert lt.missing_requirements(paths, []) == []


def test_split_is_supplied_once_and_never_overwritten(paths):
    _with_data(paths)
    cache = paths.outputs / "splits" / lt.SPLITS_FILE
    lt.supply_split(paths)
    assert is_valid_split_cache(json.loads(cache.read_text(encoding="utf-8")))
    cache.write_text('{"split_hash": "other"}', encoding="utf-8")
    lt.supply_split(paths)
    assert cache.read_text(encoding="utf-8") == '{"split_hash": "other"}'
    assert "not the official split" in lt.missing_requirements(paths, [])[0]


def test_missing_split_names_the_official_source(paths):
    _with_data(paths)
    shutil.rmtree(paths.ffpp)
    assert "ondyari/FaceForensics" in lt.missing_requirements(paths, [])[0]


@pytest.mark.parametrize(("code", "state"), [(0, "done"), (3, "not started")])
def test_marker_follows_the_exit_code(paths, monkeypatch, capsys, code, state):
    _with_data(paths)

    def fake(_paths, arguments):
        folder = lt.default_output(paths, "00_full", 42)
        folder.mkdir(parents=True)
        return code

    monkeypatch.setattr(lt, "run_trainer", fake)
    assert lt.main(["--run", "00_full"]) == code
    assert lt.status(lt.default_output(paths, "00_full", 42)) == state
    capsys.readouterr()
    assert lt.main(["--list"]) == 0
    assert "20 runs" in capsys.readouterr().out
