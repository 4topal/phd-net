from __future__ import annotations

import pytest

from phdnet.cli import main
from phdnet.data.schema import read_manifest
from tests.data_fixtures import entry, make_paths, touch, write_extractor_manifest


@pytest.fixture
def env(tmp_path, monkeypatch):
    paths = make_paths(tmp_path)
    monkeypatch.setenv("PHD_NET_DATASETS", str(paths.datasets))
    monkeypatch.setenv("PHD_NET_PROCESSED_V3", str(paths.processed))
    monkeypatch.setenv("PHD_NET_MANIFESTS", str(paths.manifests))
    monkeypatch.setenv("PHD_NET_OUTPUTS_V3", str(paths.outputs))
    write_extractor_manifest(paths, "dfd", [
        entry("c23/actors/a/frame_00000_face00.png", 0, "actors", "a", split="test", dataset="dfd"),
        entry("c23/DeepFakeDetection/a_b/frame_00000_face00.png", 1, "DeepFakeDetection", "a_b", split="test", dataset="dfd"),
    ])
    return paths


def test_build_one_source_with_override(env, capsys):
    touch(env.wilddeepfake / "real_test" / "s" / "1.png")
    touch(env.wilddeepfake / "real_test" / "s" / "2.png")
    code = main(["build-manifest", "--source", "dfd", "--source", "wilddeepfake", "wilddeepfake.frames_per_sequence=1"])
    out = capsys.readouterr().out
    assert code == 0
    assert "dfd: 2 records (1 real, 1 fake)" in out and "wilddeepfake: 1 records" in out
    assert len(read_manifest(env.manifests / "dfd.json")[0]) == 2
    assert (env.manifests / "wilddeepfake_1f.json").is_file()


def test_all_skips_sources_without_input_and_says_so(env, capsys):
    assert main(["build-manifest", "--all"]) == 0
    out = capsys.readouterr().out
    assert "dfd: 2 records" in out and "ffpp: skipped" in out and "celebdf: skipped" in out
    assert sorted(p.name for p in env.manifests.glob("*.json")) == ["dfd.json"]


def test_explicit_source_without_input_fails(env, capsys):
    assert main(["build-manifest", "--source", "ffpp"]) == 1
    assert "ffpp" in capsys.readouterr().err
    assert not (env.manifests / "ffpp.json").exists()


@pytest.mark.parametrize("argv", [
    ["build-manifest"],
    ["build-manifest", "--source", "dfd", "wilddeepfake.frames_per_sequence=2"],
    ["build-manifest", "--source", "dfd", "nosuch.x=1"],
    ["build-manifest", "--source", "dfd", "dfd.bogus=1"],
    ["build-manifest", "--source", "nosuch"],
])
def test_bad_invocations_fail(env, argv, capsys):
    assert main(argv) in (1, 2)
    assert capsys.readouterr().err
