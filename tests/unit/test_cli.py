from __future__ import annotations

import sys
import types

import pytest
import yaml

from phdnet.cli import main


def test_config_show(capsys):
    code = main(["config", "show", "--config", "configs/examples/child.yaml", "model.depth=4"])
    assert code == 0
    out = yaml.safe_load(capsys.readouterr().out)
    assert out["model"]["depth"] == 4
    assert out["model"]["widths"] == [8, 16, 32]
    assert "extends" not in out


def test_paths(capsys):
    assert main(["paths"]) == 0
    out = yaml.safe_load(capsys.readouterr().out)
    assert {"project", "ffpp", "outputs", "processed"} <= set(out)


@pytest.mark.parametrize(
    ("command", "phase"),
    [("train", "P6")],
)
def test_not_implemented(command, phase, capsys):
    assert main([command]) == 2
    assert f"not implemented yet (phase {phase})" in capsys.readouterr().err


@pytest.mark.parametrize(("command", "module"), [
    ("metrics", "eval.evaluate"), ("calibrate", "eval.calibrate"), ("report", "eval.report"),
    ("compare", "stats.compare"), ("seeds", "stats.seeds"), ("plot", "plots.run"),
    ("profile", "profiling.run"), ("xai", "xai.run"),
])
def test_commands_forward_their_arguments(command, module, monkeypatch):
    seen = []
    fake = types.SimpleNamespace(main=lambda argv: seen.append(argv) or 7)
    monkeypatch.setitem(sys.modules, f"phdnet.{module}", fake)
    assert main([command, "--predictions", "p", "a=1"]) == 7
    assert seen == [["--predictions", "p", "a=1"]]


@pytest.mark.parametrize("argv", [
    ["predict", "--config", "configs/eval/ffpp_test.yaml"],
    ["predict", "--config", "configs/eval/ffpp_test.yaml", "scorer.checkpoint=nope.pt", "output=unused"],
    ["predict", "--config", "configs/eval/base.yaml", "scorer.checkpoint=nope.pt", "output=unused", "bogus=1"],
])
def test_predict_reports_errors(argv, capsys):
    assert main(argv) == 1
    assert capsys.readouterr().err.startswith("predict:")


def test_blind_mask_reports_errors(capsys):
    assert main(["blind-mask", "--out", "mask.txt"]) == 1
    assert ".npy" in capsys.readouterr().err


def test_extract_unknown_dataset(capsys):
    assert main(["extract", "--config", "configs/extract/retinaface_32f.yaml", "--dataset", "nope"]) == 1
    assert "unknown dataset" in capsys.readouterr().err


def test_extract_needs_a_dataset():
    with pytest.raises(SystemExit):
        main(["extract", "--config", "configs/extract/retinaface_32f.yaml"])


def test_extract_rejects_bad_config(capsys):
    code = main(["extract", "--config", "configs/extract/retinaface_32f.yaml", "--dataset", "ffpp", "frames_per_video=0"])
    assert code == 1
    assert "frames_per_video" in capsys.readouterr().err


def test_extract_config_file_is_valid():
    from phdnet.config.load import load_config
    from phdnet.config.schema import validate_config
    from phdnet.extract.config import ExtractConfig

    config = validate_config(ExtractConfig, load_config("configs/extract/retinaface_32f.yaml"))
    assert (config.detector, config.frames_per_video, config.img_size, config.crop_scale) == ("retinaface", 32, 256, 1.3)
    assert config.selectors == {"ffiw10k": "all", "dfd_maskguided": "mask_overlap"}
    assert config.mask_reducers == {"ffiw10k": "max"}
