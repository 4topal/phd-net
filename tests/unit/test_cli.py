from __future__ import annotations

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
    [("extract", "P2"), ("build-manifest", "P1"), ("predict", "P4"), ("metrics", "P4"),
     ("report", "P4"), ("xai", "P5"), ("profile", "P5"), ("train", "P6")],
)
def test_not_implemented(command, phase, capsys):
    assert main([command]) == 2
    assert f"not implemented yet (phase {phase})" in capsys.readouterr().err
