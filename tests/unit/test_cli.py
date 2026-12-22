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
    [("predict", "P4"), ("metrics", "P4"),
     ("report", "P4"), ("xai", "P5"), ("profile", "P5"), ("train", "P6")],
)
def test_not_implemented(command, phase, capsys):
    assert main([command]) == 2
    assert f"not implemented yet (phase {phase})" in capsys.readouterr().err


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
