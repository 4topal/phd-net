from __future__ import annotations

import json

import yaml

from phdnet.config import StrictModel, save_resolved
from phdnet.utils.hashing import sha256_file


def test_save_dict(tmp_path):
    cfg = {"b": 1, "a": {"z": [1, 2], "n": None}}
    out = save_resolved(cfg, tmp_path / "run")
    yaml_path = out / "config.resolved.yaml"
    assert yaml.safe_load(yaml_path.read_text(encoding="utf-8")) == cfg
    assert yaml_path.read_text(encoding="utf-8").index("a:") < yaml_path.read_text(encoding="utf-8").index("b:")
    meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
    for key in (
        "timestamp_utc", "git_commit", "git_dirty", "git_source", "git_error",
        "python", "torch", "numpy", "hostname", "sha256",
    ):
        assert key in meta
    assert meta["sha256"] == sha256_file(yaml_path)
    # The project is a git checkout both on the host and in the container (mounted .git),
    # so a commit must always be found; only the dirty flag may be unknown.
    assert len(meta["git_commit"]) == 40
    assert isinstance(meta["git_dirty"], bool) or meta["git_error"]


def test_save_model(tmp_path):
    class M(StrictModel):
        a: int

    out = save_resolved(M(a=3), tmp_path)
    assert yaml.safe_load((out / "config.resolved.yaml").read_text(encoding="utf-8")) == {"a": 3}


def test_sha256_file(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"abc")
    assert sha256_file(p, chunk=2) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
