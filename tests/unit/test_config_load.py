from __future__ import annotations

import pytest

from phdnet.config import load_config


def test_single_file(tmp_yaml):
    path = tmp_yaml("a.yaml", "x: 1\ny: {z: 2}\n")
    assert load_config(path) == {"x": 1, "y": {"z": 2}}


def test_extends_chain_of_three(tmp_yaml):
    tmp_yaml("a.yaml", "v: a\nd: {p: 1, q: 1}\n")
    tmp_yaml("b.yaml", "extends: a.yaml\nv: b\nd: {q: 2}\n")
    c = tmp_yaml("c.yaml", "extends: b.yaml\nd: {r: 3}\n")
    assert load_config(c) == {"v": "b", "d": {"p": 1, "q": 2, "r": 3}}


def test_extends_relative_to_containing_file(tmp_yaml):
    tmp_yaml("sub/base.yaml", "k: 1\n")
    child = tmp_yaml("sub/child.yaml", "extends: base.yaml\n")
    assert load_config(child) == {"k": 1}


def test_list_extends_order(tmp_yaml):
    tmp_yaml("a.yaml", "x: a\nonly_a: 1\n")
    tmp_yaml("b.yaml", "x: b\n")
    c = tmp_yaml("c.yaml", "extends: [a.yaml, b.yaml]\n")
    assert load_config(c) == {"x": "b", "only_a": 1}


def test_cycle_detected(tmp_yaml):
    tmp_yaml("a.yaml", "extends: b.yaml\n")
    b = tmp_yaml("b.yaml", "extends: a.yaml\n")
    with pytest.raises(ValueError, match="cyclic"):
        load_config(b)


def test_null_sets_none_and_keeps_key(tmp_yaml):
    tmp_yaml("a.yaml", "c: {lfg: {w: 1}, qpc: 1}\n")
    b = tmp_yaml("b.yaml", "extends: a.yaml\nc: {lfg: null}\n")
    assert load_config(b) == {"c": {"lfg": None, "qpc": 1}}


def test_list_replaces(tmp_yaml):
    tmp_yaml("a.yaml", "l: [1, 2, 3]\n")
    b = tmp_yaml("b.yaml", "extends: a.yaml\nl: [9]\n")
    assert load_config(b) == {"l": [9]}


def test_overrides_typing(tmp_yaml):
    path = tmp_yaml("a.yaml", "a: {b: 1}\n")
    cfg = load_config(
        path, ["a.b=3", "a.flag=true", "a.n=null", "a.l=[1,2]", "a.s=hello", "new.deep.k=2.5"]
    )
    assert cfg["a"] == {"b": 3, "flag": True, "n": None, "l": [1, 2], "s": "hello"}
    assert cfg["new"] == {"deep": {"k": 2.5}}


@pytest.mark.parametrize("bad", ["novalue", "=3", "a..b=1", ".a=1"])
def test_malformed_override(tmp_yaml, bad):
    path = tmp_yaml("a.yaml", "a: 1\n")
    with pytest.raises(ValueError, match="malformed override"):
        load_config(path, [bad])


def test_override_through_scalar_raises(tmp_yaml):
    path = tmp_yaml("a.yaml", "a: 1\n")
    with pytest.raises(ValueError, match="not a mapping"):
        load_config(path, ["a.b=2"])


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_non_mapping_yaml(tmp_yaml):
    with pytest.raises(ValueError, match="mapping"):
        load_config(tmp_yaml("a.yaml", "- 1\n- 2\n"))


def test_bad_extends_type(tmp_yaml):
    with pytest.raises(ValueError, match="extends"):
        load_config(tmp_yaml("a.yaml", "extends: 3\n"))


def test_example_pair():
    cfg = load_config("configs/examples/child.yaml")
    assert cfg["model"] == {"name": "toy", "depth": 3, "widths": [8, 16, 32]}
    assert cfg["seed"] == 42
