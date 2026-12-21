from __future__ import annotations

import pytest

from phdnet.registry import Registry


def test_register_get_names():
    reg: Registry = Registry("thing")

    @reg.register("a")
    def a():
        return 1

    reg.register("b")(2)
    assert reg.get("a") is a
    assert reg.names() == ["a", "b"]
    assert "a" in reg and "c" not in reg


def test_duplicate_raises():
    reg: Registry = Registry("thing")
    reg.register("a")(1)
    with pytest.raises(ValueError, match="already registered"):
        reg.register("a")(2)


def test_unknown_lists_available():
    reg: Registry = Registry("thing")
    reg.register("a")(1)
    with pytest.raises(KeyError, match="available: a"):
        reg.get("zzz")
