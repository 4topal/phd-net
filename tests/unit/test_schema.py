from __future__ import annotations

import pytest
from pydantic import ValidationError

from phdnet.config import ConfigError, StrictModel, validate_config


class Inner(StrictModel):
    depth: int


class Outer(StrictModel):
    name: str
    inner: Inner


def test_valid():
    cfg = validate_config(Outer, {"name": "x", "inner": {"depth": 2}})
    assert cfg.inner.depth == 2


def test_extra_field_rejected_with_path():
    with pytest.raises(ConfigError) as info:
        validate_config(Outer, {"name": "x", "inner": {"depth": 2, "dpeth": 3}})
    assert "inner.dpeth" in str(info.value)


def test_lists_every_bad_field():
    with pytest.raises(ConfigError) as info:
        validate_config(Outer, {"name": 1, "inner": {"depth": "a"}})
    message = str(info.value)
    assert "name" in message and "inner.depth" in message


def test_frozen():
    cfg = validate_config(Outer, {"name": "x", "inner": {"depth": 2}})
    with pytest.raises(ValidationError):
        cfg.name = "y"
