from __future__ import annotations

import importlib
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent


def pytest_collection_modifyitems(items):
    for item in items:
        if _HERE in Path(str(item.fspath)).resolve().parents:
            item.add_marker(pytest.mark.equivalence)


@pytest.fixture
def reference():
    def load(module_name: str):
        return importlib.import_module(f"src_v3.{module_name}")

    return load
