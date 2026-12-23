from __future__ import annotations

import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "archive"
# archive/ holds the reference code; its modules import each other as src_v3.x, src.x and plain x.
for entry in (ARCHIVE / "src", ARCHIVE, ROOT / "src", ROOT):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import src_v3.config_v3  # noqa: E402

# The archived code takes its parent folder for the project root. Correct that before any other src_v3
# module copies the value, so that the files themselves stay byte-identical to the reference commit.
src_v3.config_v3.PROJECT_ROOT = ROOT


@pytest.fixture
def tmp_yaml(tmp_path):
    def write(name: str, text: str) -> Path:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
        return path

    return write
