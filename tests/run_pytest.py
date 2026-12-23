from __future__ import annotations

import os
import sys
from pathlib import Path

# tests/run_all.sh runs several containers side by side; one thread per core in each makes them all crawl.
os.environ.setdefault("OMP_NUM_THREADS", "4")

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

if __name__ == "__main__":
    sys.exit(pytest.main(sys.argv[1:]))
