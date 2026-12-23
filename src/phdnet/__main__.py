from __future__ import annotations

import sys
from pathlib import Path

if not __package__:
    # Executed as a script (e.g. ``python3 src/phdnet/__main__.py``): make the project importable.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phdnet.cli import main

if __name__ == "__main__":
    sys.exit(main())
