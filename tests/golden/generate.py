from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
DATA = Path(__file__).resolve().parent / "data"
REFERENCE_COMMIT = "3be0e12"

# name -> function(out_dir) writing golden files; filled in by later phases.
GENERATORS: dict[str, Callable[[Path], None]] = {}


def _reference_meta() -> dict[str, str | None]:
    # Golden outputs must come from the untouched reference code (see test_reference_untouched).
    from phdnet.utils.gitinfo import git_info
    from phdnet.utils.hashing import tree_sha256

    info = git_info(ROOT)
    return {
        "reference_commit": REFERENCE_COMMIT,
        "head_commit": info["git_commit"],
        "src_v3_tree_sha256": tree_sha256(ROOT / "archive" / "src_v3"),
        "src_tree_sha256": tree_sha256(ROOT / "archive" / "src"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args(argv)
    if args.list:
        for name in sorted(GENERATORS):
            print(name)
        return 0
    unknown = [name for name in args.only if name not in GENERATORS]
    if unknown:
        raise SystemExit(f"unknown generators: {unknown}; available: {sorted(GENERATORS)}")
    names = args.only or sorted(GENERATORS)
    meta = _reference_meta()
    for name in names:
        out = DATA / name
        out.mkdir(parents=True, exist_ok=True)
        GENERATORS[name](out)
        (out / "meta.json").write_text(
            json.dumps({"name": name, **meta}, indent=2), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
