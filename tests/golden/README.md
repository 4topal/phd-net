# Golden outputs

Reference outputs produced from `archive/src_v3` at commit `3be0e12` by `tests/golden/generate.py`.
Small outputs are tracked in git; large ones are regenerated on demand.

    python3 tests/golden/generate.py --list
    python3 tests/golden/generate.py --only NAME

Each generator writes `tests/golden/data/<name>/` plus a `meta.json` with the src_v3 commit.
Generators are added per phase (none yet in P0).
