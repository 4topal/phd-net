# configs

Layout: `data/` (dataset catalog entries), `extract/`, `model/`, `eval/`, `train/`; `examples/` is used by tests.

- `extends: base.yaml` (string or list; paths relative to the file) loads parents first, in order, then the file on top.
- Merge: mappings merge recursively; lists and scalars replace; `null` sets the key to None.
- Command-line overrides: `a.b.c=value`, value parsed as YAML (`3`, `true`, `null`, `[1,2]`).
- Inspect: `python -m phdnet config show --config configs/examples/child.yaml model.depth=4`
