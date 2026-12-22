"""The converters must reproduce the manifests on disk (``data/manifests_v2``) record for record.

The catalog tests compare those files with src_v3; this ties the files to the current converter code,
file checks included. If it fails after an intended change, rebuild with ``phdnet build-manifest``.
"""

from __future__ import annotations

import pytest

from phdnet.data.schema import read_manifest
from phdnet.data.sources import SOURCES
from phdnet.data.sources.build import make_converter
from phdnet.paths import ProjectPaths

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("name", SOURCES.names())
def test_converter_reproduces_manifest(name):
    paths = ProjectPaths.from_env()
    converter = make_converter(name)
    file = paths.manifests / f"{converter.manifest_name}.json"
    reason = SOURCES.get(name).unavailable_reason(paths)
    if reason is not None or not file.is_file():
        pytest.skip(reason or f"{file} not built")
    stored, _ = read_manifest(file)
    records, _ = converter.convert(paths)
    assert len(records) == len(stored)
    first = next((i for i, (a, b) in enumerate(zip(records, stored)) if a != b), None)
    assert first is None, f"{name}: first difference at {first}:\n  code: {records[first]}\n  file: {stored[first]}"
