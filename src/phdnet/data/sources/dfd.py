"""DeepFakeDetection: actors (real) + manipulated videos, largest-face crops."""

from __future__ import annotations

from phdnet.data.sources.base import SOURCES, SourceParams
from phdnet.data.sources.extractor import ExtractorSource


@SOURCES.register("dfd")
class DfdSource(ExtractorSource):
    name = "dfd"
    params_model = SourceParams
    default_compression = "c23"
