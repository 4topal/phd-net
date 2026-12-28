"""FFIW-10K (multi-face videos), extracted with every face kept."""

from __future__ import annotations

from phdnet.data.sources.base import SOURCES, SourceParams
from phdnet.data.sources.extractor import ExtractorSource


@SOURCES.register("ffiw10k")
class Ffiw10kSource(ExtractorSource):
    name = "ffiw10k"
    params_model = SourceParams
    default_compression = "raw"

    @classmethod
    def manifest_candidates(cls, paths):
        # The reference also accepts a "ffiw" folder
        file_name = "manifest_ffiw10k_v3.json"
        return [paths.processed / "ffiw10k" / file_name, paths.processed / "ffiw" / file_name, paths.processed / file_name]
