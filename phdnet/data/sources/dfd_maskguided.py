"""DeepFakeDetection with the face chosen by overlap with the manipulation mask (multi-person scenes)."""

from __future__ import annotations

from phdnet.data.sources.base import SOURCES, SourceParams
from phdnet.data.sources.extractor import ExtractorSource


@SOURCES.register("dfd_maskguided")
class DfdMaskGuidedSource(ExtractorSource):
    name = "dfd_maskguided"
    params_model = SourceParams
    default_compression = "c23"
