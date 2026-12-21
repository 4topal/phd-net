"""DFDC (DeepfakeBench test list: 4704 videos)."""

from __future__ import annotations

from phdnet.data.sources.base import SOURCES
from phdnet.data.sources.deepfakebench import DeepfakeBenchParams, DeepfakeBenchSource


class DfdcParams(DeepfakeBenchParams):
    expected_videos: int | None = 4704


@SOURCES.register("dfdc")
class DfdcSource(DeepfakeBenchSource):
    name = "dfdc"
    params_model = DfdcParams
    json_name = "DFDC.json"
    top_key = "DFDC"
    class_defs = (("DFDC_Real", 0, "real"), ("DFDC_Fake", 1, "DFDC_Fake"))
