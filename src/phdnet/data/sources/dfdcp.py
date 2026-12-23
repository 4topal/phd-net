"""DFDC-Preview (DeepfakeBench test list: 654 videos)."""

from __future__ import annotations

from phdnet.data.sources.base import SOURCES
from phdnet.data.sources.deepfakebench import DeepfakeBenchParams, DeepfakeBenchSource


class DfdcpParams(DeepfakeBenchParams):
    expected_videos: int | None = 654


@SOURCES.register("dfdcp")
class DfdcpSource(DeepfakeBenchSource):
    name = "dfdcp"
    params_model = DfdcpParams
    json_name = "DFDCP.json"
    top_key = "DFDCP"
    class_defs = (("DFDCP_Real", 0, "real"), ("DFDCP_FakeA", 1, "DFDCP_FakeA"), ("DFDCP_FakeB", 1, "DFDCP_FakeB"))
