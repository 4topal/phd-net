"""Celeb-DF v2 (extractor manifest), restricted to the official 518-video test list when present."""

from __future__ import annotations

from phdnet.data.sources.base import SOURCES, SourceParams, find_listed, id_set, id_variants
from phdnet.data.sources.extractor import ExtractorSource

OFFICIAL_KEYS = ("official_518_test_list", "official_test_list", "test_list", "official_518_ids")


@SOURCES.register("celebdf")
class CelebDfSource(ExtractorSource):
    name = "celebdf"
    params_model = SourceParams
    default_compression = "raw"

    def select(self, payload, records):
        official = find_listed(payload, OFFICIAL_KEYS)
        if official is None:
            return records, {"official_518_verified": False, "official_518_count": 0}
        wanted = id_set(official)
        kept = [r for r in records if id_variants(r.video_id) & wanted]
        return kept, {"official_518_verified": True, "official_518_count": len(official)}
