"""FaceShifter fakes (extracted from the FF++ test videos)."""

from __future__ import annotations

from phdnet.data.sources.base import SOURCES, SourceParams, find_listed, id_set, id_variants
from phdnet.data.sources.extractor import ExtractorSource

OFFICIAL_KEYS = ("official_140_test_ids", "official_test_ids", "test_ids", "official_140_ids")


@SOURCES.register("faceshifter")
class FaceShifterSource(ExtractorSource):
    """If the manifest lists official test ids, fakes outside the list are dropped (reals kept)."""

    name = "faceshifter"
    params_model = SourceParams
    default_compression = "c23"

    def select(self, payload, records):
        official = find_listed(payload, OFFICIAL_KEYS)
        if official is None:
            return records, {"official_140_count": 0}
        wanted = id_set(official)
        kept = [r for r in records if r.label == 0 or (id_variants(r.video_id) & wanted)]
        return kept, {"official_140_count": len(official), "dropped_outside_official": len(records) - len(kept)}
