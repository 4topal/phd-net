"""Source converters: raw / extractor formats -> manifest v2 records.

Importing this package registers every converter in ``SOURCES``.
"""

from __future__ import annotations

from phdnet.data.sources import (  # noqa: F401  (imports register the converters)
    celebdf,
    df40,
    dfd,
    dfd_maskguided,
    dfdc,
    dfdcp,
    dolos,
    faceshifter,
    ffiw10k,
    ffpp,
    wilddeepfake,
)
from phdnet.data.sources.base import SOURCES, SourceConverter, SourceError, SourceParams

__all__ = ["SOURCES", "SourceConverter", "SourceError", "SourceParams"]
