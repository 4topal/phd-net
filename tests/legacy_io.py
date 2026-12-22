"""Speed up src_v3's file access in equivalence tests without changing its answers.

src_v3 lists folders one at a time (~20 ms each on the container's Windows mounts). These helpers fill
its own listing cache, and replace ``os.walk``, with threaded listings of the same folders.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterable
from pathlib import Path

import pytest

from phdnet.utils.listing import list_folders, walk_tree

_WARMED: set[str] = set()


def warm_listings(ds, folders: Iterable[str]) -> None:
    """Fill ``src_v3.dataset_v3._DIR_LISTING_CACHE`` for ``folders``."""
    cache = ds._DIR_LISTING_CACHE
    cache.update(list_folders(f for f in map(os.path.normpath, folders) if f not in cache))


def warm_processed(ds, processed: Path, *datasets: str) -> None:
    """Fill it for every face and mask folder of the given processed datasets (once per process)."""
    for name in datasets:
        root = str(processed / name)
        if root in _WARMED:
            continue
        _WARMED.add(root)
        for folder, dirs, files in walk_tree(root):
            ds._DIR_LISTING_CACHE[os.path.normpath(folder)] = frozenset([*dirs, *files])


@contextlib.contextmanager
def threaded_walk():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "walk", walk_tree)
        yield
