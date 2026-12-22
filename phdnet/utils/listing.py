"""Threaded directory listings.

In the container the project and dataset folders are Windows mounts: one directory listing costs
about 20 ms of waiting and one ``stat`` nearly as much, so walking or checking tens of thousands of
folders one after the other takes minutes. The wait is latency, not work; listing folders from a
few threads makes it roughly 15 times shorter.
"""

from __future__ import annotations

import os
from collections.abc import Collection, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

WORKERS = 16


def _names(directory: str) -> frozenset[str] | None:
    try:
        return frozenset(os.listdir(directory))
    except (FileNotFoundError, NotADirectoryError):
        return None


def list_folders(directories: Iterable[str], workers: int = WORKERS) -> dict[str, frozenset[str] | None]:
    """Folder -> entry names; None for a folder that does not exist. Other OS errors propagate."""
    unique = list(dict.fromkeys(directories))
    with ThreadPoolExecutor(workers) as pool:
        return dict(zip(unique, pool.map(_names, unique)))


def _scan(directory: str) -> tuple[list[str], list[str], set[str]]:
    dirs: list[str] = []
    files: list[str] = []
    links: set[str] = set()
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_dir():
                dirs.append(entry.name)
                if entry.is_symlink():
                    links.add(entry.name)
            else:
                files.append(entry.name)
    return dirs, files, links


def walk_tree(top: str, skip: Collection[str] = (), workers: int = WORKERS) -> Iterator[tuple[str, list[str], list[str]]]:
    """Top-down ``os.walk`` with threaded listings: same triples in the same order.

    Folders whose lower-cased name is in ``skip`` are not entered; linked folders are not followed.
    As with ``os.walk`` the caller may prune ``dirnames`` in place. A missing ``top`` yields nothing;
    a folder that cannot be listed raises (``os.walk`` would silently leave it out).
    """
    top = os.fspath(top)
    if not os.path.isdir(top):
        return
    scanned: dict[str, tuple[list[str], list[str]]] = {}
    level = [top]
    with ThreadPoolExecutor(workers) as pool:
        while level:
            following: list[str] = []
            for directory, (dirs, files, links) in zip(level, pool.map(_scan, level)):
                scanned[directory] = (dirs, files)
                following.extend(os.path.join(directory, d) for d in dirs if d not in links and d.lower() not in skip)
            level = following
    pending = [top]
    while pending:
        directory = pending.pop()
        dirs, files = scanned[directory]
        yield directory, dirs, files
        children = (os.path.join(directory, d) for d in dirs)
        pending.extend(reversed([child for child in children if child in scanned]))
