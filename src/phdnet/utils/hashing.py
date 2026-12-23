from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def tree_sha256(root: str | Path, patterns: tuple[str, ...] = ("*.py",)) -> str:
    """Hash of the relative paths and line-ending-normalised contents of matching files (sorted)."""
    base = Path(root)
    files = sorted({p for pattern in patterns for p in base.rglob(pattern) if p.is_file() and "__pycache__" not in p.parts})
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(base).as_posix().encode("utf-8") + b"\0")
        # CRLF -> LF so a Windows checkout (core.autocrlf) and a Linux clone hash the same.
        digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()
