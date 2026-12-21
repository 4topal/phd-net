"""Commit lookup that also works in the container, which has no ``git`` binary.

The commit is read from ``.git`` directly when the binary is missing. Whether the tree is
dirty can only be answered by the binary; without it the answer is None and the reason is
recorded, never guessed.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any


def _run_git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=30
    )
    return result.stdout


def _commit_from_dot_git(root: Path) -> str:
    git_dir = root / ".git"
    head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
    if not head.startswith("ref:"):
        return head
    ref = head.split(" ", 1)[1].strip()
    ref_file = git_dir / ref
    if ref_file.is_file():
        return ref_file.read_text(encoding="utf-8").strip()
    packed = git_dir / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(" ")
            if len(parts) == 2 and parts[1] == ref:
                return parts[0]
    raise FileNotFoundError(f"ref {ref} not found in {git_dir}")


def git_info(root: Path) -> dict[str, Any]:
    """Return ``git_commit``, ``git_dirty``, ``git_source`` and ``git_error`` for ``root``."""
    if shutil.which("git") is not None:
        try:
            commit = _run_git(root, "rev-parse", "HEAD").strip()
            dirty = bool(_run_git(root, "status", "--porcelain").strip())
            return {"git_commit": commit, "git_dirty": dirty, "git_source": "git", "git_error": None}
        except (OSError, subprocess.SubprocessError) as exc:
            binary_error = str(getattr(exc, "stderr", None) or exc).strip()
    else:
        binary_error = "git binary not available"
    try:
        commit = _commit_from_dot_git(root)
    except (OSError, ValueError) as exc:
        return {"git_commit": None, "git_dirty": None, "git_source": None, "git_error": f"{binary_error}; .git: {exc}"}
    return {
        "git_commit": commit,
        "git_dirty": None,
        "git_source": ".git",
        "git_error": f"{binary_error}; dirty state unknown",
    }
