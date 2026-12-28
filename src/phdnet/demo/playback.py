"""A copy of an uploaded video that browsers can play. The analysis always reads the original."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path

LOG = logging.getLogger(__name__)

_LIMITS = ["-protocol_whitelist", "file"]  # an uploaded playlist must not make ffmpeg fetch anything
_MP4 = frozenset({".mp4", ".m4v", ".mov"})


def _plays_as_is(source: Path, ffmpeg: str) -> bool:
    probe = subprocess.run([ffmpeg, "-hide_banner", *_LIMITS, "-i", str(source)], capture_output=True, text=True, errors="replace", timeout=60)
    video = re.search(r"Video: (\w+)[^\n]*?(yuv\w+)", probe.stderr)
    if video is None:
        return False
    codec, pixels = video.groups()
    if source.suffix.lower() in _MP4:
        return codec == "h264" and pixels in ("yuv420p", "yuvj420p")
    return source.suffix.lower() == ".webm" and codec in ("vp8", "vp9")


def playable_video(source: Path, out: Path) -> Path | None:
    """``source`` itself or an H.264 copy at ``out``; None when no playable file can be made."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return source if source.suffix.lower() in _MP4 else None
    try:
        if _plays_as_is(source, ffmpeg):
            return source
        command = [
            ffmpeg, "-y", "-v", "error", *_LIMITS, "-i", str(source), "-map", "0:v:0", "-an",
            "-vf", "scale=trunc(min(1280\\,iw)/2)*2:-2", "-c:v", "libx264", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
        ]
        subprocess.run(command, check=True, capture_output=True, timeout=600)
    except (subprocess.SubprocessError, OSError) as exc:
        LOG.warning("no playable copy of %s: %s", source, getattr(exc, "stderr", None) or exc)
        return None
    return out
