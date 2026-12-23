from __future__ import annotations

import json
import platform
import socket
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from pydantic import BaseModel

from phdnet.paths import project_root
from phdnet.utils.gitinfo import git_info
from phdnet.utils.hashing import sha256_file


def save_resolved(config: dict[str, Any] | BaseModel, out_dir: str | Path) -> Path:
    """Write ``config.resolved.yaml`` and ``run_meta.json`` into ``out_dir``; return ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = config.model_dump(mode="json") if isinstance(config, BaseModel) else config
    yaml_path = out / "config.resolved.yaml"
    with open(yaml_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=True, allow_unicode=True)
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        **git_info(project_root()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "hostname": socket.gethostname(),
        "sha256": sha256_file(yaml_path),
    }
    with open(out / "run_meta.json", "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    return out
