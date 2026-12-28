"""Single place that reads environment variables for locations.

Resolution semantics mirror ``phdnet.training.config`` exactly.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    if value:
        return Path(value).expanduser().resolve()
    return None


def project_root() -> Path:
    return _PROJECT_ROOT


def datasets_root() -> Path:
    configured = _resolve_env_path("PHD_NET_DATASETS")
    if configured is not None:
        return configured
    container_path = Path("/datasets")
    if container_path.is_dir():
        return container_path
    return _PROJECT_ROOT / "datasets"


def _first_existing(candidates: tuple[Path, ...]) -> Path:
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


def ffpp_root() -> Path:
    configured = _resolve_env_path("PHD_NET_FFPP")
    if configured is not None:
        return configured
    container_path = Path("/datasets_ffpp")
    if container_path.is_dir():
        return container_path
    root = datasets_root()
    return _first_existing((root / "FF_Dataset", root / "ffpp"))


def celebdf_root() -> Path:
    configured = _resolve_env_path("PHD_NET_CELEBDF")
    if configured is not None:
        return configured
    container_path = Path("/datasets_celebdf")
    if container_path.is_dir():
        return container_path
    root = datasets_root()
    return _first_existing((root / "celebdf_v2", root / "celebdf"))


def dfdc_root() -> Path:
    return datasets_root() / "dfdc"


def wilddeepfake_root() -> Path:
    return datasets_root() / "wilddeepfake"


def ffiw_root() -> Path:
    return datasets_root() / "ffiw10k"


def dolos_root() -> Path:
    return datasets_root() / "dolos" / "wacv_data"


def df40_root() -> Path:
    return datasets_root() / "df40test"


def deepfakebench_jsons_root() -> Path:
    return datasets_root() / "deepfakebench_jsons"


def processed_root() -> Path:
    configured = _resolve_env_path("PHD_NET_PROCESSED_V3")
    if configured is not None:
        return configured
    return _PROJECT_ROOT / "data" / "processed_v3"


def manifests_root() -> Path:
    """Manifest v2 files (phdnet only; the reference has no counterpart)."""
    configured = _resolve_env_path("PHD_NET_MANIFESTS")
    if configured is not None:
        return configured
    return _PROJECT_ROOT / "data" / "manifests_v2"


def outputs_root() -> Path:
    configured = _resolve_env_path("PHD_NET_OUTPUTS_V3")
    if configured is not None:
        return configured
    return _PROJECT_ROOT / "outputs_v3"


@dataclass(frozen=True)
class ProjectPaths:
    """Snapshot of all locations, to be injected instead of calling the getters."""

    project: Path
    datasets: Path
    ffpp: Path
    celebdf: Path
    dfdc: Path
    wilddeepfake: Path
    ffiw: Path
    dolos: Path
    df40: Path
    deepfakebench_jsons: Path
    processed: Path
    manifests: Path
    outputs: Path

    @classmethod
    def from_env(cls) -> ProjectPaths:
        return cls(
            project=project_root(),
            datasets=datasets_root(),
            ffpp=ffpp_root(),
            celebdf=celebdf_root(),
            dfdc=dfdc_root(),
            wilddeepfake=wilddeepfake_root(),
            ffiw=ffiw_root(),
            dolos=dolos_root(),
            df40=df40_root(),
            deepfakebench_jsons=deepfakebench_jsons_root(),
            processed=processed_root(),
            manifests=manifests_root(),
            outputs=outputs_root(),
        )

    def to_dict(self) -> dict[str, str]:
        return {key: str(value) for key, value in asdict(self).items()}
