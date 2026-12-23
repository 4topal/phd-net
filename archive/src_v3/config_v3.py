from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMG_SAVE_SIZE = 256
MODEL_INPUT_SIZE = 224
FRAMES_PER_VIDEO = 32
CROP_SCALE = 1.3
STANDARD_SEEDS_3 = [42, 123, 2026]
STANDARD_SEEDS_5 = [42, 123, 456, 789, 1024]
FFPP_MANIPULATIONS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
CLEAN_MASKED_MANIPULATIONS = ("Deepfakes", "Face2Face", "FaceSwap", "DeepFakeDetection")
ALL_MASKED_MANIPULATIONS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "DeepFakeDetection")

ARCFACE_DST_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

PERTURBATION_PARAMS = {
    "CS": [0.4, 0.3, 0.2, 0.1, 0.0],
    "CC": [0.85, 0.725, 0.6, 0.475, 0.35],
    "BW": [16, 32, 48, 64, 80],
    "GNC": [0.001, 0.002, 0.005, 0.01, 0.05],
    "GB": [7, 9, 13, 17, 21],
    "JPEG": [80, 65, 50, 35, 20],
    "VC": [30, 32, 35, 38, 40],
}

CRF_SWEEP_LEVELS = [0, 18, 23, 32, 40]

CANONICAL_FACE_REGIONS_224 = {
    "eyes": (0.40, 0.54, 0.28, 0.72),
    "nose": (0.52, 0.69, 0.42, 0.58),
    "mouth": (0.68, 0.83, 0.34, 0.66),
    "forehead": (0.18, 0.40, 0.28, 0.72),
    "cheeks_jaw": (0.44, 0.87, 0.16, 0.84),
    "central_face": (0.36, 0.84, 0.28, 0.72),
    "background_border": (0.0, 1.0, 0.0, 1.0),
}


def _resolve_env_path(name: str) -> Optional[Path]:
    value = os.environ.get(name)
    if value:
        return Path(value).expanduser().resolve()
    return None


def get_datasets_root() -> Path:
    configured = _resolve_env_path("PHD_NET_DATASETS")
    if configured is not None:
        return configured
    container_path = Path("/datasets")
    if container_path.is_dir():
        return container_path
    return PROJECT_ROOT / "datasets"


def get_ffpp_root() -> Path:
    configured = _resolve_env_path("PHD_NET_FFPP")
    if configured is not None:
        return configured
    container_path = Path("/datasets_ffpp")
    if container_path.is_dir():
        return container_path
    datasets_root = get_datasets_root()
    candidates = (
        datasets_root / "FF_Dataset",
        datasets_root / "ffpp",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return datasets_root / "FF_Dataset"


def get_celebdf_root() -> Path:
    configured = _resolve_env_path("PHD_NET_CELEBDF")
    if configured is not None:
        return configured
    container_path = Path("/datasets_celebdf")
    if container_path.is_dir():
        return container_path
    datasets_root = get_datasets_root()
    candidates = (
        datasets_root / "celebdf_v2",
        datasets_root / "celebdf",
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return datasets_root / "celebdf_v2"


def get_dfdc_root() -> Path:
    return get_datasets_root() / "dfdc"


def get_wilddeepfake_root() -> Path:
    return get_datasets_root() / "wilddeepfake"


def get_ffiw_root() -> Path:
    return get_datasets_root() / "ffiw10k"


def get_dolos_root() -> Path:
    return get_datasets_root() / "dolos" / "wacv_data"


def get_df40_root() -> Path:
    return get_datasets_root() / "df40test"


def get_deepfakebench_jsons_root() -> Path:
    return get_datasets_root() / "deepfakebench_jsons"


def get_processed_v3_root() -> Path:
    configured = _resolve_env_path("PHD_NET_PROCESSED_V3")
    if configured is not None:
        return configured
    return PROJECT_ROOT / "data" / "processed_v3"


def get_outputs_v3_root() -> Path:
    configured = _resolve_env_path("PHD_NET_OUTPUTS_V3")
    if configured is not None:
        return configured
    return PROJECT_ROOT / "outputs_v3"


def _coerce_id_list(node: Any) -> List[str]:
    if isinstance(node, dict):
        return [str(key) for key in node.keys()]
    if isinstance(node, (list, tuple)):
        return [str(item) for item in node]
    raise TypeError(f"Desteklenmeyen kimlik kapsayicisi: {type(node).__name__}")


def _pair_ids_from_videos(video_dir: Path) -> List[str]:
    if not video_dir.is_dir():
        return []
    video_exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    pair_ids: List[str] = []
    for path in video_dir.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() not in video_exts:
            continue
        if "_" not in path.stem:
            continue
        pair_ids.append(path.stem)
    return pair_ids


def _compute_split_hash(base_sets: Dict[str, set]) -> str:
    digest = hashlib.sha256()
    for split_name in ("train", "val", "test"):
        digest.update(split_name.encode("utf-8"))
        digest.update(b":")
        digest.update("\n".join(sorted(base_sets[split_name])).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _is_valid_split_cache(data: Any) -> bool:
    if not isinstance(data, dict):
        return False
    if data.get("source") != "official_ffpp_deepfakebench":
        return False
    split_hash = data.get("split_hash")
    if not isinstance(split_hash, str) or len(split_hash) != 64:
        return False
    expected_sizes = {"train": 720, "val": 140, "test": 140}
    split_base_sets: List[set] = []
    for split_name, expected_size in expected_sizes.items():
        split_data = data.get(split_name)
        if not isinstance(split_data, dict):
            return False
        base_ids = split_data.get("base_ids")
        pair_ids = split_data.get("pair_ids")
        if not isinstance(base_ids, list) or not isinstance(pair_ids, list):
            return False
        if len(base_ids) != expected_size:
            return False
        base_set = {str(item) for item in base_ids}
        if len(base_set) != expected_size:
            return False
        pair_set = {str(item) for item in pair_ids}
        if len(pair_set) != len(pair_ids):
            return False
        split_base_sets.append(base_set)
    if len(split_base_sets[0] | split_base_sets[1] | split_base_sets[2]) != 1000:
        return False
    if split_base_sets[0] & split_base_sets[1]:
        return False
    if split_base_sets[0] & split_base_sets[2]:
        return False
    if split_base_sets[1] & split_base_sets[2]:
        return False
    return True


def load_official_ffpp_splits(
    splits_cache_path: Optional[Path] = None,
    dfb_json_path: Optional[Path] = None,
) -> Dict[str, Any]:
    cache_path = (
        Path(splits_cache_path)
        if splits_cache_path is not None
        else get_outputs_v3_root() / "splits" / "ffpp_official_splits.json"
    )
    if cache_path.is_file():
        try:
            with open(cache_path, "r", encoding="utf-8") as handle:
                cached = json.load(handle)
        except (OSError, ValueError):
            cached = None
        if _is_valid_split_cache(cached):
            return cached

    json_path = (
        Path(dfb_json_path)
        if dfb_json_path is not None
        else get_deepfakebench_jsons_root() / "FaceForensics++.json"
    )
    if not json_path.is_file():
        raise FileNotFoundError(f"Resmi FF++ split JSON dosyasi bulunamadi: {json_path}")

    with open(json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    try:
        ff_root = payload["FaceForensics++"]
        real_entry = ff_root["FF-real"]
    except (KeyError, TypeError) as exc:
        raise KeyError("FaceForensics++ / FF-real girdisi JSON icinde bulunamadi.") from exc

    base_sets: Dict[str, set] = {}
    for split_name in ("train", "val", "test"):
        try:
            split_node = real_entry[split_name]["c23"]
        except (KeyError, TypeError) as exc:
            raise KeyError(f"FF-real / {split_name} / c23 girdisi bulunamadi.") from exc
        base_sets[split_name] = {str(item) for item in _coerce_id_list(split_node)}

    present_ids = base_sets["train"] | base_sets["val"] | base_sets["test"]
    missing_ids = [f"{index:03d}" for index in range(1000) if f"{index:03d}" not in present_ids]
    for missing_id in missing_ids:
        base_sets["train"].add(missing_id)

    expected_sizes = {"train": 720, "val": 140, "test": 140}
    for split_name, expected_size in expected_sizes.items():
        actual_size = len(base_sets[split_name])
        if actual_size != expected_size:
            raise ValueError(
                f"FF++ {split_name} split boyutu beklenen {expected_size}, bulunan {actual_size}."
            )

    split_of_base: Dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for base_id in base_sets[split_name]:
            if base_id in split_of_base:
                raise ValueError(f"Kimlik birden fazla splitte bulunuyor: {base_id}")
            split_of_base[base_id] = split_name

    if len(split_of_base) != 1000:
        raise ValueError(f"Toplam tekil kimlik sayisi 1000 degil: {len(split_of_base)}")

    pair_sets: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    manipulation_keys = ("FF-DF", "FF-F2F", "FF-FS", "FF-NT")
    for split_name in ("train", "val", "test"):
        for manipulation_key in manipulation_keys:
            manipulation_entry = ff_root.get(manipulation_key)
            if not isinstance(manipulation_entry, dict):
                continue
            split_entry = manipulation_entry.get(split_name)
            if not isinstance(split_entry, dict) or "c23" not in split_entry:
                continue
            for pair_id in _coerce_id_list(split_entry["c23"]):
                pair_sets[split_name].add(pair_id)

    local_videos_dir = get_ffpp_root() / "manipulated_sequences" / "Deepfakes" / "c23" / "videos"
    local_pair_ids = _pair_ids_from_videos(local_videos_dir)

    def _resolve_pair_split(pair_id: str) -> Optional[str]:
        parts = pair_id.split("_")
        if len(parts) != 2:
            return None
        left_id, right_id = parts
        left_split = split_of_base.get(left_id)
        right_split = split_of_base.get(right_id)
        if left_split is None or right_split is None:
            return "CROSS_SPLIT"
        if left_split != right_split:
            return "CROSS_SPLIT"
        return left_split

    cross_split_pairs = 0
    filtered_pair_sets: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for split_name in ("train", "val", "test"):
        for pair_id in pair_sets[split_name]:
            resolved_split = _resolve_pair_split(pair_id)
            if resolved_split is None:
                continue
            if resolved_split != split_name:
                cross_split_pairs += 1
                continue
            filtered_pair_sets[split_name].add(pair_id)

    for pair_id in local_pair_ids:
        resolved_split = _resolve_pair_split(pair_id)
        if resolved_split is None:
            continue
        if resolved_split == "CROSS_SPLIT":
            cross_split_pairs += 1
            continue
        filtered_pair_sets[resolved_split].add(pair_id)

    if cross_split_pairs != 0:
        raise AssertionError(
            f"FF++ resmi splitlerinde capraz kimlik sizintisi tespit edildi: {cross_split_pairs} cift."
        )

    result: Dict[str, Any] = {
        "source": "official_ffpp_deepfakebench",
        "split_hash": _compute_split_hash(base_sets),
        "train": {
            "base_ids": sorted(base_sets["train"]),
            "pair_ids": sorted(filtered_pair_sets["train"]),
        },
        "val": {
            "base_ids": sorted(base_sets["val"]),
            "pair_ids": sorted(filtered_pair_sets["val"]),
        },
        "test": {
            "base_ids": sorted(base_sets["test"]),
            "pair_ids": sorted(filtered_pair_sets["test"]),
        },
    }

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    return result


def is_video_in_official_split(split_dict: Dict[str, Any], video_id: str) -> bool:
    vid = str(video_id)
    base_ids = {str(item) for item in split_dict.get("base_ids", [])}
    pair_ids = {str(item) for item in split_dict.get("pair_ids", [])}
    if vid in base_ids:
        return True
    if vid in pair_ids:
        parts = vid.split("_")
        if len(parts) == 2:
            return parts[0] in base_ids and parts[1] in base_ids
        return False
    if "_" in vid:
        parts = vid.split("_")
        if len(parts) == 2:
            return parts[0] in base_ids and parts[1] in base_ids
    return False


def get_split_for_video(splits: Dict[str, Any], video_id: str) -> Optional[str]:
    for split_name in ("train", "val", "test"):
        split_dict = splits.get(split_name)
        if isinstance(split_dict, dict) and is_video_in_official_split(split_dict, video_id):
            return split_name
    return None


if __name__ == "__main__":
    official_splits = load_official_ffpp_splits()
    actual_counts = {
        split_name: len(official_splits[split_name]["base_ids"])
        for split_name in ("train", "val", "test")
    }
    expected_counts = {"train": 720, "val": 140, "test": 140}
    if actual_counts != expected_counts:
        raise AssertionError(f"Beklenmeyen split boyutlari: {actual_counts}")

    seen_base_splits: Dict[str, str] = {}
    for split_name in ("train", "val", "test"):
        for base_id in official_splits[split_name]["base_ids"]:
            if base_id in seen_base_splits:
                raise AssertionError(
                    f"Kimlik iki splitte birden fazla: {base_id} "
                    f"({seen_base_splits[base_id]}, {split_name})"
                )
            seen_base_splits[base_id] = split_name

    cross_split_pair_count = 0
    for split_name in ("train", "val", "test"):
        base_set = set(official_splits[split_name]["base_ids"])
        for pair_id in official_splits[split_name]["pair_ids"]:
            parts = pair_id.split("_")
            if len(parts) != 2:
                cross_split_pair_count += 1
                continue
            left_id, right_id = parts
            if left_id not in base_set or right_id not in base_set:
                cross_split_pair_count += 1

    if cross_split_pair_count != 0:
        raise AssertionError(f"Capraz split cift sayisi sifir degil: {cross_split_pair_count}")

    print("OK")
