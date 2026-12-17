import json
import math
import os
import random
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

try:
    from src_v3.config_v3 import (
        PROJECT_ROOT,
        IMG_SAVE_SIZE,
        MODEL_INPUT_SIZE,
        FRAMES_PER_VIDEO,
        FFPP_MANIPULATIONS,
        CLEAN_MASKED_MANIPULATIONS,
        ALL_MASKED_MANIPULATIONS,
        get_ffpp_root,
        get_celebdf_root,
        get_dfdc_root,
        get_wilddeepfake_root,
        get_ffiw_root,
        get_dolos_root,
        get_df40_root,
        get_deepfakebench_jsons_root,
        get_processed_v3_root,
        load_official_ffpp_splits,
        is_video_in_official_split,
    )
except ImportError:
    from config_v3 import (
        PROJECT_ROOT,
        IMG_SAVE_SIZE,
        MODEL_INPUT_SIZE,
        FRAMES_PER_VIDEO,
        FFPP_MANIPULATIONS,
        CLEAN_MASKED_MANIPULATIONS,
        ALL_MASKED_MANIPULATIONS,
        get_ffpp_root,
        get_celebdf_root,
        get_dfdc_root,
        get_wilddeepfake_root,
        get_ffiw_root,
        get_dolos_root,
        get_df40_root,
        get_deepfakebench_jsons_root,
        get_processed_v3_root,
        load_official_ffpp_splits,
        is_video_in_official_split,
    )

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
FRAME_PATH_KEYS = ("rgb_path", "path", "frame_path", "image_path", "img_path", "file_path", "file", "filename", "image")
ITEM_PATH_KEYS = FRAME_PATH_KEYS + ("video_path", "frames", "frame_paths", "images")
SBI_FACE_14 = [
    (0.50, 0.10),
    (0.34, 0.15),
    (0.22, 0.27),
    (0.16, 0.43),
    (0.16, 0.58),
    (0.22, 0.73),
    (0.34, 0.85),
    (0.50, 0.90),
    (0.66, 0.85),
    (0.78, 0.73),
    (0.84, 0.58),
    (0.84, 0.43),
    (0.78, 0.27),
    (0.66, 0.15),
]

DF40_METHOD_CATEGORIES = {
    "FS": ["blendface", "deepfacelab", "e4s", "facedancer", "faceswap", "fsgan", "inswap", "mobileswap", "simswap", "uniface"],
    "FR": ["danet", "facevid2vid", "fomm", "heygen", "hyperreenact", "lia", "mcnet", "MRAA", "one_shot_free", "pirender", "sadtalker", "tpsm", "wav2lip"],
    "EFS": ["ddim", "DiT", "MidJourney", "pixart", "RDDM", "sd2.1", "SiT", "StyleGAN2", "StyleGAN3", "StyleGANXL", "VQGAN", "whichfaceisreal"],
    "FE": ["CollabDiff", "e4e", "stargan", "starganv2", "styleclip"],
}
DF40_LOOKUP = {}
for _cat_name, _cat_methods in DF40_METHOD_CATEGORIES.items():
    for _method_name in _cat_methods:
        DF40_LOOKUP[_method_name.lower()] = (_cat_name, _method_name)


def _path_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return os.fspath(value)
    except TypeError:
        return str(value)


def _read_rgb(path: str) -> Optional[np.ndarray]:
    if not path:
        return None
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _is_image(name: str) -> bool:
    return str(name).lower().endswith(IMAGE_EXTS)


def _natural_key(value: str) -> Tuple[Any, ...]:
    base = os.path.basename(str(value)).lower()
    parts = []
    digits = ""
    for ch in base:
        if ch.isdigit():
            digits += ch
        else:
            if digits:
                parts.append((1, int(digits)))
                digits = ""
            parts.append((0, ch))
    if digits:
        parts.append((1, int(digits)))
    return tuple(parts)


def _list_images(dir_path: str) -> List[str]:
    if not dir_path or not os.path.isdir(dir_path):
        return []
    files = []
    try:
        names = os.listdir(dir_path)
    except OSError:
        return []
    for name in names:
        full = os.path.join(dir_path, name)
        if os.path.isfile(full) and _is_image(name):
            files.append(os.path.normpath(full))
    files.sort(key=_natural_key)
    return files


_DIR_LISTING_CACHE: Dict[str, Optional[frozenset]] = {}


def _cached_exists(path: str) -> bool:
    parent, name = os.path.split(os.path.normpath(path))
    if not name:
        return os.path.exists(path)
    key = parent or "."
    listing = _DIR_LISTING_CACHE.get(key, False)
    if listing is False:
        try:
            listing = frozenset(os.listdir(key))
        except OSError:
            listing = None
        _DIR_LISTING_CACHE[key] = listing
    return listing is not None and name in listing


def _resolve_existing(value: Any, bases: Sequence[str]) -> str:
    val = _path_str(value).strip()
    if not val:
        return ""
    if os.path.isabs(val):
        return os.path.normpath(val)
    candidates = []
    for base in bases:
        if base:
            candidates.append(os.path.join(_path_str(base), val))
    candidates.append(val)
    for cand in candidates:
        if _cached_exists(cand):
            return os.path.normpath(cand)
    for cand in candidates:
        if cand:
            return os.path.normpath(cand)
    return os.path.normpath(val)


def _resize_rgb(arr: np.ndarray, target_size: int) -> np.ndarray:
    h, w = arr.shape[:2]
    if h == target_size and w == target_size:
        return arr
    if h > target_size and w > target_size:
        interp = cv2.INTER_AREA
    elif h < target_size and w < target_size:
        interp = cv2.INTER_LINEAR
    else:
        interp = cv2.INTER_AREA if h * w > target_size * target_size else cv2.INTER_LINEAR
    return cv2.resize(arr, (target_size, target_size), interpolation=interp)


def _resize_mask(mask: np.ndarray, target_size: int) -> np.ndarray:
    h, w = mask.shape[:2]
    if h == target_size and w == target_size:
        return mask
    return cv2.resize(mask, (target_size, target_size), interpolation=cv2.INTER_NEAREST)


def _brightness_contrast_float(img_f: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    mean_val = float(img_f.mean()) if img_f.size else 127.5
    out = (img_f - mean_val) * (1.0 + contrast) + mean_val + brightness * 255.0
    return np.clip(out, 0.0, 255.0).astype(np.float32)


def _face_hull_mask(h: int, w: int) -> np.ndarray:
    pts = []
    for x, y in SBI_FACE_14:
        pts.append([int(round(x * (w - 1))), int(round(y * (h - 1)))])
    pts_np = np.array(pts, dtype=np.int32)
    hull = cv2.convexHull(pts_np)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    return mask


def _skin_mask(rgb: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    skin = ((y > 40) & (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)).astype(np.uint8) * 255
    return skin


def _rounded_rect_mask(h: int, w: int, x0: int, y0: int, x1: int, y1: int, radius: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    x0 = max(0, min(w - 1, int(x0)))
    x1 = max(0, min(w - 1, int(x1)))
    y0 = max(0, min(h - 1, int(y0)))
    y1 = max(0, min(h - 1, int(y1)))
    if x1 <= x0 or y1 <= y0:
        return mask
    radius = int(max(0, min(radius, (x1 - x0) // 2, (y1 - y0) // 2)))
    if radius <= 0:
        cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
        return mask
    cv2.rectangle(mask, (x0 + radius, y0), (x1 - radius, y1), 255, -1)
    cv2.rectangle(mask, (x0, y0 + radius), (x1, y1 - radius), 255, -1)
    cv2.circle(mask, (x0 + radius, y0 + radius), radius, 255, -1)
    cv2.circle(mask, (x1 - radius, y0 + radius), radius, 255, -1)
    cv2.circle(mask, (x0 + radius, y1 - radius), radius, 255, -1)
    cv2.circle(mask, (x1 - radius, y1 - radius), radius, 255, -1)
    return mask


def _sbi_raw_mask(rgb: np.ndarray, sbi_mode: str) -> np.ndarray:
    h, w = rgb.shape[:2]
    if sbi_mode == "none":
        return np.zeros((h, w), dtype=np.uint8)
    hull = _face_hull_mask(h, w)
    if sbi_mode == "full_face":
        return hull
    if sbi_mode != "multi_region":
        sbi_mode = "multi_region"
    choice_val = random.random()
    if choice_val < 0.4:
        skin = _skin_mask(rgb)
        region = cv2.bitwise_and(hull, skin)
        if int((region > 0).sum()) < max(16, (h * w) // 800):
            region = hull
        return region
    if choice_val < 0.7:
        region_name = random.choice(["upper", "lower", "center", "left_cheek", "right_cheek"])
        mask = np.zeros((h, w), dtype=np.uint8)
        if region_name == "upper":
            cx = int(w * random.uniform(0.45, 0.55))
            cy = int(h * random.uniform(0.24, 0.33))
            ax = int(w * random.uniform(0.20, 0.27))
            ay = int(h * random.uniform(0.13, 0.18))
        elif region_name == "lower":
            cx = int(w * random.uniform(0.45, 0.55))
            cy = int(h * random.uniform(0.67, 0.75))
            ax = int(w * random.uniform(0.19, 0.26))
            ay = int(h * random.uniform(0.12, 0.17))
        elif region_name == "center":
            cx = int(w * random.uniform(0.46, 0.54))
            cy = int(h * random.uniform(0.46, 0.54))
            ax = int(w * random.uniform(0.16, 0.23))
            ay = int(h * random.uniform(0.18, 0.25))
        elif region_name == "left_cheek":
            cx = int(w * random.uniform(0.24, 0.33))
            cy = int(h * random.uniform(0.52, 0.63))
            ax = int(w * random.uniform(0.10, 0.15))
            ay = int(h * random.uniform(0.11, 0.17))
        else:
            cx = int(w * random.uniform(0.67, 0.76))
            cy = int(h * random.uniform(0.52, 0.63))
            ax = int(w * random.uniform(0.10, 0.15))
            ay = int(h * random.uniform(0.11, 0.17))
        cv2.ellipse(mask, (cx, cy), (max(2, ax), max(2, ay)), 0, 0, 360, 255, -1)
        region = cv2.bitwise_and(mask, hull)
        if int((region > 0).sum()) < 16:
            region = hull
        return region
    mask = np.zeros((h, w), dtype=np.uint8)
    cx = int(w * random.uniform(0.34, 0.66))
    cy = int(h * random.uniform(0.36, 0.64))
    bw = int(w * random.uniform(0.16, 0.30))
    bh = int(h * random.uniform(0.16, 0.30))
    x0 = max(0, cx - bw // 2)
    x1 = min(w - 1, cx + bw // 2)
    y0 = max(0, cy - bh // 2)
    y1 = min(h - 1, cy + bh // 2)
    if x1 <= x0:
        x1 = min(w - 1, x0 + 1)
    if y1 <= y0:
        y1 = min(h - 1, y0 + 1)
    if random.random() < 0.5:
        radius = int(min(x1 - x0, y1 - y0) * random.uniform(0.15, 0.4))
        mask = _rounded_rect_mask(h, w, x0, y0, x1, y1, max(1, radius))
    else:
        n_vertices = random.randint(5, 8)
        pts = []
        for i in range(n_vertices):
            ang = 2.0 * math.pi * i / float(n_vertices) + random.uniform(-0.25, 0.25)
            rx = (x1 - x0) * 0.5 * random.uniform(0.75, 1.05)
            ry = (y1 - y0) * 0.5 * random.uniform(0.75, 1.05)
            px = int(np.clip(cx + math.cos(ang) * rx, 0, w - 1))
            py = int(np.clip(cy + math.sin(ang) * ry, 0, h - 1))
            pts.append([px, py])
        pts_np = np.array(pts, dtype=np.int32)
        hull_poly = cv2.convexHull(pts_np)
        cv2.fillConvexPoly(mask, hull_poly, 255)
    region = cv2.bitwise_and(mask, hull)
    if int((region > 0).sum()) < 16:
        region = mask if int((mask > 0).sum()) >= 16 else hull
    return region


def _smooth_sbi_mask(region: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), dtype=np.uint8)
    if random.random() < 0.5:
        eroded = cv2.erode(region, kernel, iterations=random.randint(1, 2))
        if int((eroded > 0).sum()) >= 8:
            region = eroded
    else:
        region = cv2.dilate(region, kernel, iterations=random.randint(1, 2))
    blur_size = random.choice([5, 7, 9])
    blur = cv2.GaussianBlur(region.astype(np.float32), (blur_size, blur_size), 0)
    alpha = np.clip(blur / 255.0, 0.0, 1.0).astype(np.float32)
    return alpha


def _micro_affine(rgb_f: np.ndarray) -> np.ndarray:
    h, w = rgb_f.shape[:2]
    angle = random.uniform(-2.5, 2.5)
    scale = random.uniform(0.975, 1.025)
    tx = random.uniform(-3.0, 3.0)
    ty = random.uniform(-3.0, 3.0)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    return cv2.warpAffine(rgb_f, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def _lab_jitter(rgb_u8: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] += random.uniform(-8.0, 8.0)
    lab[:, :, 1] += random.uniform(-5.0, 5.0)
    lab[:, :, 2] += random.uniform(-5.0, 5.0)
    lab_u8 = np.clip(lab, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(lab_u8, cv2.COLOR_LAB2RGB)


def generate_sbi_pair(rgb_np: np.ndarray, sbi_mode: str = "multi_region", real_on_real: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    rgb = np.asarray(rgb_np)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    h, w = rgb.shape[:2]
    if sbi_mode == "none":
        return rgb.copy(), np.zeros((h, w), dtype=np.uint8)
    region = _sbi_raw_mask(rgb, sbi_mode)
    alpha = _smooth_sbi_mask(region)
    base = rgb.astype(np.float32)
    if real_on_real:
        copy1 = base.copy()
        copy2 = base.copy()
    else:
        copy1 = _brightness_contrast_float(base, random.uniform(-0.06, 0.06), random.uniform(-0.10, 0.10))
        copy2 = _micro_affine(base)
        if random.random() < 0.7:
            down_size = random.choice([64, 80, 96, 112, 144])
            if down_size < h or down_size < w:
                target_h = min(down_size, h)
                target_w = min(down_size, w)
                small_img = cv2.resize(copy2, (target_w, target_h), interpolation=cv2.INTER_AREA)
                copy2 = cv2.resize(small_img, (w, h), interpolation=cv2.INTER_LINEAR)
        copy2 = _lab_jitter(np.clip(copy2, 0, 255).astype(np.uint8)).astype(np.float32)
        copy2 = _brightness_contrast_float(copy2, random.uniform(-0.06, 0.06), random.uniform(-0.10, 0.10))
    alpha3 = alpha[:, :, None]
    blended = (1.0 - alpha3) * copy1 + alpha3 * copy2
    out_rgb = np.clip(blended, 0.0, 255.0).astype(np.uint8)
    if real_on_real:
        return out_rgb, np.zeros((h, w), dtype=np.uint8)
    gt_mask = (alpha > 0.15).astype(np.uint8) * 255
    return out_rgb, gt_mask


def apply_synchronized_augmentations(rgb_np: np.ndarray, mask_np: np.ndarray, jpeg_sim_prob: float = 0.45) -> Tuple[np.ndarray, np.ndarray]:
    rgb = np.asarray(rgb_np)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    mask = np.asarray(mask_np)
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    if mask.dtype != np.uint8:
        if mask.size and float(mask.max()) <= 1.0:
            mask = (np.clip(mask, 0.0, 1.0) * 255.0).astype(np.uint8)
        else:
            mask = np.clip(mask, 0, 255).astype(np.uint8)
    h, w = rgb.shape[:2]
    if random.random() < 0.5:
        rgb = cv2.flip(rgb, 1)
        mask = cv2.flip(mask, 1)
    crop_scale = random.uniform(0.82, 1.0)
    ch = max(1, int(round(h * crop_scale)))
    cw = max(1, int(round(w * crop_scale)))
    if ch < h or cw < w:
        y0 = random.randint(0, max(0, h - ch))
        x0 = random.randint(0, max(0, w - cw))
        rgb = rgb[y0:y0 + ch, x0:x0 + cw]
        mask = mask[y0:y0 + ch, x0:x0 + cw]
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    rgb = _brightness_contrast_float(rgb.astype(np.float32), random.uniform(-0.10, 0.10), random.uniform(-0.10, 0.10)).astype(np.uint8)
    if random.random() < 0.5:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-8.0, 8.0)) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.85, 1.15), 0.0, 255.0)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.85, 1.15), 0.0, 255.0)
        rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    if random.random() < 0.2:
        k = random.choice([3, 5])
        rgb = cv2.GaussianBlur(rgb, (k, k), 0)
    if random.random() < float(jpeg_sim_prob):
        quality = random.randint(35, 95)
        ok, encoded = cv2.imencode(".jpg", rgb, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if decoded is not None:
                rgb = decoded
    if random.random() < 0.2:
        area = float(h * w)
        erase_area = area * random.uniform(0.02, 0.12)
        aspect = random.uniform(0.3, 3.3)
        eh = max(1, min(h, int(round(math.sqrt(erase_area / aspect)))))
        ew = max(1, min(w, int(round(math.sqrt(erase_area * aspect)))))
        ey = random.randint(0, max(0, h - eh))
        ex = random.randint(0, max(0, w - ew))
        mean_color = np.clip(rgb.reshape(-1, 3).mean(axis=0), 0, 255).astype(np.uint8)
        rgb[ey:ey + eh, ex:ex + ew] = mean_color
        mask[ey:ey + eh, ex:ex + ew] = 0
    return rgb, mask


def _load_mask_for_item(item: Dict[str, Any], invert_polarity: bool, target_size: int) -> Optional[np.ndarray]:
    mask_path = _path_str(item.get("mask_path", ""))
    if not mask_path:
        return None
    raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if raw is None:
        return None
    if invert_polarity:
        raw = 255 - raw
    raw = _resize_mask(raw, target_size)
    return (raw >= 128).astype(np.uint8) * 255


class UnifiedForensicsDatasetV3(Dataset):
    def __init__(
        self,
        items: Sequence[Dict[str, Any]],
        target_size: int = 224,
        is_train: bool = False,
        sbi_mode: str = "multi_region",
        sbi_prob: float = 0.35,
        jpeg_sim_prob: float = 0.45,
        include_nt_mask: bool = False,
        invert_mask_polarity: bool = False,
        transform_fn: Optional[Any] = None,
    ) -> None:
        self.items = list(items)
        self.target_size = int(target_size)
        self.is_train = bool(is_train)
        self.sbi_mode = str(sbi_mode)
        self.sbi_prob = float(sbi_prob)
        self.jpeg_sim_prob = float(jpeg_sim_prob)
        self.include_nt_mask = bool(include_nt_mask)
        self.invert_mask_polarity = bool(invert_mask_polarity)
        self.transform_fn = transform_fn
        self._real_on_real_control = False

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        index = int(index)
        n_items = len(self.items)
        force_sbi = False
        if index >= n_items:
            index -= n_items
            force_sbi = True
            if index >= n_items:
                raise IndexError(f"index {index + n_items} out of range for {n_items} items")
        item = self.items[index]
        if force_sbi and int(item.get("label", 0)) != 0:
            raise ValueError(f"SBI slot points to a non-real item: {item.get('rgb_path', '')}")
        tsize = self.target_size
        rgb_path = _path_str(item.get("rgb_path", ""))
        rgb = _read_rgb(rgb_path)
        if rgb is None:
            raise FileNotFoundError(f"unreadable frame: {rgb_path!r}")
        rgb = _resize_rgb(rgb, tsize)
        label = int(item.get("label", 0))
        manipulation = str(item.get("manipulation", "real"))
        dataset_name = str(item.get("dataset", ""))
        compression = str(item.get("compression", "raw"))
        video_id = str(item.get("video_id", ""))
        try:
            frame_index = int(item.get("frame_index", 0))
        except Exception:
            frame_index = 0
        try:
            face_idx = int(item.get("face_idx", 0))
        except Exception:
            face_idx = 0
        is_sbi = bool(item.get("is_sbi", False))
        invert_polarity = bool(self.invert_mask_polarity or item.get("invert_mask_polarity", False))
        mask = np.zeros((tsize, tsize), dtype=np.uint8)
        has_mask = False
        if self._real_on_real_control:
            label = 0
            mode = self.sbi_mode if self.sbi_mode != "none" else "multi_region"
            rgb, _ = generate_sbi_pair(rgb, mode, real_on_real=True)
            manipulation = "real_on_real"
            is_sbi = False
            has_mask = True
            mask = np.zeros((tsize, tsize), dtype=np.uint8)
        elif self.is_train:
            if label == 0:
                do_sbi = False
                if self.sbi_mode != "none":
                    if force_sbi:
                        do_sbi = True
                    elif self.sbi_prob > 0.0 and random.random() < self.sbi_prob:
                        do_sbi = True
                elif force_sbi:
                    raise ValueError("SBI slot requested while sbi_mode='none'")
                if do_sbi:
                    rgb, mask = generate_sbi_pair(rgb, self.sbi_mode, real_on_real=False)
                    label = 1
                    is_sbi = True
                    manipulation = "SBI"
                    has_mask = True
                else:
                    has_mask = True
                    mask = np.zeros((tsize, tsize), dtype=np.uint8)
            else:
                allowed = (manipulation in CLEAN_MASKED_MANIPULATIONS) or (self.include_nt_mask and manipulation == "NeuralTextures")
                if allowed:
                    loaded = _load_mask_for_item(item, invert_polarity, tsize)
                    if loaded is not None:
                        mask = loaded
                        has_mask = True
                    else:
                        mask = np.zeros((tsize, tsize), dtype=np.uint8)
                        has_mask = False
                else:
                    mask = np.zeros((tsize, tsize), dtype=np.uint8)
                    has_mask = False
        else:
            loaded = _load_mask_for_item(item, invert_polarity, tsize)
            if loaded is not None:
                mask = loaded
                has_mask = True
            else:
                mask = np.zeros((tsize, tsize), dtype=np.uint8)
                has_mask = False
        if self.is_train:
            rgb, mask = apply_synchronized_augmentations(rgb, mask, self.jpeg_sim_prob)
        if self.transform_fn is not None:
            transformed = self.transform_fn(rgb)
            if transformed is not None:
                rgb = np.asarray(transformed)
                if rgb.dtype != np.uint8:
                    max_val = float(rgb.max()) if rgb.size else 0.0
                    if max_val <= 1.5:
                        rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
                    else:
                        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        if rgb.ndim == 2:
            rgb = np.stack([rgb, rgb, rgb], axis=-1)
        rgb_tensor = torch.from_numpy(np.ascontiguousarray(rgb.astype(np.float32).transpose(2, 0, 1) / 255.0))
        mask_bin = (mask >= 128).astype(np.float32)
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask_bin[None, :, :]))
        return {
            "rgb": rgb_tensor,
            "label": int(label),
            "mask": mask_tensor,
            "has_mask": bool(has_mask),
            "is_sbi": bool(is_sbi),
            "video_id": str(video_id),
            "frame_index": int(frame_index),
            "face_idx": int(face_idx),
            "manipulation": str(manipulation),
            "compression": str(compression),
            "dataset": str(dataset_name),
            "rgb_path": str(rgb_path),
        }


class BalancedBatchSamplerV3(Sampler):
    def __init__(self, items: Any, batch_size: int = 16, sbi_mode: str = "multi_region", seed: int = 42, **kwargs: Any) -> None:
        if hasattr(items, "items") and not isinstance(items, (list, tuple)):
            self.dataset = items
            self.items = list(items.items)
        else:
            self.dataset = None
            self.items = list(items)
        self.batch_size = int(batch_size)
        if self.batch_size <= 0 or self.batch_size % 2 != 0:
            raise ValueError("batch_size must be a positive even integer")
        self.half_b = self.batch_size // 2
        self.sbi_mode = str(sbi_mode)
        self.seed = int(seed)
        real_indices = []
        fake_pools: Dict[Tuple[str, str], List[int]] = {}
        for idx, item in enumerate(self.items):
            label = int(item.get("label", 0))
            if bool(item.get("is_sbi", False)):
                continue
            if label == 0:
                real_indices.append(idx)
            else:
                key = (str(item.get("dataset", "")), str(item.get("manipulation", "fake")))
                fake_pools.setdefault(key, []).append(idx)
        self.rng = random.Random(self.seed)
        self.real_pool = list(real_indices)
        self.rng.shuffle(self.real_pool)
        self.sbi_pool = list(real_indices)
        self.rng.shuffle(self.sbi_pool)
        self.fake_pool_keys = sorted(fake_pools.keys())
        self.fake_pools: Dict[Tuple[str, str], List[int]] = {}
        for key in self.fake_pool_keys:
            pool = list(fake_pools[key])
            self.rng.shuffle(pool)
            self.fake_pools[key] = pool
        self.real_cursor = 0
        self.sbi_cursor = 0
        self.fake_pool_cursor = 0
        self.fake_pointers: Dict[Tuple[str, str], int] = {key: 0 for key in self.fake_pool_keys}
        self.sbi_offset = len(self.items)
        self.last_composition: Dict[str, int] = {"real": 0, "sbi": 0, "fake": 0}

    def _sbi_count(self) -> int:
        if self.sbi_mode == "none":
            return 0
        count = max(1, (self.batch_size * 3) // 16)
        if not self.fake_pool_keys:
            count = self.half_b
        return min(self.half_b, count)

    def _draw(self, pool: List[int], cursor: int) -> Tuple[int, int]:
        pos = cursor % len(pool)
        if cursor > 0 and pos == 0:
            self.rng.shuffle(pool)
        return pool[pos], cursor + 1

    def _next_real(self) -> Optional[int]:
        if not self.real_pool:
            return None
        idx, self.real_cursor = self._draw(self.real_pool, self.real_cursor)
        return idx

    def _next_sbi(self) -> Optional[int]:
        if not self.sbi_pool:
            return None
        idx, self.sbi_cursor = self._draw(self.sbi_pool, self.sbi_cursor)
        return idx

    def _next_fake(self) -> Optional[int]:
        if not self.fake_pool_keys:
            return None
        key = self.fake_pool_keys[self.fake_pool_cursor % len(self.fake_pool_keys)]
        self.fake_pool_cursor += 1
        pool = self.fake_pools[key]
        if not pool:
            return None
        idx, self.fake_pointers[key] = self._draw(pool, self.fake_pointers.get(key, 0))
        return idx

    def __iter__(self) -> Iterator[List[int]]:
        total_batches = len(self)
        if total_batches <= 0:
            return
        for _ in range(total_batches):
            real_part = []
            for _ in range(self.half_b):
                idx = self._next_real()
                if idx is None:
                    break
                real_part.append(idx)
            n_sbi = self._sbi_count()
            sbi_part = []
            for _ in range(n_sbi):
                idx = self._next_sbi()
                if idx is None:
                    break
                sbi_part.append(idx + self.sbi_offset)
            n_fake = self.half_b - len(sbi_part)
            fake_part = []
            for _ in range(n_fake):
                idx = self._next_fake()
                if idx is None:
                    break
                fake_part.append(idx)
            batch = real_part + sbi_part + fake_part
            if len(batch) < self.batch_size:
                continue
            self.last_composition = {"real": len(real_part), "sbi": len(sbi_part), "fake": len(fake_part)}
            yield batch

    def __len__(self) -> int:
        if not self.items or not self.real_pool:
            return 0
        return max(1, len(self.real_pool) // self.half_b)


class RealOnRealControlDatasetV3(UnifiedForensicsDatasetV3):
    def __init__(
        self,
        items: Any,
        target_size: int = 224,
        is_train: bool = False,
        sbi_mode: str = "multi_region",
        jpeg_sim_prob: float = 0.45,
        transform_fn: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        if hasattr(items, "items") and not isinstance(items, (list, tuple)):
            raw_items = list(items.items)
        else:
            raw_items = list(items)
        real_items = [item for item in raw_items if int(item.get("label", 0)) == 0]
        super().__init__(
            real_items,
            target_size=target_size,
            is_train=is_train,
            sbi_mode=sbi_mode,
            sbi_prob=0.0,
            jpeg_sim_prob=jpeg_sim_prob,
            include_nt_mask=False,
            invert_mask_polarity=False,
            transform_fn=transform_fn,
        )
        self._real_on_real_control = True


def _pick(entry: Dict[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in entry:
            val = entry[key]
            if val is not None and val != "":
                return val
    return None


def _pick_str(entry: Dict[str, Any], keys: Sequence[str]) -> str:
    val = _pick(entry, keys)
    if val is None:
        return ""
    if isinstance(val, (list, tuple)):
        return str(val[0]) if val else ""
    return str(val)


def _norm_label(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            return 1 if int(value) != 0 else 0
        except Exception:
            return None
    text = str(value).strip().lower()
    if text in ("0", "real", "authentic", "bonafide", "bona_fide", "pristine", "original", "youtube"):
        return 0
    if text in ("1", "fake", "manipulated", "forged", "tampered", "true"):
        return 1
    try:
        return 1 if int(float(text)) != 0 else 0
    except Exception:
        return None


def _looks_like_item(obj: Any) -> bool:
    return isinstance(obj, dict) and any(key in obj for key in ITEM_PATH_KEYS)


def _flatten_manifest(data: Any, context: Optional[Dict[str, Any]] = None, result: Optional[List[Dict[str, Any]]] = None, depth: int = 0) -> List[Dict[str, Any]]:
    if result is None:
        result = []
    if context is None:
        context = {}
    if depth > 8:
        return result
    if isinstance(data, list):
        for el in data:
            if isinstance(el, dict):
                if _looks_like_item(el):
                    merged = dict(context)
                    merged.update(el)
                    result.append(merged)
                else:
                    _flatten_manifest(el, context, result, depth + 1)
            elif isinstance(el, str):
                merged = dict(context)
                merged["path"] = el
                result.append(merged)
        return result
    if isinstance(data, dict):
        if _looks_like_item(data):
            merged = dict(context)
            merged.update(data)
            result.append(merged)
            return result
        preferred = ("items", "samples", "records", "frames", "entries", "data", "annotations", "videos", "images")
        used = False
        for key in preferred:
            if key in data and isinstance(data[key], (list, dict)):
                _flatten_manifest(data[key], context, result, depth + 1)
                used = True
        if used:
            return result
        for key, val in data.items():
            lk = str(key).lower()
            if lk in ("meta", "metadata", "stats", "summary", "official_518_test_list", "official_518_ids", "official_140_test_ids", "test_ids", "official_test_ids", "official_test_list", "test_list"):
                continue
            if isinstance(val, (list, dict)):
                new_context = dict(context)
                if "_group_key" not in new_context and lk not in ("train", "test", "val", "validation"):
                    new_context["_group_key"] = str(key)
                _flatten_manifest(val, new_context, result, depth + 1)
        return result
    return result


def _find_key_value(obj: Any, keys: Sequence[str], depth: int = 0) -> Any:
    if depth > 8:
        return None
    key_set = {str(k).lower() for k in keys}
    if isinstance(obj, dict):
        for key, val in obj.items():
            if str(key).lower() in key_set and isinstance(val, (list, tuple, set)):
                return list(val)
        for val in obj.values():
            found = _find_key_value(val, keys, depth + 1)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for el in obj:
            found = _find_key_value(el, keys, depth + 1)
            if found is not None:
                return found
    return None


def _normalize_manifest_item(
    entry: Dict[str, Any],
    dataset_name: str,
    bases: Sequence[str],
    default_manipulation: str = "real",
    default_label: Optional[int] = None,
    compression_default: str = "raw",
    mask_bases: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, Any]]:
    if not isinstance(entry, dict):
        return None
    path_val = _pick(entry, FRAME_PATH_KEYS)
    if isinstance(path_val, (list, tuple)):
        path_val = path_val[0] if path_val else ""
    if not path_val:
        return None
    rgb_path = _resolve_existing(path_val, bases)
    mask_val = _pick_str(entry, ("mask_path", "mask", "gt_mask_path", "mask_file", "mask_filename"))
    mask_path = _resolve_existing(mask_val, mask_bases if mask_bases is not None else bases) if mask_val else ""
    raw_label = entry.get("label")
    if raw_label is None:
        raw_label = entry.get("is_fake")
    if raw_label is None:
        raw_label = default_label
    label = _norm_label(raw_label)
    manipulation = _pick_str(entry, ("manipulation", "manip", "method", "attack", "category", "type"))
    if not manipulation:
        group_key = entry.get("_group_key")
        if group_key and str(group_key).lower() not in ("items", "samples", "records", "frames", "entries", "data", "annotations", "videos", "images"):
            manipulation = str(group_key)
    if not manipulation:
        manipulation = default_manipulation if (label == 0 or label is None) else dataset_name
    if label is None:
        ml = manipulation.lower()
        if any(token in ml for token in ("real", "youtube", "original", "pristine", "authentic", "celeba")):
            label = 0
        else:
            label = 1
    if label == 0 and default_manipulation and manipulation.lower() in ("fake", "manipulated", dataset_name.lower()):
        manipulation = default_manipulation
    compression = _pick_str(entry, ("compression", "comp", "codec"))
    if not compression:
        compression = compression_default
    video_id = _pick_str(entry, ("video_id", "video", "vid", "video_name", "sequence", "seq", "actor_id", "name", "id"))
    if not video_id:
        group_key = entry.get("_group_key")
        if group_key and str(group_key).lower() not in ("real", "fake", "items", "samples", "records", "frames", "entries", "data"):
            video_id = str(group_key)
    if not video_id:
        p = _path_str(path_val)
        parts = os.path.normpath(p).split(os.sep)
        if len(parts) >= 2:
            video_id = parts[-2]
        else:
            video_id = os.path.splitext(os.path.basename(p))[0]
    frame_val = _pick(entry, ("frame_index", "frame_idx", "frame_id", "index"))
    if frame_val is None:
        stem = os.path.splitext(os.path.basename(_path_str(path_val)))[0]
        digits = "".join(ch for ch in stem if ch.isdigit())
        frame_val = int(digits) if digits else 0
    try:
        frame_index = int(frame_val)
    except Exception:
        frame_index = 0
    face_val = _pick(entry, ("face_idx", "face_index", "face_id", "face"))
    try:
        face_idx = int(face_val) if face_val is not None else 0
    except Exception:
        face_idx = 0
    dataset_val = _pick_str(entry, ("dataset", "dataset_name", "source"))
    if not dataset_val:
        dataset_val = dataset_name
    item = {
        "rgb_path": str(rgb_path),
        "mask_path": str(mask_path),
        "label": int(label),
        "manipulation": str(manipulation),
        "compression": str(compression),
        "video_id": str(video_id),
        "frame_index": int(frame_index),
        "face_idx": int(face_idx),
        "dataset": str(dataset_val),
    }
    if entry.get("invert_mask_polarity"):
        item["invert_mask_polarity"] = True
    return item


def _norm_compressions(compressions: Any) -> Optional[set]:
    if compressions is None:
        return None
    if isinstance(compressions, str):
        compressions = [compressions]
    return {str(c).strip().lower() for c in compressions}


def _filter_items_common(
    items: Sequence[Dict[str, Any]],
    compressions: Any = None,
    manipulations: Any = None,
    exclude_manipulations: Any = None,
) -> List[Dict[str, Any]]:
    comp_set = _norm_compressions(compressions)
    man_set = None if manipulations is None else {str(m).strip().lower() for m in manipulations}
    excl_set = set() if exclude_manipulations is None else {str(m).strip().lower() for m in exclude_manipulations}
    result = []
    for item in items:
        comp = str(item.get("compression", "")).strip().lower()
        if comp_set is not None and comp not in comp_set:
            continue
        man = str(item.get("manipulation", "")).strip().lower()
        if excl_set and man in excl_set:
            continue
        if int(item.get("label", 0)) == 1 and man_set is not None and man not in man_set:
            continue
        result.append(item)
    return result


def _dedupe_items(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    result = []
    for item in items:
        key = (str(item.get("rgb_path", "")), int(item.get("label", 0)), str(item.get("manipulation", "")))
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def _ok_meta(items: Sequence[Dict[str, Any]], **extra: Any) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "status": "ok",
        "num_items": len(items),
        "num_real": sum(1 for item in items if int(item.get("label", 0)) == 0),
        "num_fake": sum(1 for item in items if int(item.get("label", 0)) == 1),
    }
    meta.update(extra)
    return meta


def _missing_meta(reason: str) -> Dict[str, Any]:
    return {"status": "missing", "reason": str(reason)}


def _id_variants(value: Any) -> set:
    text = _path_str(value).replace("\\", "/").strip()
    if not text:
        return set()
    vals = {text, text.lower()}
    stem = os.path.splitext(text)[0]
    vals.add(stem)
    vals.add(stem.lower())
    base = os.path.basename(text)
    vals.add(base)
    vals.add(base.lower())
    base_stem = os.path.splitext(base)[0]
    vals.add(base_stem)
    vals.add(base_stem.lower())
    vals.discard("")
    return vals


def _add_id_variants(target: set, value: Any) -> None:
    if isinstance(value, dict):
        value = _pick_str(value, ("video_id", "video", "id", "name", "path", "video_path"))
    target.update(_id_variants(value))


def _split_ids_from_obj(splits: Any, split: str) -> Optional[Sequence[Any]]:
    if isinstance(splits, dict):
        val = splits.get(split)
        if val is None:
            for key in splits.keys():
                if str(key).lower() == str(split).lower():
                    val = splits[key]
                    break
        if isinstance(val, dict):
            for key in ("videos", "ids", "video_ids", "items"):
                if key in val:
                    val = val[key]
                    break
        if isinstance(val, (list, tuple, set)):
            return list(val)
        if isinstance(val, dict):
            return list(val.keys())
    return None


def _call_is_in_official(video_id: str, split: str, splits: Any) -> bool:
    if isinstance(splits, dict) and isinstance(splits.get(split), dict) and "base_ids" in splits[split]:
        sd = splits[split]
        cache = sd.get("_set_cache")
        if cache is None:
            cache = {"base_ids": {str(x) for x in sd.get("base_ids", [])}, "pair_ids": {str(x) for x in sd.get("pair_ids", [])}}
            sd["_set_cache"] = cache
        vid = str(video_id)
        if vid in cache["base_ids"]:
            return True
        parts = vid.split("_")
        return len(parts) == 2 and parts[0] in cache["base_ids"] and parts[1] in cache["base_ids"]
    attempts = [
        lambda: is_video_in_official_split(video_id, split, splits),
        lambda: is_video_in_official_split(video_id, split, splits=splits),
        lambda: is_video_in_official_split(video_id, split),
    ]
    for fn in attempts:
        try:
            return bool(fn())
        except TypeError:
            continue
        except Exception:
            continue
    ids = _split_ids_from_obj(splits, split)
    if ids is not None:
        idset = set()
        for value in ids:
            _add_id_variants(idset, value)
        if _id_variants(video_id) & idset:
            return True
        return False
    return False


def _filter_ffpp_official(items: Sequence[Dict[str, Any]], split: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    try:
        splits = load_official_ffpp_splits()
    except Exception as exc:
        return [], "official FF++ splits unavailable: " + str(exc)
    result = []
    for item in items:
        vid = str(item.get("video_id", ""))
        base = os.path.basename(vid.replace("\\", "/"))
        stem = os.path.splitext(base)[0]
        candidates = [vid, base, stem]
        matched = False
        for cand in candidates:
            if cand and _call_is_in_official(cand, split, splits):
                matched = True
                break
        if matched:
            result.append(item)
    return result, None


def _load_manifest_candidates(candidates: Sequence[str]) -> Tuple[Optional[str], Optional[Any], Optional[str]]:
    chosen = None
    seen = set()
    for cand in candidates:
        norm = os.path.normpath(cand)
        if norm in seen:
            continue
        seen.add(norm)
        if os.path.isfile(norm):
            chosen = norm
            break
    if chosen is None:
        return None, None, "manifest not found"
    try:
        data = _read_json(chosen)
    except Exception as exc:
        return chosen, None, "failed to read manifest: " + str(exc)
    return chosen, data, None


def load_ffpp_v3_items(
    split: str = "test",
    compressions: Any = ("c23",),
    manipulations: Any = None,
    exclude_manipulations: Any = None,
    processed_root: Any = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    root = _path_str(processed_root) if processed_root is not None else _path_str(get_processed_v3_root())
    candidates = [os.path.join(root, "ffpp", "manifest_ffpp_v3.json"), os.path.join(root, "manifest_ffpp_v3.json")]
    manifest, data, err = _load_manifest_candidates(candidates)
    if manifest is None:
        return [], _missing_meta("manifest_ffpp_v3.json not found under processed_v3/ffpp or processed_v3")
    if err is not None:
        return [], _missing_meta(err)
    entries = _flatten_manifest(data)
    bases = [os.path.join(root, "ffpp", "faces"), os.path.dirname(manifest), os.path.join(root, "ffpp"), root, _path_str(PROJECT_ROOT), _path_str(get_ffpp_root())]
    items = []
    for entry in entries:
        item = _normalize_manifest_item(entry, "ffpp", bases, default_manipulation="youtube", compression_default="c23", mask_bases=[os.path.join(root, "ffpp", "masks")] + bases[1:])
        if item is not None:
            items.append(item)
    items = _filter_items_common(items, compressions, manipulations, exclude_manipulations)
    items, official_err = _filter_ffpp_official(items, split)
    if official_err is not None:
        return [], _missing_meta(official_err)
    return items, _ok_meta(items, split=split, manifest=manifest, num_videos=len({item["video_id"] for item in items}))


def load_faceshifter_v3_items(compressions: Any = ("c23",), processed_root: Any = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    root = _path_str(processed_root) if processed_root is not None else _path_str(get_processed_v3_root())
    candidates = [os.path.join(root, "faceshifter", "manifest_faceshifter_v3.json"), os.path.join(root, "manifest_faceshifter_v3.json")]
    manifest, data, err = _load_manifest_candidates(candidates)
    if manifest is None:
        return [], _missing_meta("manifest_faceshifter_v3.json not found under processed_v3")
    if err is not None:
        return [], _missing_meta(err)
    entries = _flatten_manifest(data)
    bases = [os.path.dirname(manifest), os.path.join(root, "faceshifter"), root, _path_str(PROJECT_ROOT), _path_str(get_ffpp_root())]
    fs_items = []
    for entry in entries:
        item = _normalize_manifest_item(entry, "faceshifter", bases, default_manipulation="FaceShifter", compression_default="c23")
        if item is not None:
            fs_items.append(item)
    fs_items = _filter_items_common(fs_items, compressions, None, None)
    official_ids = _find_key_value(data, ("official_140_test_ids", "official_test_ids", "test_ids", "official_140_ids"))
    if official_ids is not None:
        id_set = set()
        for value in official_ids:
            _add_id_variants(id_set, value)
        filtered = []
        for item in fs_items:
            if int(item.get("label", 0)) == 0:
                filtered.append(item)
            elif _id_variants(item.get("video_id", "")) & id_set:
                filtered.append(item)
        fs_items = filtered
    ff_items, ff_meta = load_ffpp_v3_items(split="test", compressions=compressions, processed_root=processed_root)
    ff_reals = [item for item in ff_items if int(item.get("label", 0)) == 0]
    if ff_reals:
        fs_fakes = [item for item in fs_items if int(item.get("label", 0)) == 1]
        combined = ff_reals + fs_fakes
    else:
        combined = fs_items
    combined = _dedupe_items(combined)
    meta = _ok_meta(combined, manifest=manifest, ffpp_real_count=len(ff_reals), ffpp_status=ff_meta.get("status", "missing"), official_140_count=len(official_ids) if official_ids is not None else 0)
    return combined, meta


def load_dfd_v3_items(compressions: Any = ("c23",), processed_root: Any = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    root = _path_str(processed_root) if processed_root is not None else _path_str(get_processed_v3_root())
    candidates = [os.path.join(root, "dfd", "manifest_dfd_v3.json"), os.path.join(root, "manifest_dfd_v3.json")]
    manifest, data, err = _load_manifest_candidates(candidates)
    if manifest is None:
        return [], _missing_meta("manifest_dfd_v3.json not found under processed_v3")
    if err is not None:
        return [], _missing_meta(err)
    entries = _flatten_manifest(data)
    bases = [os.path.dirname(manifest), os.path.join(root, "dfd"), root, _path_str(PROJECT_ROOT), _path_str(get_ffpp_root()), _path_str(get_deepfakebench_jsons_root())]
    items = []
    for entry in entries:
        item = _normalize_manifest_item(entry, "dfd", bases, default_manipulation="real", compression_default="c23")
        if item is not None:
            items.append(item)
    items = _filter_items_common(items, compressions, None, None)
    actors = {item["video_id"] for item in items if int(item.get("label", 0)) == 0}
    return items, _ok_meta(items, manifest=manifest, num_actors=len(actors))


def load_celebdf_v3_items(processed_root: Any = None, celebdf_root: Any = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    root = _path_str(processed_root) if processed_root is not None else _path_str(get_processed_v3_root())
    celeb_root = _path_str(celebdf_root) if celebdf_root is not None else _path_str(get_celebdf_root())
    candidates = [os.path.join(root, "celebdf", "manifest_celebdf_v3.json"), os.path.join(root, "manifest_celebdf_v3.json")]
    manifest, data, err = _load_manifest_candidates(candidates)
    if manifest is None:
        return [], _missing_meta("manifest_celebdf_v3.json not found under processed_v3")
    if err is not None:
        return [], _missing_meta(err)
    entries = _flatten_manifest(data)
    bases = [os.path.dirname(manifest), os.path.join(root, "celebdf"), root, _path_str(PROJECT_ROOT), celeb_root]
    items = []
    for entry in entries:
        item = _normalize_manifest_item(entry, "celebdf", bases, default_manipulation="real", compression_default="raw")
        if item is not None:
            items.append(item)
    official = _find_key_value(data, ("official_518_test_list", "official_test_list", "test_list", "official_518_ids"))
    official_verified = official is not None
    if official is not None:
        id_set = set()
        for value in official:
            _add_id_variants(id_set, value)
        filtered = []
        for item in items:
            if _id_variants(item.get("video_id", "")) & id_set:
                filtered.append(item)
        items = filtered
    return items, _ok_meta(items, manifest=manifest, official_518_verified=bool(official_verified), official_518_count=len(official) if official is not None else 0)


def _make_item_from_frame(
    rgb_path: str,
    dataset_name: str,
    label: int,
    manipulation: str,
    compression: str,
    video_id: str = "",
    frame_index: Optional[int] = None,
    face_idx: int = 0,
    mask_path: str = "",
    invert_flag: bool = False,
) -> Optional[Dict[str, Any]]:
    p = _path_str(rgb_path)
    if not p:
        return None
    if not video_id:
        norm = os.path.normpath(p)
        parts = norm.split(os.sep)
        if len(parts) >= 2:
            video_id = parts[-2]
        else:
            video_id = os.path.splitext(os.path.basename(p))[0]
    if frame_index is None:
        stem = os.path.splitext(os.path.basename(p))[0]
        digits = "".join(ch for ch in stem if ch.isdigit())
        frame_index = int(digits) if digits else 0
    try:
        frame_index = int(frame_index)
    except Exception:
        frame_index = 0
    try:
        face_idx = int(face_idx)
    except Exception:
        face_idx = 0
    item = {
        "rgb_path": p,
        "mask_path": _path_str(mask_path),
        "label": int(label),
        "manipulation": str(manipulation),
        "compression": str(compression),
        "video_id": str(video_id),
        "frame_index": int(frame_index),
        "face_idx": int(face_idx),
        "dataset": str(dataset_name),
    }
    if invert_flag:
        item["invert_mask_polarity"] = True
    return item


def _iter_media_records(entries: Any) -> Iterator[Dict[str, Any]]:
    if entries is None:
        return
    if isinstance(entries, str):
        yield {"path": entries}
        return
    if isinstance(entries, list):
        for el in entries:
            if isinstance(el, str):
                yield {"path": el}
            elif isinstance(el, dict):
                yield el
        return
    if isinstance(entries, dict):
        record_keys = ("frames", "frame_paths", "images", "path", "rgb_path", "frame_path", "image_path", "img_path", "video_id", "video", "vid")
        if any(key in entries for key in record_keys):
            yield entries
            return
        for key, val in entries.items():
            if isinstance(val, list):
                for el in val:
                    if isinstance(el, str):
                        yield {"video_id": str(key), "frames": [el]}
                    elif isinstance(el, dict):
                        rec = dict(el)
                        rec.setdefault("video_id", str(key))
                        yield rec
            elif isinstance(val, str):
                yield {"video_id": str(key), "path": val}
            elif isinstance(val, dict):
                rec = dict(val)
                rec.setdefault("video_id", str(key))
                yield rec


def _extract_frame_value(fv: Any, bases: Sequence[str], default_face_idx: int = 0) -> Tuple[str, Optional[int], int]:
    frame_index = None
    face_idx = default_face_idx
    raw_path = ""
    if isinstance(fv, dict):
        raw_path = _pick_str(fv, FRAME_PATH_KEYS)
        fi = _pick(fv, ("frame_index", "frame_idx", "frame_id", "index"))
        if fi is not None:
            try:
                frame_index = int(fi)
            except Exception:
                frame_index = None
        fc = _pick(fv, ("face_idx", "face_index", "face"))
        if fc is not None:
            try:
                face_idx = int(fc)
            except Exception:
                face_idx = default_face_idx
    elif isinstance(fv, str):
        raw_path = fv
    if not raw_path:
        return "", frame_index, face_idx
    resolved = _resolve_existing(raw_path, bases)
    return resolved, frame_index, face_idx


def _expand_record_items(
    rec: Dict[str, Any],
    dataset_name: str,
    label: int,
    manipulation: str,
    compression: str,
    base_dirs: Sequence[str],
    video_dir_candidates: Any,
    fallback_video_id: str = "",
    invert_flag: bool = False,
    mask_bases: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    rec = dict(rec) if isinstance(rec, dict) else {"path": str(rec)}
    vid = _pick_str(rec, ("video_id", "video", "vid", "video_name", "sequence", "seq", "actor_id", "name", "id"))
    if not vid:
        vid = fallback_video_id
    face_val = _pick(rec, ("face_idx", "face_index", "face"))
    try:
        face_idx = int(face_val) if face_val is not None else 0
    except Exception:
        face_idx = 0
    mask_raw = _pick_str(rec, ("mask_path", "mask", "gt_mask_path"))
    mask_resolved = ""
    if mask_raw:
        mask_resolved = _resolve_existing(mask_raw, list(base_dirs) + list(mask_bases or []))
    extra_bases = list(base_dirs)
    if vid:
        for cand_dir in video_dir_candidates(vid):
            if cand_dir not in extra_bases:
                extra_bases.append(cand_dir)
    frames_val = None
    for key in ("frames", "frame_paths", "images"):
        if key in rec and isinstance(rec[key], (list, tuple)):
            frames_val = list(rec[key])
            break
    if frames_val:
        for idx, fv in enumerate(frames_val):
            path, fi, fcidx = _extract_frame_value(fv, base_dirs, face_idx)
            if not path:
                continue
            frame_mask = mask_resolved
            if isinstance(fv, dict):
                fm = _pick_str(fv, ("mask_path", "mask"))
                if fm:
                    frame_mask = _resolve_existing(fm, [os.path.dirname(path)] + extra_bases)
            if os.path.isdir(path):
                for j, img in enumerate(_list_images(path)):
                    items.append(_make_item_from_frame(img, dataset_name, label, manipulation, compression, vid, j, fcidx, frame_mask, invert_flag))
            else:
                if fi is None:
                    fi = idx
                items.append(_make_item_from_frame(path, dataset_name, label, manipulation, compression, vid, fi, fcidx, frame_mask, invert_flag))
        return items
    direct = _pick_str(rec, FRAME_PATH_KEYS + ("video_path",))
    single_vid = vid
    if direct:
        cand = _resolve_existing(direct, base_dirs)
        lower = direct.lower()
        if lower.endswith(IMAGE_EXTS) or os.path.isfile(cand):
            fi = _pick(rec, ("frame_index", "frame_idx", "frame_id", "index"))
            try:
                fi_int = int(fi) if fi is not None else None
            except Exception:
                fi_int = None
            items.append(_make_item_from_frame(cand, dataset_name, label, manipulation, compression, single_vid, fi_int, face_idx, mask_resolved, invert_flag))
            return items
        if os.path.isdir(cand):
            for j, img in enumerate(_list_images(cand)):
                items.append(_make_item_from_frame(img, dataset_name, label, manipulation, compression, single_vid, j, face_idx, mask_resolved, invert_flag))
            return items
        base_name = os.path.splitext(os.path.basename(direct.replace("\\", "/")))[0]
        if not single_vid:
            single_vid = base_name
    if single_vid:
        for cand_dir in video_dir_candidates(single_vid):
            imgs = _list_images(cand_dir)
            if imgs:
                for j, img in enumerate(imgs):
                    items.append(_make_item_from_frame(img, dataset_name, label, manipulation, compression, single_vid, j, face_idx, mask_resolved, invert_flag))
                break
    return items


def load_dfdcp_items(dfdc_root: Any = None, split: str = "test") -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    root = _path_str(dfdc_root) if dfdc_root is not None else _path_str(get_dfdc_root())
    candidates = []
    if root:
        candidates.append(os.path.join(root, "DFDCP.json"))
        candidates.append(os.path.join(os.path.dirname(os.path.normpath(root)), "DFDCP.json"))
        candidates.append(os.path.join(root, "dfdc", "DFDCP.json"))
    candidates.append(os.path.join(_path_str(PROJECT_ROOT), "datasets", "dfdc", "DFDCP.json"))
    gr = _path_str(get_dfdc_root())
    if gr:
        candidates.append(os.path.join(gr, "DFDCP.json"))
    manifest, data, err = _load_manifest_candidates(candidates)
    if manifest is None:
        return [], _missing_meta("DFDCP.json not found")
    if err is not None:
        return [], _missing_meta(err)
    dfdc_base = os.path.dirname(os.path.normpath(manifest))
    dfdcp_dir = os.path.join(dfdc_base, "DFDCP")
    if not os.path.isdir(dfdcp_dir) and os.path.basename(dfdc_base).lower() == "dfdcp":
        dfdcp_dir = dfdc_base
    bases = [dfdcp_dir, dfdc_base, os.path.join(dfdc_base, "DFDCP"), root, _path_str(PROJECT_ROOT)]

    def video_dirs(vid: str) -> List[str]:
        return [
            os.path.join(dfdcp_dir, split, "frames", vid),
            os.path.join(dfdcp_dir, "frames", vid),
            os.path.join(dfdcp_dir, split, vid),
            os.path.join(dfdcp_dir, vid),
            os.path.join(dfdc_base, "DFDCP", split, "frames", vid),
            os.path.join(dfdc_base, "DFDCP", split, vid),
            os.path.join(dfdc_base, "DFDCP", vid),
            os.path.join(dfdc_base, split, "frames", vid),
            os.path.join(dfdc_base, split, vid),
        ]

    key_defs = [("DFDCP_Real", 0, "real"), ("DFDCP_FakeA", 1, "DFDCP_FakeA"), ("DFDCP_FakeB", 1, "DFDCP_FakeB")]
    items: List[Dict[str, Any]] = []
    if isinstance(data, dict):
        for key, label, manipulation in key_defs:
            raw = data.get(key)
            if raw is None:
                for actual_key in data.keys():
                    if str(actual_key).lower() == key.lower():
                        raw = data[actual_key]
                        break
            for rec in _iter_media_records(raw):
                vid = _pick_str(rec, ("video_id", "video", "vid", "video_name", "sequence", "seq", "name", "id"))
                items.extend(_expand_record_items(rec, "dfdcp", label, manipulation, "raw", bases, video_dirs, vid))
    items = _dedupe_items(items)
    return items, _ok_meta(items, manifest=manifest, split=split)


def load_dfdc_items(dfdc_root: Any = None, split: str = "test") -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    root = _path_str(dfdc_root) if dfdc_root is not None else _path_str(get_dfdc_root())
    candidates = []
    if root:
        candidates.append(os.path.join(root, "DFDC.json"))
        candidates.append(os.path.join(os.path.dirname(os.path.normpath(root)), "DFDC.json"))
        candidates.append(os.path.join(root, "dfdc", "DFDC.json"))
    candidates.append(os.path.join(_path_str(PROJECT_ROOT), "datasets", "dfdc", "DFDC.json"))
    gr = _path_str(get_dfdc_root())
    if gr:
        candidates.append(os.path.join(gr, "DFDC.json"))
    manifest, data, err = _load_manifest_candidates(candidates)
    if manifest is None:
        return [], _missing_meta("DFDC.json not found")
    if err is not None:
        return [], _missing_meta(err)
    dfdc_base = os.path.dirname(os.path.normpath(manifest))
    bases = [dfdc_base, os.path.join(dfdc_base, "DFDC"), os.path.join(dfdc_base, "DFDC", split), root, _path_str(PROJECT_ROOT)]

    def video_dirs(vid: str) -> List[str]:
        return [
            os.path.join(dfdc_base, "DFDC", split, "frames", vid),
            os.path.join(dfdc_base, "DFDC", split, vid),
            os.path.join(dfdc_base, "DFDC", "frames", vid),
            os.path.join(dfdc_base, "DFDC", vid),
            os.path.join(dfdc_base, split, "frames", vid),
            os.path.join(dfdc_base, split, vid),
        ]

    key_defs = [("DFDC_Real", 0, "real"), ("DFDC_Fake", 1, "DFDC_Fake")]
    items: List[Dict[str, Any]] = []
    if isinstance(data, dict):
        for key, label, manipulation in key_defs:
            raw = data.get(key)
            if raw is None:
                for actual_key in data.keys():
                    if str(actual_key).lower() == key.lower():
                        raw = data[actual_key]
                        break
            for rec in _iter_media_records(raw):
                vid = _pick_str(rec, ("video_id", "video", "vid", "video_name", "sequence", "seq", "name", "id"))
                items.extend(_expand_record_items(rec, "dfdc", label, manipulation, "raw", bases, video_dirs, vid))
    items = _dedupe_items(items)
    return items, _ok_meta(items, manifest=manifest, split=split)


def _find_sequences(base_dir: str) -> List[Tuple[str, List[str]]]:
    if not base_dir or not os.path.isdir(base_dir):
        return []
    sequences = []
    for dirpath, dirnames, filenames in os.walk(base_dir):
        images = [name for name in filenames if _is_image(name)]
        if images:
            full_paths = [os.path.normpath(os.path.join(dirpath, name)) for name in images]
            full_paths.sort(key=_natural_key)
            sequences.append((dirpath, full_paths))
    sequences.sort(key=lambda pair: _natural_key(pair[0]))
    return sequences


def load_wilddeepfake_items(wdf_root: Any = None, max_frames_per_seq: int = 32) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    root = _path_str(wdf_root) if wdf_root is not None else _path_str(get_wilddeepfake_root())
    if not root or not os.path.isdir(root):
        return [], _missing_meta("wilddeepfake root not found")
    real_dir = os.path.join(root, "real_test")
    fake_dir = os.path.join(root, "fake_test")
    if not os.path.isdir(real_dir) and not os.path.isdir(fake_dir):
        return [], _missing_meta("real_test and fake_test directories not found")
    items: List[Dict[str, Any]] = []
    max_frames = int(max_frames_per_seq) if max_frames_per_seq is not None else 0
    for split_dir, label, manipulation in ((real_dir, 0, "real"), (fake_dir, 1, "fake")):
        for seq_dir, frames in _find_sequences(split_dir):
            if not frames:
                continue
            n_frames = len(frames)
            if max_frames > 0 and n_frames > max_frames:
                idxs = np.linspace(0, n_frames - 1, num=max_frames)
                sampled = sorted(set(int(round(float(i))) for i in idxs))
            else:
                sampled = list(range(n_frames))
            rel_id = os.path.relpath(seq_dir, root).replace(os.sep, "/")
            for fi in sampled:
                item = _make_item_from_frame(frames[fi], "wilddeepfake", label, manipulation, "raw", rel_id, fi, 0, "", False)
                if item is not None:
                    items.append(item)
    if not items:
        return [], _missing_meta("no WildDeepfake sequences found")
    return items, _ok_meta(items, root=root, max_frames_per_seq=max_frames)


def load_ffiw10k_items(processed_root: Any = None) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    root = _path_str(processed_root) if processed_root is not None else _path_str(get_processed_v3_root())
    candidates = [
        os.path.join(root, "ffiw10k", "manifest_ffiw10k_v3.json"),
        os.path.join(root, "ffiw", "manifest_ffiw10k_v3.json"),
        os.path.join(root, "manifest_ffiw10k_v3.json"),
    ]
    manifest, data, err = _load_manifest_candidates(candidates)
    if manifest is None:
        return [], _missing_meta("manifest_ffiw10k_v3.json not found under processed_v3")
    if err is not None:
        return [], _missing_meta(err)
    entries = _flatten_manifest(data)
    bases = [
        os.path.dirname(manifest),
        os.path.join(root, "ffiw10k"),
        os.path.join(root, "ffiw"),
        root,
        _path_str(PROJECT_ROOT),
        _path_str(get_ffiw_root()),
    ]
    items = []
    for entry in entries:
        item = _normalize_manifest_item(entry, "ffiw10k", bases, default_manipulation="real", compression_default="raw")
        if item is not None:
            items.append(item)
    return items, _ok_meta(items, manifest=manifest, multi_face_max=True)


def _find_df40_json_files(root: str) -> List[str]:
    files: List[str] = []
    if not os.path.isdir(root):
        return files
    try:
        top_names = sorted(os.listdir(root))
    except OSError:
        return files
    found_dir = False
    for name in top_names:
        full = os.path.join(root, name)
        if os.path.isdir(full) and name.lower().startswith("dataset_json"):
            found_dir = True
            for dirpath, dirnames, filenames in os.walk(full):
                for fn in sorted(filenames):
                    lower = fn.lower()
                    if lower.endswith(".json") and (lower.endswith("_ff.json") or "cdf" not in lower):
                        files.append(os.path.join(dirpath, fn))
    if not found_dir:
        for name in top_names:
            full = os.path.join(root, name)
            if os.path.isfile(full) and name.lower().endswith(".json"):
                lower = name.lower()
                if lower.endswith("_ff.json") or "cdf" not in lower:
                    files.append(full)
    return files


def _df40_infer_method(file_path: str, entry: Dict[str, Any], group_key: str) -> Optional[Tuple[str, str]]:
    candidates = []
    for key in ("method", "manipulation", "manip", "model", "generator", "category"):
        val = entry.get(key)
        if isinstance(val, str) and val:
            candidates.append(val)
    if group_key:
        candidates.append(str(group_key))
    stem = os.path.splitext(os.path.basename(file_path))[0]
    candidates.append(stem)
    candidates.append(stem.replace("_ff", ""))
    candidates.append(stem.split("_")[0])
    for cand in candidates:
        key = str(cand).strip().lower()
        if key in DF40_LOOKUP:
            return DF40_LOOKUP[key]
    for cand in candidates:
        key = str(cand).strip().lower()
        for lookup_key, value in DF40_LOOKUP.items():
            if key == lookup_key or key.startswith(lookup_key + "_") or key.endswith("_" + lookup_key):
                return value
    return None


def _df40_walk(obj: Any, split: str, context: Dict[str, Any], out: List[Tuple[Dict[str, Any], Dict[str, Any]]], depth: int = 0) -> None:
    if depth > 10:
        return
    if isinstance(obj, list):
        for el in obj:
            if isinstance(el, dict):
                _df40_walk(el, split, context, out, depth + 1)
            elif isinstance(el, str):
                out.append(({"path": el}, dict(context)))
        return
    if isinstance(obj, str):
        out.append(({"path": obj}, dict(context)))
        return
    if not isinstance(obj, dict):
        return
    lower_map = {str(key).lower(): key for key in obj.keys()}
    if "test" in lower_map and (len(obj) <= 5 or any(x in lower_map for x in ("train", "val", "validation", "training"))):
        _df40_walk(obj[lower_map["test"]], split, context, out, depth + 1)
        return
    if "split" in lower_map and isinstance(obj[lower_map["split"]], (dict, list)):
        split_obj = obj[lower_map["split"]]
        if isinstance(split_obj, dict):
            submap = {str(key).lower(): key for key in split_obj.keys()}
            if split.lower() in submap:
                _df40_walk(split_obj[submap[split.lower()]], split, context, out, depth + 1)
            return
        _df40_walk(split_obj, split, context, out, depth + 1)
        return
    rec_split = obj.get("split")
    if rec_split is None:
        rec_split = obj.get("set")
    if isinstance(rec_split, str) and rec_split.strip().lower() not in ("test", "testing"):
        return
    if _looks_like_item(obj) or any(key in obj for key in ("frames", "frame_paths", "images")):
        out.append((obj, dict(context)))
        return
    for key, val in obj.items():
        lk = str(key).lower()
        if lk in ("meta", "metadata", "stats", "summary", "train", "val", "validation", "training", "info"):
            continue
        if lk in ("test", "testing"):
            _df40_walk(val, split, context, out, depth + 1)
            continue
        if isinstance(val, (list, dict)):
            new_context = dict(context)
            if lk not in ("items", "samples", "records", "entries", "data", "annotations", "videos", "images"):
                new_context["_group_key"] = str(key)
            _df40_walk(val, split, new_context, out, depth + 1)


def load_df40_items(
    df40_root: Any = None,
    categories: Any = ("FS", "FR", "EFS", "FE"),
    max_methods: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    root = _path_str(df40_root) if df40_root is not None else _path_str(get_df40_root())
    if not root or not os.path.isdir(root):
        return [], _missing_meta("DF40 root not found")
    json_files = _find_df40_json_files(root)
    if not json_files:
        return [], _missing_meta("no dataset_json files found under DF40 root")
    if categories is None:
        categories = ("FS", "FR", "EFS", "FE")
    if isinstance(categories, str):
        categories = (categories,)
    requested_cats = [str(cat).upper() for cat in categories]
    requested_set = set(requested_cats)
    allowed_methods: List[str] = []
    for cat, methods in DF40_METHOD_CATEGORIES.items():
        if cat.upper() in requested_set:
            allowed_methods.extend(methods)
    if max_methods is not None:
        try:
            limit = int(max_methods)
        except Exception:
            limit = None
        if limit is not None and limit >= 0:
            allowed_methods = allowed_methods[:limit]
    allowed_lower = {method.lower() for method in allowed_methods}
    items: List[Dict[str, Any]] = []
    methods_used = set()
    categories_used = set()
    parsed_files = 0
    for json_file in json_files:
        try:
            data = _read_json(json_file)
        except Exception:
            continue
        parsed_files += 1
        records: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
        _df40_walk(data, "test", {}, records)
        for rec, ctx in records:
            group_key = str(ctx.get("_group_key", ""))
            method_info = _df40_infer_method(json_file, rec, group_key)
            rec_label = _norm_label(rec.get("label"))
            if rec_label is None and "is_fake" in rec:
                rec_label = _norm_label(rec.get("is_fake"))
            path_hint = _pick_str(rec, FRAME_PATH_KEYS + ("video_path",))
            hint_text = (os.path.basename(json_file) + " " + group_key + " " + path_hint + " " + json_file).lower()
            real_hint = (
                "faceforensics++_real_data_for_df40" in hint_text
                or "real_data" in hint_text
                or "youtube" in hint_text
                or "original" in hint_text
                or ("real" in hint_text and "fake" not in hint_text)
            )
            label = rec_label
            manipulation = _pick_str(rec, ("manipulation", "manip", "method", "attack", "model", "generator"))
            category = ""
            canonical = ""
            if method_info is not None:
                category, canonical = method_info
                if canonical.lower() not in allowed_lower:
                    continue
                if label is None:
                    label = 1
                if not manipulation:
                    manipulation = canonical
                if label == 1:
                    methods_used.add(canonical)
                    categories_used.add(category)
            else:
                if manipulation:
                    matched_info = DF40_LOOKUP.get(manipulation.strip().lower())
                    if matched_info is not None:
                        category, canonical = matched_info
                        if canonical.lower() not in allowed_lower:
                            continue
                        manipulation = canonical
                        if label is None:
                            label = 1
                        if label == 1:
                            methods_used.add(canonical)
                            categories_used.add(category)
                    elif label is None:
                        label = 0 if ("real" in manipulation.lower() and "fake" not in manipulation.lower()) else 1
                elif label is None:
                    label = 0 if real_hint else 1
                if label == 1 and not category:
                    if not manipulation:
                        stem = os.path.splitext(os.path.basename(json_file))[0]
                        manipulation = group_key if group_key and group_key.lower() not in ("test", "testing") else stem
                    if requested_set != set(DF40_METHOD_CATEGORIES.keys()):
                        continue
            if label == 0:
                if not manipulation:
                    manipulation = "real"
            elif not manipulation:
                stem = os.path.splitext(os.path.basename(json_file))[0]
                manipulation = group_key if group_key else stem
            if label == 1 and category and category.upper() not in requested_set:
                continue
            bases = [root, os.path.dirname(json_file), _path_str(PROJECT_ROOT)]
            if manipulation:
                for cand_dir in (os.path.join(root, manipulation), os.path.join(root, manipulation.lower())):
                    if cand_dir not in bases:
                        bases.append(cand_dir)
            if label == 0:
                for cand_dir in (os.path.join(root, "FaceForensics++_real_data_for_DF40"), os.path.join(root, "faceforensics++_real_data_for_df40")):
                    if cand_dir not in bases:
                        bases.append(cand_dir)
            vid = _pick_str(rec, ("video_id", "video", "vid", "video_name", "sequence", "seq", "name", "id"))
            if vid:
                for base in list(bases):
                    vid_dir = os.path.join(base, vid)
                    if vid_dir not in bases:
                        bases.append(vid_dir)
            face_val = _pick(rec, ("face_idx", "face_index", "face"))
            try:
                face_idx = int(face_val) if face_val is not None else 0
            except Exception:
                face_idx = 0
            mask_raw = _pick_str(rec, ("mask_path", "mask", "gt_mask_path"))
            mask_path = _resolve_existing(mask_raw, bases) if mask_raw else ""
            frames_val = None
            for key in ("frames", "frame_paths", "images"):
                if key in rec and isinstance(rec[key], (list, tuple)):
                    frames_val = list(rec[key])
                    break
            candidates = []
            if frames_val:
                for idx, fv in enumerate(frames_val):
                    path, fi, fcidx = _extract_frame_value(fv, bases, face_idx)
                    if path:
                        candidates.append((path, fi if fi is not None else idx, fcidx))
            else:
                direct = _pick_str(rec, FRAME_PATH_KEYS + ("video_path",))
                if direct:
                    path, fi, fcidx = _extract_frame_value(direct, bases, face_idx)
                    if path:
                        if os.path.isdir(path):
                            for j, img in enumerate(_list_images(path)):
                                candidates.append((img, j, fcidx))
                        elif direct.lower().endswith(IMAGE_EXTS) or os.path.isfile(path) or rec_label is None:
                            candidates.append((path, fi, fcidx))
            for path, fi, fcidx in candidates:
                frame_mask = mask_path
                if os.path.isdir(path):
                    for j, img in enumerate(_list_images(path)):
                        item = _make_item_from_frame(img, "df40", label, manipulation, "raw", vid, j, fcidx, frame_mask, False)
                        if item is not None:
                            items.append(item)
                else:
                    item = _make_item_from_frame(path, "df40", label, manipulation, "raw", vid, fi, fcidx, frame_mask, False)
                    if item is not None:
                        items.append(item)
    if parsed_files == 0:
        return [], _missing_meta("failed to parse DF40 JSON files")
    items = _dedupe_items(items)
    meta = _ok_meta(
        items,
        root=root,
        categories=requested_cats,
        methods_used=sorted(methods_used),
        categories_used=sorted(categories_used),
        num_methods=len(methods_used),
        json_files=len(json_files),
    )
    return items, meta


def _build_mask_index(mask_dirs: Sequence[str]) -> Dict[str, str]:
    index: Dict[str, str] = {}
    for mask_dir in mask_dirs:
        if not mask_dir or not os.path.isdir(mask_dir):
            continue
        for dirpath, dirnames, filenames in os.walk(mask_dir):
            for fn in sorted(filenames):
                if _is_image(fn):
                    stem = os.path.splitext(fn)[0]
                    if stem not in index:
                        index[stem] = os.path.normpath(os.path.join(dirpath, fn))
    return index


def load_dolos_items(
    dolos_root: Any = None,
    methods: Any = ("lama", "ldm", "pluralistic", "repaint-p2-9k"),
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    root = _path_str(dolos_root) if dolos_root is not None else _path_str(get_dolos_root())
    if not root or not os.path.isdir(root):
        return [], _missing_meta("DOLOS root not found")
    celebahq_dir = os.path.join(root, "celebahq")
    real_candidates = [os.path.join(celebahq_dir, "real", "test"), os.path.join(root, "real", "test")]
    real_dir = next((path for path in real_candidates if os.path.isdir(path)), None)
    fake_bases = [os.path.join(celebahq_dir, "fake"), os.path.join(root, "fake")]
    fake_base = next((path for path in fake_bases if os.path.isdir(path)), None)
    mask_dirs = [
        os.path.join(root, "masks", "test"),
        os.path.join(celebahq_dir, "masks", "test"),
        os.path.join(celebahq_dir, "masks"),
        os.path.join(root, "masks"),
    ]
    mask_index = _build_mask_index(mask_dirs)
    if methods is None:
        method_list = []
        if fake_base and os.path.isdir(fake_base):
            method_list = sorted([name for name in os.listdir(fake_base) if os.path.isdir(os.path.join(fake_base, name))])
    elif isinstance(methods, str):
        method_list = [methods]
    else:
        method_list = [str(method) for method in methods]
    items: List[Dict[str, Any]] = []
    methods_found: List[str] = []
    if real_dir:
        for idx, img in enumerate(_list_images(real_dir)):
            stem = os.path.splitext(os.path.basename(img))[0]
            mask_path = mask_index.get(stem, "")
            item = _make_item_from_frame(img, "dolos", 0, "real", "raw", stem, idx, 0, mask_path, True)
            if item is not None:
                items.append(item)
    if fake_base:
        for method in method_list:
            method_dir = os.path.join(fake_base, method)
            if not os.path.isdir(method_dir):
                continue
            images_dir = os.path.join(method_dir, "images", "test")
            if not os.path.isdir(images_dir):
                alt_dir = os.path.join(method_dir, "test")
                if os.path.isdir(alt_dir):
                    images_dir = alt_dir
            imgs = _list_images(images_dir)
            if not imgs:
                continue
            methods_found.append(method)
            for idx, img in enumerate(imgs):
                stem = os.path.splitext(os.path.basename(img))[0]
                mask_path = mask_index.get(stem, "")
                item = _make_item_from_frame(img, "dolos", 1, method, "raw", stem, idx, 0, mask_path, True)
                if item is not None:
                    items.append(item)
    if not items:
        return [], _missing_meta("no DOLOS images found")
    items = _dedupe_items(items)
    meta = _ok_meta(items, root=root, invert_mask_polarity=True, methods_found=methods_found, num_methods=len(methods_found))
    return items, meta


class SyntheticSmokeDatasetV3(Dataset):
    def __init__(
        self,
        num_samples: int = 64,
        target_size: int = 224,
        seed: int = 42,
        multi_face: bool = False,
        compressions: Any = ("c23", "c40"),
    ) -> None:
        self.num_samples = int(num_samples)
        self.target_size = int(target_size)
        self.seed = int(seed)
        self.multi_face = bool(multi_face)
        if isinstance(compressions, str):
            self.compressions = (compressions,)
        else:
            self.compressions = tuple(compressions) if compressions else ("c23",)
        self.manipulations = ["youtube", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "DeepFakeDetection", "FaceShifter"]
        self.items = [{"label": 0 if self.manipulations[i % len(self.manipulations)] == "youtube" else 1, "manipulation": self.manipulations[i % len(self.manipulations)], "is_sbi": False, "dataset": "synthetic"} for i in range(self.num_samples)]

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Dict[str, Any]:
        idx = int(index)
        if idx < 0:
            idx += self.num_samples
        if self.num_samples <= idx < 2 * self.num_samples:
            idx -= self.num_samples
        if idx < 0 or idx >= self.num_samples:
            raise IndexError(idx)
        rng = np.random.default_rng(self.seed + idx * 1009)
        size = self.target_size
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        bg_color = rng.uniform(20.0, 210.0, size=3).astype(np.float32)
        img = np.ones((size, size, 3), dtype=np.float32) * bg_color[None, None, :]
        gradient_dir = rng.uniform(-40.0, 40.0, size=3).astype(np.float32)
        img += (xx[:, :, None] / max(1.0, float(size - 1))) * gradient_dir[None, None, :]
        img += rng.normal(0.0, 4.0, size=(size, size, 3)).astype(np.float32)
        cx = int(size * rng.uniform(0.35, 0.65))
        cy = int(size * rng.uniform(0.38, 0.62))
        ax = int(size * rng.uniform(0.18, 0.28))
        ay = int(size * rng.uniform(0.22, 0.32))
        face_mask = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(face_mask, (cx, cy), (max(4, ax), max(4, ay)), 0, 0, 360, 255, -1)
        face_color = rng.uniform(90.0, 240.0, size=3).astype(np.float32)
        face_bool = face_mask > 0
        img[face_bool] = face_color[None, :] + rng.normal(0.0, 6.0, size=(int(face_bool.sum()), 3)).astype(np.float32)
        if self.multi_face:
            cx2 = int(size * rng.uniform(0.68, 0.82))
            cy2 = int(size * rng.uniform(0.55, 0.72))
            ax2 = max(4, ax // 2)
            ay2 = max(4, ay // 2)
            face2 = np.zeros((size, size), dtype=np.uint8)
            cv2.ellipse(face2, (cx2, cy2), (ax2, ay2), 0, 0, 360, 255, -1)
            img[face2 > 0] = face_color[None, :] * 0.92 + rng.normal(0.0, 5.0, size=(int((face2 > 0).sum()), 3)).astype(np.float32)
            cv2.ellipse(face_mask, (cx2, cy2), (ax2, ay2), 0, 0, 360, 255, -1)
        manipulation = self.manipulations[idx % len(self.manipulations)]
        label = 0 if manipulation == "youtube" else 1
        mask = np.zeros((size, size), dtype=np.uint8)
        if label == 1:
            mx = max(4, int(ax * 0.65))
            my = max(4, int(ay * 0.65))
            cv2.ellipse(mask, (cx, cy), (mx, my), 0, 0, 360, 255, -1)
            if self.multi_face:
                cv2.ellipse(mask, (cx2, cy2), (max(4, ax // 3), max(4, ay // 3)), 0, 0, 360, 255, -1)
            mask_bool = mask > 0
            shift = rng.uniform(-18.0, 18.0, size=3).astype(np.float32)
            img[mask_bool] = np.clip(img[mask_bool] + shift[None, :], 0.0, 255.0)
        rgb = np.clip(img, 0.0, 255.0).astype(np.uint8)
        mask_bin = (mask >= 128).astype(np.float32)
        rgb_tensor = torch.from_numpy(np.ascontiguousarray(rgb.astype(np.float32).transpose(2, 0, 1) / 255.0))
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask_bin[None, :, :]))
        compression = self.compressions[idx % len(self.compressions)]
        return {
            "rgb": rgb_tensor,
            "label": int(label),
            "mask": mask_tensor,
            "has_mask": True,
            "is_sbi": False,
            "video_id": "synth_{:05d}".format(idx),
            "frame_index": int(idx),
            "face_idx": 0,
            "manipulation": str(manipulation),
            "compression": str(compression),
            "dataset": "synthetic",
            "rgb_path": "",
        }
