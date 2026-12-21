import argparse
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from tqdm import tqdm

try:
    import onnxruntime as ort
except Exception:
    ort = None

try:
    from src_v3.config_v3 import (
        ARCFACE_DST_112,
        CROP_SCALE,
        FFPP_MANIPULATIONS,
        FRAMES_PER_VIDEO,
        IMG_SAVE_SIZE,
        PROJECT_ROOT,
        get_celebdf_root,
        get_ffiw_root,
        get_ffpp_root,
        get_processed_v3_root,
        is_video_in_official_split,
        load_official_ffpp_splits,
    )
except ImportError:
    from config_v3 import (
        ARCFACE_DST_112,
        CROP_SCALE,
        FFPP_MANIPULATIONS,
        FRAMES_PER_VIDEO,
        IMG_SAVE_SIZE,
        PROJECT_ROOT,
        get_celebdf_root,
        get_ffiw_root,
        get_ffpp_root,
        get_processed_v3_root,
        is_video_in_official_split,
        load_official_ffpp_splits,
    )

logger = logging.getLogger("extractor_v3")

FaceDetection = Tuple[Tuple[float, float, float, float], float, np.ndarray]


def _binarize_mask(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.ndim == 3:
        if arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            arr = arr[:, :, 0]
    elif arr.ndim != 2:
        raise ValueError(f"mask must be 2D or 3D, got shape {arr.shape}")
    return (arr >= 128).astype(np.uint8) * 255


def _estimate_align_affine(src: np.ndarray, dst: np.ndarray) -> Optional[np.ndarray]:
    M = None
    try:
        M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    except cv2.error:
        M = None
    if M is None:
        try:
            M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC)
        except cv2.error:
            M = None
    if M is None:
        return None
    M = np.asarray(M, dtype=np.float64).reshape(2, 3)
    if not np.all(np.isfinite(M)):
        return None
    return M


def _fallback_square_affine(src: np.ndarray, out_w: int, out_h: int, scale: float) -> np.ndarray:
    min_x = float(np.min(src[:, 0]))
    max_x = float(np.max(src[:, 0]))
    min_y = float(np.min(src[:, 1]))
    max_y = float(np.max(src[:, 1]))
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    side = max(span_x, span_y) * max(float(scale), 1e-3)
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0
    zoom = min(out_w, out_h) / side
    M = np.zeros((2, 3), dtype=np.float64)
    M[0, 0] = zoom
    M[1, 1] = zoom
    M[0, 2] = out_w / 2.0 - zoom * center_x
    M[1, 2] = out_h / 2.0 - zoom * center_y
    return M


def img_align_crop(
    img_bgr: np.ndarray,
    landmarks_5pt: np.ndarray,
    outsize: Tuple[int, int] = (256, 256),
    scale: float = 1.3,
    mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    out_w = int(outsize[0])
    out_h = int(outsize[1])
    if out_w <= 0 or out_h <= 0:
        raise ValueError(f"outsize must be positive, got {outsize}")
    if float(scale) <= 0.0:
        raise ValueError(f"scale must be positive, got {scale}")
    src = np.asarray(landmarks_5pt, dtype=np.float64)
    if src.size != 10:
        raise ValueError(f"landmarks_5pt must hold 5 xy points, got shape {src.shape}")
    src = src.reshape(5, 2)
    dst = np.array(ARCFACE_DST_112, dtype=np.float64, copy=True).reshape(5, 2)
    dst[:, 0] = dst[:, 0] * (out_w / 112.0)
    dst[:, 1] = dst[:, 1] * (out_h / 112.0)
    margin_rate = float(scale) - 1.0
    x_margin = out_w * margin_rate / 2.0
    y_margin = out_h * margin_rate / 2.0
    dst[:, 0] = (dst[:, 0] + x_margin) * (out_w / (out_w + 2.0 * x_margin))
    dst[:, 1] = (dst[:, 1] + y_margin) * (out_h / (out_h + 2.0 * y_margin))
    M = _estimate_align_affine(src, dst)
    if M is None:
        M = _fallback_square_affine(src, out_w, out_h, float(scale))
    aligned_face = cv2.warpAffine(
        img_bgr,
        M,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    aligned_mask = None
    if mask is not None:
        binary_mask = _binarize_mask(mask)
        aligned_mask = cv2.warpAffine(
            binary_mask,
            M,
            (out_w, out_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return aligned_face, aligned_mask, M


def get_uniform_frame_indices(total_frames: int, num_frames: int = 32) -> List[int]:
    total_frames = int(total_frames)
    num_frames = int(num_frames)
    if total_frames <= 0 or num_frames <= 0:
        return []
    if total_frames <= num_frames:
        return list(range(total_frames))
    spaced = np.round(np.linspace(0, total_frames - 1, num_frames)).astype(np.int64)
    spaced = np.unique(spaced)
    return [int(index) for index in spaced]


def select_largest_face(detected_faces: List[FaceDetection]) -> Optional[FaceDetection]:
    if not detected_faces:
        return None
    return max(detected_faces, key=lambda face: (float(face[0][2]) * float(face[0][3]), float(face[1])))


def select_faces_for_frame(
    detected_faces: List[FaceDetection],
    multi_face: bool = False,
    max_faces: int = 8,
) -> List[FaceDetection]:
    if not detected_faces:
        return []
    if not multi_face:
        largest = select_largest_face(detected_faces)
        return [largest] if largest is not None else []
    ranked = sorted(detected_faces, key=lambda face: float(face[1]), reverse=True)
    return ranked[: max(1, int(max_faces))]


MASK_GUIDED_MIN_OVERLAP = 0.05


def _mask_overlap(binary_mask: np.ndarray, bbox: Sequence[float]) -> float:
    """Fraction of the detection box (x, y, w, h) covered by the manipulation mask."""
    h, w = binary_mask.shape[:2]
    x0 = int(max(0, np.floor(float(bbox[0]))))
    y0 = int(max(0, np.floor(float(bbox[1]))))
    x1 = int(min(w, np.ceil(float(bbox[0]) + float(bbox[2]))))
    y1 = int(min(h, np.ceil(float(bbox[1]) + float(bbox[3]))))
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float((binary_mask[y0:y1, x0:x1] > 0).mean())


def select_face_by_mask(
    detected_faces: List[FaceDetection],
    mask: Optional[np.ndarray],
    min_overlap: float = MASK_GUIDED_MIN_OVERLAP,
) -> Tuple[Optional[FaceDetection], float]:
    """Pick the detection the manipulation mask covers most. Returns (None, overlap) when no face
    reaches min_overlap, i.e. the manipulated face was not detected in this frame."""
    if not detected_faces or mask is None:
        return None, 0.0
    binary = _binarize_mask(mask)
    best, best_overlap = None, 0.0
    for face in detected_faces:
        overlap = _mask_overlap(binary, face[0])
        if overlap > best_overlap:
            best, best_overlap = face, overlap
    if best is None or best_overlap < float(min_overlap):
        return None, best_overlap
    return best, best_overlap


def _nms(dets: np.ndarray, iou_threshold: float) -> List[int]:
    if dets.shape[0] == 0:
        return []
    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]
    scores = dets[:, 4]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep: List[int] = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter_w = np.maximum(0.0, xx2 - xx1)
        inter_h = np.maximum(0.0, yy2 - yy1)
        inter = inter_w * inter_h
        union = areas[i] + areas[rest] - inter
        iou = inter / np.maximum(union, 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


def _distance2bbox(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    x1 = points[:, 0] - distance[:, 0]
    y1 = points[:, 1] - distance[:, 1]
    x2 = points[:, 0] + distance[:, 2]
    y2 = points[:, 1] + distance[:, 3]
    return np.stack([x1, y1, x2, y2], axis=-1)


def _distance2kps(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    preds = []
    for i in range(0, distance.shape[1], 2):
        px = points[:, i % 2] + distance[:, i]
        py = points[:, i % 2 + 1] + distance[:, i + 1]
        preds.append(px)
        preds.append(py)
    return np.stack(preds, axis=-1)


def _retinaface_priors(
    width: int,
    height: int,
    dense: bool = False,
    steps: Sequence[int] = (8, 16, 32),
    min_sizes: Sequence[Sequence[int]] = ((16, 32), (64, 128), (256, 512)),
) -> np.ndarray:
    anchors = []
    for step, mins in zip(steps, min_sizes):
        grid_h = int(math.ceil(height / float(step)))
        grid_w = int(math.ceil(width / float(step)))
        for row in range(grid_h):
            for col in range(grid_w):
                for min_size in mins:
                    skx = min_size / float(width)
                    sky = min_size / float(height)
                    if dense and min_size == 32:
                        offsets_y = (0.0, 0.25, 0.5, 0.75)
                        offsets_x = (0.0, 0.25, 0.5, 0.75)
                    elif dense and min_size == 64:
                        offsets_y = (0.0, 0.5)
                        offsets_x = (0.0, 0.5)
                    else:
                        offsets_y = (0.5,)
                        offsets_x = (0.5,)
                    for offset_y in offsets_y:
                        for offset_x in offsets_x:
                            cx = (col + offset_x) * step / float(width)
                            cy = (row + offset_y) * step / float(height)
                            anchors.append((cx, cy, skx, sky))
    if not anchors:
        return np.zeros((0, 4), dtype=np.float32)
    return np.asarray(anchors, dtype=np.float32)


def _decode_retinaface(
    loc: np.ndarray,
    conf: np.ndarray,
    landm: Optional[np.ndarray],
    priors: np.ndarray,
    variance: Sequence[float] = (0.1, 0.2),
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    boxes = np.concatenate(
        (
            priors[:, :2] + loc[:, :2] * variance[0] * priors[:, 2:],
            priors[:, 2:] * np.exp(loc[:, 2:] * variance[1]),
        ),
        axis=1,
    )
    boxes[:, :2] -= boxes[:, 2:] / 2.0
    boxes[:, 2:] += boxes[:, :2]
    scores = conf[:, 1]
    landms = None
    if landm is not None:
        parts = []
        for point_index in range(5):
            parts.append(priors[:, :2] + landm[:, 2 * point_index: 2 * point_index + 2] * variance[0] * priors[:, 2:])
        landms = np.concatenate(parts, axis=1)
    return boxes.astype(np.float32), scores.astype(np.float32), landms


class SCRFDDetectorV3:
    name = "scrfd"

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        score_threshold: float = 0.50,
        nms_threshold: float = 0.40,
        input_size: Tuple[int, int] = (640, 640),
    ) -> None:
        if ort is None:
            raise RuntimeError("onnxruntime is not installed; the scrfd detector needs onnxruntime or onnxruntime-gpu")
        resolved = Path(model_path) if model_path else PROJECT_ROOT / "models" / "scrfd_10g_bnkps.onnx"
        if not resolved.is_file():
            raise FileNotFoundError(f"SCRFD model not found: {resolved}; download scrfd_10g_bnkps.onnx into models/ or pass model_path")
        self.model_path = Path(resolved)
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.fmc = 3
        self._feat_stride_fpn = [8, 16, 32]
        self._num_anchors = 2
        self._center_cache: Dict[Tuple[int, int, int, int], np.ndarray] = {}
        self.session = self._create_session(self.model_path)
        self._input_name = self.session.get_inputs()[0].name
        self._num_outputs = len(self.session.get_outputs())
        if self._num_outputs not in (6, 9):
            raise RuntimeError(f"unexpected SCRFD onnx output count {self._num_outputs} in {self.model_path}")
        self.use_kps = self._num_outputs == 9

    def _create_session(self, model_file: Path) -> Any:
        session_options = ort.SessionOptions()
        session_options.log_severity_level = 3
        try:
            try:
                return ort.InferenceSession(str(model_file), sess_options=session_options, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            except Exception:
                return ort.InferenceSession(str(model_file), sess_options=session_options, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise RuntimeError(f"failed to create onnxruntime session for {model_file}: {exc}") from exc

    def _anchor_centers(self, level: int, stride: int, grid_h: int, grid_w: int) -> np.ndarray:
        key = (level, stride, grid_h, grid_w)
        cached = self._center_cache.get(key)
        if cached is not None:
            return cached
        centers = np.stack(np.mgrid[:grid_h, :grid_w][::-1], axis=-1)
        centers = (centers * stride).astype(np.float32)
        centers = np.tile(centers, [self._num_anchors, 1])
        centers = np.reshape(centers, (-1, 2))
        if len(self._center_cache) < 16:
            self._center_cache[key] = centers
        return centers

    def detect(self, frame_bgr: np.ndarray) -> List[FaceDetection]:
        frame_h, frame_w = frame_bgr.shape[:2]
        target_w, target_h = self.input_size
        blob = cv2.dnn.blobFromImage(
            frame_bgr,
            1.0 / 128.0,
            (target_w, target_h),
            (127.5, 127.5, 127.5),
            swapRB=True,
        )
        outs = self.session.run(None, {self._input_name: blob})
        scores_list = []
        boxes_list = []
        kpss_list = []
        for idx, stride in enumerate(self._feat_stride_fpn):
            scores = np.asarray(outs[idx], dtype=np.float32)
            bbox_preds = np.asarray(outs[idx + self.fmc], dtype=np.float32) * stride
            kps_preds = None
            if self.use_kps:
                kps_preds = np.asarray(outs[idx + self.fmc * 2], dtype=np.float32) * stride
            grid_h = target_h // stride
            grid_w = target_w // stride
            if grid_h <= 0 or grid_w <= 0:
                continue
            anchor_centers = self._anchor_centers(idx, stride, grid_h, grid_w)
            scores_flat = scores.reshape(-1, 1)
            bbox_flat = bbox_preds.reshape(-1, 4)
            if scores_flat.shape[0] != anchor_centers.shape[0]:
                raise RuntimeError(f"SCRFD onnx layout mismatch in {self.model_path}: {scores_flat.shape[0]} predictions vs {anchor_centers.shape[0]} anchors at stride {stride}")
            pos_inds = np.where(scores_flat[:, 0] >= self.score_threshold)[0]
            if pos_inds.size == 0:
                continue
            boxes = _distance2bbox(anchor_centers, bbox_flat)
            scores_list.append(scores_flat[pos_inds])
            boxes_list.append(boxes[pos_inds])
            if self.use_kps:
                kps_flat = kps_preds.reshape(-1, 10)
                if kps_flat.shape[0] != anchor_centers.shape[0]:
                    raise RuntimeError(f"SCRFD onnx layout mismatch in {self.model_path}: kps rows {kps_flat.shape[0]} vs anchors {anchor_centers.shape[0]}")
                kpss_list.append(_distance2kps(anchor_centers, kps_flat).reshape(-1, 5, 2)[pos_inds])
        if not scores_list:
            return []
        scores = np.vstack(scores_list)
        boxes = np.vstack(boxes_list)
        dets = np.hstack((boxes, scores)).astype(np.float32)
        order = scores[:, 0].argsort()[::-1]
        dets = dets[order]
        keep = _nms(dets, self.nms_threshold)
        dets = dets[keep]
        kpss = None
        if self.use_kps and kpss_list:
            kpss = np.vstack(kpss_list)[order][keep]
        scale_x = frame_w / float(target_w)
        scale_y = frame_h / float(target_h)
        results = []
        for row in range(dets.shape[0]):
            x1 = max(0.0, min(float(dets[row, 0]) * scale_x, frame_w - 1.0))
            y1 = max(0.0, min(float(dets[row, 1]) * scale_y, frame_h - 1.0))
            x2 = max(0.0, min(float(dets[row, 2]) * scale_x, frame_w - 1.0))
            y2 = max(0.0, min(float(dets[row, 3]) * scale_y, frame_h - 1.0))
            score = float(dets[row, 4])
            width = x2 - x1
            height = y2 - y1
            if width <= 2.0 or height <= 2.0:
                continue
            kps = None
            if kpss is not None:
                kps = np.empty((5, 2), dtype=np.float32)
                kps[:, 0] = np.clip(kpss[row, :, 0] * scale_x, 0.0, frame_w - 1.0)
                kps[:, 1] = np.clip(kpss[row, :, 1] * scale_y, 0.0, frame_h - 1.0)
            results.append(((x1, y1, width, height), score, kps))
        return results


class YuNetDetectorV3:
    name = "yunet"

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        score_threshold: float = 0.50,
        nms_threshold: float = 0.30,
        top_k: int = 5000,
    ) -> None:
        resolved = Path(model_path) if model_path else PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
        if not resolved.is_file():
            raise FileNotFoundError(f"YuNet model not found: {resolved}; download face_detection_yunet_2023mar.onnx into models/ or pass model_path")
        self.model_path = Path(resolved)
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)
        try:
            self._detector = cv2.FaceDetectorYN.create(
                str(self.model_path),
                "",
                (320, 320),
                self.score_threshold,
                self.nms_threshold,
                self.top_k,
            )
        except Exception as exc:
            raise RuntimeError(f"cv2.FaceDetectorYN.create failed for {self.model_path}; upgrade opencv-python to at least 4.5.4 ({exc})") from exc
        self._input_size = (320, 320)

    def detect(self, frame_bgr: np.ndarray) -> List[FaceDetection]:
        frame_h, frame_w = frame_bgr.shape[:2]
        if self._input_size != (frame_w, frame_h):
            self._detector.setInputSize((frame_w, frame_h))
            self._input_size = (frame_w, frame_h)
        _, faces = self._detector.detect(frame_bgr)
        if faces is None or len(faces) == 0:
            return []
        results = []
        for face in faces:
            x = float(face[0])
            y = float(face[1])
            width = float(face[2])
            height = float(face[3])
            score = float(face[-1])
            if width <= 2.0 or height <= 2.0:
                continue
            if score < self.score_threshold:
                continue
            kps = None
            if len(face) >= 15:
                kps = np.array(
                    [
                        [face[4], face[5]],
                        [face[6], face[7]],
                        [face[8], face[9]],
                        [face[10], face[11]],
                        [face[12], face[13]],
                    ],
                    dtype=np.float32,
                )
            results.append(((x, y, width, height), score, kps))
        return results


class RetinaFaceDetectorV3:
    name = "retinaface"

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        score_threshold: float = 0.50,
        nms_threshold: float = 0.40,
        input_size: Tuple[int, int] = (640, 640),
        backend: str = "retinaface_pytorch",
    ) -> None:
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.variance = (0.1, 0.2)
        self.model_path = None
        self._backend = None
        self._package = None
        self._insightface_app = None
        self._session = None
        self._session_input_name = None
        self._priors = None
        self._use_kps = False
        self._torch_model = None
        failures: List[str] = []
        requested = str(backend).strip().lower()
        if requested not in ("retinaface_pytorch", "auto"):
            raise ValueError(f"unknown retinaface backend {backend!r}; expected retinaface_pytorch or auto")
        torch_model = self._try_retinaface_pytorch(failures)
        if torch_model is not None:
            self._backend = "retinaface_pytorch"
            self._torch_model = torch_model
            return
        if requested == "retinaface_pytorch":
            raise RuntimeError("retinaface_pytorch backend unavailable: " + " | ".join(failures))
        package_face = self._try_package(failures)
        if package_face is not None:
            self._backend = "retina_face_tf"
            self._package = package_face
            return
        insightface_app = self._try_insightface(failures)
        if insightface_app is not None:
            self._backend = "insightface"
            self._insightface_app = insightface_app
            return
        if self._try_local_onnx(model_path, failures):
            self._backend = "onnx"
            return
        raise RuntimeError("no usable retinaface backend: " + " | ".join(failures))

    def _try_retinaface_pytorch(self, failures: List[str]) -> Optional[Any]:
        try:
            import torch
            from retinaface.pre_trained_models import get_model
        except Exception as exc:
            failures.append(f"retinaface_pytorch import failed: {exc}")
            return None
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = get_model("resnet50_2020-07-20", max_size=max(self.input_size), device=device)
            model.eval()
            return model
        except Exception as exc:
            failures.append(f"retinaface_pytorch resnet50_2020-07-20 weights unavailable: {exc}")
            return None

    def _detect_retinaface_pytorch(self, frame_bgr: np.ndarray) -> List[FaceDetection]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        response = self._torch_model.predict_jsons(rgb, confidence_threshold=self.score_threshold, nms_threshold=self.nms_threshold)
        results = []
        for face in response or []:
            bbox = face.get("bbox") or []
            if len(bbox) < 4:
                continue
            score = float(face.get("score", 0.0))
            if score < self.score_threshold:
                continue
            x1, y1, x2, y2 = (float(v) for v in bbox[:4])
            width = x2 - x1
            height = y2 - y1
            if width <= 2.0 or height <= 2.0:
                continue
            kps = None
            landmarks = face.get("landmarks") or []
            if len(landmarks) == 5:
                kps = np.asarray(landmarks, dtype=np.float32).reshape(5, 2)
            results.append(((x1, y1, width, height), score, kps))
        return results

    def _try_package(self, failures: List[str]) -> Optional[Any]:
        try:
            from retinaface import RetinaFace
        except Exception as exc:
            failures.append(f"pip package retinaface (retinaface_pytorch) import failed: {exc}")
            return None
        try:
            if hasattr(RetinaFace, "build_model"):
                RetinaFace.build_model()
        except Exception as exc:
            failures.append(f"retinaface pre_trained_models weights unavailable offline: {exc}")
            return None
        return RetinaFace

    def _try_insightface(self, failures: List[str]) -> Optional[Any]:
        try:
            from insightface.app import FaceAnalysis
        except Exception as exc:
            failures.append(f"insightface import failed: {exc}")
            return None
        try:
            try:
                app = FaceAnalysis(name="retinaface_r50_v1", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            except Exception:
                app = FaceAnalysis(name="retinaface_r50_v1", providers=["CPUExecutionProvider"])
            app.prepare(ctx_id=0, det_size=self.input_size)
            if not isinstance(app.models, dict) or app.models.get("detection") is None:
                raise RuntimeError("detection model missing in the insightface model pack")
            return app
        except Exception as exc:
            failures.append(f"insightface FaceAnalysis(retinaface_r50_v1) init failed offline: {exc}")
            return None

    def _try_local_onnx(self, model_path: Optional[Union[str, Path]], failures: List[str]) -> bool:
        if ort is None:
            failures.append("onnxruntime is not installed")
            return False
        resolved = Path(model_path) if model_path else PROJECT_ROOT / "models" / "retinaface_resnet50.onnx"
        if not resolved.is_file():
            failures.append(f"local onnx model not found: {resolved}")
            return False
        try:
            session_options = ort.SessionOptions()
            session_options.log_severity_level = 3
            try:
                self._session = ort.InferenceSession(str(resolved), sess_options=session_options, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            except Exception:
                self._session = ort.InferenceSession(str(resolved), sess_options=session_options, providers=["CPUExecutionProvider"])
            self.model_path = Path(resolved)
            self._session_input_name = self._session.get_inputs()[0].name
            return True
        except Exception as exc:
            failures.append(f"failed to open {resolved} with onnxruntime: {exc}")
            return False

    def detect(self, frame_bgr: np.ndarray) -> List[FaceDetection]:
        if self._backend == "onnx":
            return self._detect_onnx(frame_bgr)
        if self._backend == "insightface":
            return self._detect_insightface(self._insightface_app, frame_bgr)
        if self._backend == "retinaface_pytorch":
            return self._detect_retinaface_pytorch(frame_bgr)
        if self._backend == "retina_face_tf":
            return self._detect_package(self._package, frame_bgr)
        raise RuntimeError("retinaface backend is not initialised")

    def _detect_package(self, RetinaFace: Any, frame_bgr: np.ndarray) -> List[FaceDetection]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        try:
            response = RetinaFace.detect_faces(rgb)
        except Exception as exc:
            logger.warning("retinaface package detection failed: %s", exc)
            return []
        if not isinstance(response, dict):
            return []
        results = []
        for key in sorted(response.keys()):
            face = response[key]
            if not isinstance(face, dict):
                continue
            score = float(face.get("score", 0.0))
            if score < self.score_threshold:
                continue
            area = face.get("facial_area")
            if not area or len(area) < 4:
                continue
            x1 = float(area[0])
            y1 = float(area[1])
            x2 = float(area[2])
            y2 = float(area[3])
            width = x2 - x1
            height = y2 - y1
            if width <= 2.0 or height <= 2.0:
                continue
            landmarks = face.get("landmarks")
            kps = None
            if isinstance(landmarks, dict):
                try:
                    kps = np.array(
                        [
                            [float(landmarks["right_eye"][0]), float(landmarks["right_eye"][1])],
                            [float(landmarks["left_eye"][0]), float(landmarks["left_eye"][1])],
                            [float(landmarks["nose"][0]), float(landmarks["nose"][1])],
                            [float(landmarks["mouth_right"][0]), float(landmarks["mouth_right"][1])],
                            [float(landmarks["mouth_left"][0]), float(landmarks["mouth_left"][1])],
                        ],
                        dtype=np.float32,
                    )
                except (KeyError, TypeError, ValueError, IndexError):
                    kps = None
            results.append(((x1, y1, width, height), score, kps))
        return results

    def _detect_insightface(self, app: Any, frame_bgr: np.ndarray) -> List[FaceDetection]:
        try:
            faces = app.get(frame_bgr)
        except Exception as exc:
            logger.warning("insightface detection failed: %s", exc)
            return []
        results = []
        for face in faces:
            bbox = np.asarray(face.bbox, dtype=np.float64).reshape(-1)
            if bbox.size < 4:
                continue
            x1 = float(bbox[0])
            y1 = float(bbox[1])
            x2 = float(bbox[2])
            y2 = float(bbox[3])
            width = x2 - x1
            height = y2 - y1
            score = float(np.asarray(face.det_score).reshape(()))
            if width <= 2.0 or height <= 2.0 or score < self.score_threshold:
                continue
            kps = None
            raw_kps = getattr(face, "kps", None)
            if raw_kps is not None:
                try:
                    kps = np.asarray(raw_kps, dtype=np.float32).reshape(5, 2)
                except (TypeError, ValueError):
                    kps = None
            results.append(((x1, y1, width, height), score, kps))
        return results

    def _split_outputs(self, outputs: Any) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        loc = None
        conf = None
        landm = None
        for output in outputs:
            array = np.asarray(output)
            if array.ndim < 2:
                continue
            last_dim = int(array.shape[-1])
            if last_dim == 4 and loc is None:
                loc = array.reshape(-1, 4)
            elif last_dim == 2 and conf is None:
                conf = array.reshape(-1, 2)
            elif last_dim == 10 and landm is None:
                landm = array.reshape(-1, 10)
        return loc, conf, landm

    def _ensure_priors(self) -> None:
        if self._priors is not None:
            return
        if self._session is None or self._session_input_name is None:
            raise RuntimeError("retinaface onnx backend is not initialised")
        target_w, target_h = self.input_size
        dummy = np.zeros((1, 3, target_h, target_w), dtype=np.float32)
        outputs = self._session.run(None, {self._session_input_name: dummy})
        loc, conf, landm = self._split_outputs(outputs)
        if loc is None or conf is None:
            raise RuntimeError(f"unexpected output layout in {self.model_path}: could not find loc and conf tensors")
        if loc.shape[0] != conf.shape[0]:
            raise RuntimeError(f"anchor count mismatch in {self.model_path}: loc {loc.shape[0]} vs conf {conf.shape[0]}")
        if landm is not None and landm.shape[0] != loc.shape[0]:
            raise RuntimeError(f"anchor count mismatch in {self.model_path}: loc {loc.shape[0]} vs landmarks {landm.shape[0]}")
        self._use_kps = landm is not None
        plain = _retinaface_priors(target_w, target_h, dense=False)
        dense = _retinaface_priors(target_w, target_h, dense=True)
        if plain.shape[0] == loc.shape[0]:
            self._priors = plain
        elif dense.shape[0] == loc.shape[0]:
            self._priors = dense
        else:
            raise RuntimeError(f"unsupported anchor layout in {self.model_path}: outputs need {loc.shape[0]} anchors, plain config gives {plain.shape[0]}, dense config gives {dense.shape[0]}")

    def _detect_onnx(self, frame_bgr: np.ndarray) -> List[FaceDetection]:
        self._ensure_priors()
        frame_h, frame_w = frame_bgr.shape[:2]
        target_w, target_h = self.input_size
        resized = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        blob = resized.astype(np.float32) - np.array([104.0, 117.0, 123.0], dtype=np.float32)
        blob = blob.transpose(2, 0, 1)[np.newaxis, ...]
        outputs = self._session.run(None, {self._session_input_name: blob})
        loc, conf, landm = self._split_outputs(outputs)
        if loc is None or conf is None:
            raise RuntimeError(f"unexpected output layout in {self.model_path}")
        boxes, scores, landms = _decode_retinaface(loc, conf, landm, self._priors, self.variance)
        pos = np.where(scores >= self.score_threshold)[0]
        if pos.size == 0:
            return []
        boxes = boxes[pos] * np.array([target_w, target_h, target_w, target_h], dtype=np.float32)
        scores = scores[pos]
        landm_pts = None
        if landms is not None:
            landm_pts = landms[pos] * np.array([target_w, target_h] * 5, dtype=np.float32)
        dets = np.hstack((boxes, scores.reshape(-1, 1))).astype(np.float32)
        order = scores.argsort()[::-1]
        dets = dets[order]
        if landm_pts is not None:
            landm_pts = landm_pts[order]
        keep = _nms(dets, self.nms_threshold)
        dets = dets[keep]
        if landm_pts is not None:
            landm_pts = landm_pts[keep]
        scale_x = frame_w / float(target_w)
        scale_y = frame_h / float(target_h)
        results = []
        for row in range(dets.shape[0]):
            x1 = max(0.0, min(float(dets[row, 0]) * scale_x, frame_w - 1.0))
            y1 = max(0.0, min(float(dets[row, 1]) * scale_y, frame_h - 1.0))
            x2 = max(0.0, min(float(dets[row, 2]) * scale_x, frame_w - 1.0))
            y2 = max(0.0, min(float(dets[row, 3]) * scale_y, frame_h - 1.0))
            width = x2 - x1
            height = y2 - y1
            if width <= 2.0 or height <= 2.0:
                continue
            kps = None
            if landm_pts is not None:
                pts = landm_pts[row].reshape(5, 2)
                kps = np.empty((5, 2), dtype=np.float32)
                kps[:, 0] = np.clip(pts[:, 0] * scale_x, 0.0, frame_w - 1.0)
                kps[:, 1] = np.clip(pts[:, 1] * scale_y, 0.0, frame_h - 1.0)
            results.append(((x1, y1, width, height), float(dets[row, 4]), kps))
        return results


_DETECTOR_ALIASES = {
    "scrfd": "scrfd",
    "scrfd_10g": "scrfd",
    "scrfd_10g_bnkps": "scrfd",
    "yunet": "yunet",
    "yu_net": "yunet",
    "face_detection_yunet": "yunet",
    "retinaface": "retinaface",
    "retinaface_r50": "retinaface",
}


def create_detector(
    detector_name: str,
    model_path: Optional[Union[str, Path]] = None,
    score_threshold: float = 0.50,
    allow_fallback: bool = False,
    retinaface_backend: str = "retinaface_pytorch",
) -> Any:
    canonical = _DETECTOR_ALIASES.get(str(detector_name).strip().lower(), str(detector_name).strip().lower())
    if canonical == "scrfd":
        return SCRFDDetectorV3(model_path=model_path, score_threshold=score_threshold)
    if canonical == "yunet":
        return YuNetDetectorV3(model_path=model_path, score_threshold=score_threshold)
    if canonical == "retinaface":
        try:
            return RetinaFaceDetectorV3(model_path=model_path, score_threshold=score_threshold, backend=retinaface_backend)
        except Exception as exc:
            if allow_fallback:
                logger.warning("retinaface unavailable (%s); falling back to the scrfd detector", exc)
                return SCRFDDetectorV3(model_path=None, score_threshold=score_threshold)
            candidate = Path(model_path) if model_path else PROJECT_ROOT / "models" / "retinaface_resnet50.onnx"
            raise RuntimeError(
                "RetinaFace is unavailable in this offline environment. "
                "Tried: pip package retinaface (retinaface_pytorch), insightface.app.FaceAnalysis, "
                f"and the local onnx model {candidate}. "
                "Fix offline: pip install retinaface or insightface, or place retinaface_resnet50.onnx under "
                f"{PROJECT_ROOT / 'models'} or pass --model_path. "
                "Alternatively run with --detector scrfd or --detector yunet."
            ) from exc
    raise ValueError(f"unknown detector {detector_name!r}; expected scrfd, yunet or retinaface")


def _list_videos(directory: Union[str, Path]) -> List[Path]:
    folder = Path(directory)
    if not folder.is_dir():
        return []
    video_suffixes = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg"}
    return sorted(
        (item for item in folder.iterdir() if item.is_file() and item.suffix.lower() in video_suffixes),
        key=lambda item: item.name,
    )


def _resolve_dir(*candidates: Optional[Union[str, Path]]) -> Optional[Path]:
    for candidate in candidates:
        if candidate is None:
            continue
        path = Path(candidate)
        if path.is_dir():
            return path
    return None


def _first_existing_file(*candidates: Optional[Union[str, Path]]) -> Optional[Path]:
    for candidate in candidates:
        if candidate is None:
            continue
        path = Path(candidate)
        if path.is_file():
            return path
    return None


def _resolve_root(explicit: Optional[Union[str, Path]], getter: Any, label: str) -> Path:
    root = Path(explicit) if explicit else Path(getter())
    if not root.is_dir():
        raise FileNotFoundError(f"{label} dataset root not found: {root}; pass an explicit root or fix the configuration")
    return root


def _read_frames_at(cap: Any, frame_indices: Iterable[int]) -> Dict[int, np.ndarray]:
    frames: Dict[int, np.ndarray] = {}
    targets = sorted(set(int(index) for index in frame_indices))
    if not targets:
        return frames
    pointer = -1
    for target in targets:
        if target < pointer:
            continue
        while pointer < target:
            if not cap.grab():
                return frames
            pointer += 1
        grabbed, frame = cap.retrieve()
        if grabbed and frame is not None and frame.size > 0:
            frames[target] = frame
    return frames


def _read_first_frames(cap: Any, max_frames: int) -> Dict[int, np.ndarray]:
    frames: Dict[int, np.ndarray] = {}
    index = 0
    while index < max_frames:
        grabbed, frame = cap.read()
        if not grabbed:
            break
        if frame is not None and frame.size > 0:
            frames[index] = frame
        index += 1
    return frames


_FFPP_SPLITS_CACHE: Optional[Dict[str, Any]] = None


def _get_ffpp_splits() -> Any:
    global _FFPP_SPLITS_CACHE
    if _FFPP_SPLITS_CACHE is None:
        _FFPP_SPLITS_CACHE = load_official_ffpp_splits()
    return _FFPP_SPLITS_CACHE


def _in_split(split_value: Any, stem: str) -> bool:
    if split_value is None:
        return False
    try:
        return bool(is_video_in_official_split(split_value, stem))
    except Exception:
        return False


def _build_split_lookup(splits: Any) -> Any:
    split_pairs = []
    if isinstance(splits, dict):
        for split_name, split_value in splits.items():
            if isinstance(split_value, (list, tuple, set)):
                split_pairs.append((str(split_name), split_value))
            elif isinstance(split_value, dict):
                for sub_name, sub_value in split_value.items():
                    if isinstance(sub_value, (list, tuple, set)):
                        split_pairs.append((f"{split_name}/{sub_name}", sub_value))

    def lookup(stem: str) -> Optional[str]:
        for split_name, split_value in split_pairs:
            if _in_split(split_value, stem):
                return split_name
        return None

    return lookup


def _extract_test_split(splits: Any) -> Any:
    if isinstance(splits, dict):
        if splits.get("test") is not None:
            return splits["test"]
        for split_name, split_value in splits.items():
            if "test" in str(split_name).lower() and split_value is not None:
                return split_value
    raise RuntimeError("official FF++ splits have no test split; check load_official_ffpp_splits in config_v3")


def _ffpp_mask_video_path(ffpp_root: Path, manipulation: str, stem: str) -> Optional[Path]:
    candidates = [
        ffpp_root / "manipulated_sequences" / manipulation / "masks" / "videos" / f"{stem}.mp4",
        ffpp_root / manipulation / "masks" / "videos" / f"{stem}.mp4",
        ffpp_root / "manipulated_sequences" / manipulation / "masks" / f"{stem}.mp4",
    ]
    return _first_existing_file(*candidates)


def _dfd_mask_video_path(ffpp_root: Path, stem: str) -> Optional[Path]:
    candidates = [
        ffpp_root / "manipulated_sequences" / "DeepFakeDetection" / "masks" / "videos" / f"{stem}.mp4",
        ffpp_root / "DeepFakeDetection" / "masks" / "videos" / f"{stem}.mp4",
        ffpp_root / "manipulated_sequences" / "DeepFakeDetection" / "masks" / f"{stem}.mp4",
    ]
    return _first_existing_file(*candidates)


def _faceshifter_videos_dir(faceshifter_root: Optional[Union[str, Path]], ffpp_root: Optional[Path], compression: str) -> Optional[Path]:
    if faceshifter_root is not None:
        base = Path(faceshifter_root)
        resolved = _resolve_dir(
            base / compression / "videos",
            base / "raw" / "videos",
            base / "videos",
            base,
        )
        if resolved is not None:
            return resolved
    if ffpp_root is not None:
        resolved = _resolve_dir(
            ffpp_root / "FaceShifter" / compression / "videos",
            ffpp_root / "faceshifter" / compression / "videos",
            ffpp_root / "manipulated_sequences" / "FaceShifter" / compression / "videos",
        )
        if resolved is not None:
            return resolved
    return _resolve_dir(
        PROJECT_ROOT / "datasets" / "FaceShifter" / compression / "videos",
        PROJECT_ROOT / "FaceShifter" / compression / "videos",
    )


def _entry_key(entry: Dict[str, Any]) -> Tuple[str, str, str, str]:
    return (
        str(entry.get("dataset", "")),
        str(entry.get("manipulation") or ""),
        str(entry.get("compression") or ""),
        str(entry.get("video_id", "")),
    )


def _load_manifest_entries(manifest_path: Path, overwrite: bool) -> Tuple[List[Dict[str, Any]], set]:
    if overwrite or not manifest_path.is_file():
        return [], set()
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("could not parse existing manifest %s (%s); starting fresh", manifest_path, exc)
        return [], set()
    entries = data.get("entries", []) if isinstance(data, dict) else []
    if not isinstance(entries, list):
        entries = []
    done_keys = {_entry_key(entry) for entry in entries if isinstance(entry, dict)}
    return entries, done_keys


def _write_manifest(manifest_path: Path, metadata: Dict[str, Any], entries: List[Dict[str, Any]]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_name(manifest_path.name + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump({"metadata": metadata, "entries": entries}, handle, ensure_ascii=False)
    tmp_path.replace(manifest_path)


def _extract_video(
    video_path: Path,
    mask_video_path: Optional[Path],
    detector: Any,
    num_frames: int,
    out_size: Tuple[int, int],
    crop_scale: float,
    multi_face: bool,
    max_faces: int,
    faces_root: Path,
    masks_root: Path,
    rel_dir: str,
    base_entry: Dict[str, Any],
    mask_reduce: str = "gray",
    face_select: str = "largest",
) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning("cannot open video: %s", video_path)
        return {"status": "unreadable", "entries": [], "frames": 0, "faces": 0, "masks": 0}
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: Dict[int, np.ndarray] = {}
    if total_frames > 0:
        frames = _read_frames_at(cap, get_uniform_frame_indices(total_frames, num_frames))
    cap.release()
    if not frames:
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            frames = _read_first_frames(cap, num_frames)
        cap.release()
    if not frames:
        logger.warning("no frames decoded from %s", video_path)
        return {"status": "empty", "entries": [], "frames": 0, "faces": 0, "masks": 0, "skipped_no_mask": 0, "skipped_low_overlap": 0}
    mask_frames: Dict[int, np.ndarray] = {}
    if mask_video_path is not None:
        mask_cap = cv2.VideoCapture(str(mask_video_path))
        if mask_cap.isOpened():
            mask_total = int(mask_cap.get(cv2.CAP_PROP_FRAME_COUNT))
            targets = sorted(frames.keys())
            if mask_total > 0:
                mask_frames = _read_frames_at(mask_cap, targets)
            if not mask_frames:
                mask_cap.release()
                mask_cap = cv2.VideoCapture(str(mask_video_path))
                if mask_cap.isOpened():
                    mask_frames = _read_first_frames(mask_cap, targets[-1] + 1)
            mask_cap.release()
        else:
            logger.warning("cannot open mask video: %s", mask_video_path)
    entries: List[Dict[str, Any]] = []
    saved_faces = 0
    saved_masks = 0
    skipped_no_mask = 0
    skipped_low_overlap = 0
    for frame_index in sorted(frames.keys()):
        frame = frames[frame_index]
        detected = detector.detect(frame)
        mask_frame = mask_frames.get(frame_index)
        if mask_frame is not None and mask_reduce == "max" and mask_frame.ndim == 3:
            # Coloured masks (FFIW-10K draws them in magenta, grey value ~118) vanish under the
            # BGR->grey conversion in _binarize_mask; the brightest channel keeps them.
            mask_frame = mask_frame.max(axis=2)
        mask_overlap = None
        if face_select == "mask":
            # Multi-person scenes: take the face the manipulation mask covers, not the largest one.
            # Frames whose mask is missing or covers no detected face are dropped, never guessed.
            if mask_frame is None:
                skipped_no_mask += 1
                continue
            chosen, mask_overlap = select_face_by_mask([d for d in detected if d[2] is not None], mask_frame)
            if chosen is None:
                skipped_low_overlap += 1
                continue
            selected = [chosen]
        else:
            selected = select_faces_for_frame(detected, multi_face=multi_face, max_faces=max_faces)
        if not selected:
            continue
        for face_idx, (bbox, score, kps) in enumerate(selected):
            if kps is None:
                continue
            try:
                src_points = np.asarray(kps, dtype=np.float64).reshape(5, 2)
            except (TypeError, ValueError):
                continue
            if not np.all(np.isfinite(src_points)):
                continue
            try:
                aligned_face, aligned_mask, _affine = img_align_crop(
                    frame,
                    src_points,
                    outsize=out_size,
                    scale=crop_scale,
                    mask=mask_frame,
                )
            except Exception as exc:
                logger.warning("alignment failed for %s frame %d (%s)", video_path, frame_index, exc)
                continue
            file_name = "frame_%05d_face%02d.png" % (frame_index, face_idx)
            rel_path = (Path(rel_dir) / file_name).as_posix()
            face_png = faces_root / rel_dir / file_name
            face_png.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(face_png), aligned_face):
                logger.warning("failed to write %s", face_png)
                continue
            saved_faces += 1
            mask_rel_path = None
            if aligned_mask is not None:
                mask_png = masks_root / rel_dir / file_name
                mask_png.parent.mkdir(parents=True, exist_ok=True)
                if cv2.imwrite(str(mask_png), aligned_mask):
                    saved_masks += 1
                    mask_rel_path = rel_path
                else:
                    logger.warning("failed to write %s", mask_png)
            entry = {
                "frame_path": rel_path,
                "mask_path": mask_rel_path,
                "has_mask": mask_rel_path is not None,
                "label": int(base_entry["label"]),
                "dataset": base_entry["dataset"],
                "manipulation": base_entry["manipulation"],
                "compression": base_entry["compression"],
                "split": base_entry["split"],
                "video_id": base_entry["video_id"],
                "frame_index": int(frame_index),
                "face_idx": int(face_idx),
                "bbox_xywh": [round(float(bbox[0]), 2), round(float(bbox[1]), 2), round(float(bbox[2]), 2), round(float(bbox[3]), 2)],
                "landmarks_5pt": [[round(float(px), 2), round(float(py), 2)] for px, py in src_points.tolist()],
                "det_score": round(float(score), 4),
                "detector": base_entry["detector"],
                "crop_scale": base_entry["crop_scale"],
                "aligned": base_entry["aligned"],
            }
            if mask_overlap is not None:
                entry["face_select"] = "mask"
                entry["mask_overlap"] = round(float(mask_overlap), 4)
            for extra_key, extra_value in base_entry["extra_fields"].items():
                entry[extra_key] = extra_value
            entries.append(entry)
    status = "ok" if saved_faces > 0 else "no_face"
    return {"status": status, "entries": entries, "frames": len(frames), "faces": saved_faces, "masks": saved_masks, "skipped_no_mask": skipped_no_mask, "skipped_low_overlap": skipped_low_overlap}


def _process_jobs(
    dataset_name: str,
    jobs: List[Dict[str, Any]],
    ctx: Dict[str, Any],
    manifest_path: Path,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    entries, done_keys = _load_manifest_entries(manifest_path, bool(ctx["overwrite"]))
    faces_root = ctx["output_dir"] / dataset_name / "faces"
    masks_root = ctx["output_dir"] / dataset_name / "masks"
    stats: Dict[str, Any] = {
        "videos_total": len(jobs),
        "videos_processed": 0,
        "videos_skipped_existing": 0,
        "videos_failed": 0,
        "videos_no_face": 0,
        "frames_sampled": 0,
        "faces_saved": 0,
        "masks_saved": 0,
        "frames_skipped_no_mask": 0,
        "frames_skipped_low_overlap": 0,
    }
    if entries:
        logger.info("%s: resuming with %d entries already in %s", dataset_name, len(entries), manifest_path)
    for job in tqdm(jobs, desc=dataset_name, unit="video"):
        key = (
            dataset_name,
            str(job.get("manipulation") or ""),
            str(job.get("compression") or ""),
            str(job.get("video_id") or ""),
        )
        if key in done_keys and not bool(ctx["overwrite"]):
            stats["videos_skipped_existing"] += 1
            continue
        video_path = Path(job["path"])
        if not video_path.is_file():
            logger.warning("%s: video not found: %s", dataset_name, video_path)
            stats["videos_failed"] += 1
            continue
        base_entry = {
            "label": int(job["label"]),
            "dataset": dataset_name,
            "manipulation": job.get("manipulation"),
            "compression": job.get("compression"),
            "split": job.get("split"),
            "video_id": job.get("video_id") or video_path.stem,
            "detector": ctx["detector_name"],
            "crop_scale": float(ctx["crop_scale"]),
            "aligned": True,
            "extra_fields": job.get("extra_fields") or {},
        }
        outcome = _extract_video(
            video_path=video_path,
            mask_video_path=job.get("mask"),
            detector=ctx["detector"],
            num_frames=int(ctx["num_frames"]),
            out_size=ctx["out_size"],
            crop_scale=float(ctx["crop_scale"]),
            multi_face=bool(job.get("multi_face", False)),
            max_faces=int(ctx["max_faces"]),
            faces_root=faces_root,
            masks_root=masks_root,
            rel_dir=job["rel_dir"],
            base_entry=base_entry,
            mask_reduce=str(job.get("mask_reduce", "gray")),
            face_select=str(job.get("face_select", "largest")),
        )
        entries.extend(outcome["entries"])
        stats["videos_processed"] += 1
        stats["frames_sampled"] += outcome["frames"]
        stats["faces_saved"] += outcome["faces"]
        stats["masks_saved"] += outcome["masks"]
        stats["frames_skipped_no_mask"] += int(outcome.get("skipped_no_mask", 0))
        stats["frames_skipped_low_overlap"] += int(outcome.get("skipped_low_overlap", 0))
        if outcome["status"] in ("unreadable", "empty"):
            stats["videos_failed"] += 1
        elif outcome["faces"] == 0:
            stats["videos_no_face"] += 1
            logger.warning("%s: no faces extracted from %s", dataset_name, video_path)
    metadata: Dict[str, Any] = {
        "dataset": dataset_name,
        "detector": ctx["detector_name"],
        "detector_backend": ctx.get("detector_backend"),
        "detector_requested": ctx.get("detector_requested"),
        "score_threshold": float(getattr(ctx["detector"], "score_threshold", float("nan"))),
        "frames_per_video": int(ctx["num_frames"]),
        "img_save_size": [int(ctx["out_size"][0]), int(ctx["out_size"][1])],
        "crop_scale": float(ctx["crop_scale"]),
        "output_root": str(ctx["output_dir"]),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    metadata.update(stats)
    if extra_metadata:
        metadata.update(extra_metadata)
    _write_manifest(manifest_path, metadata, entries)
    logger.info(
        "%s: %d total entries, %d faces saved, %d masks saved, manifest at %s",
        dataset_name,
        len(entries),
        stats["faces_saved"],
        stats["masks_saved"],
        manifest_path,
    )
    return {"manifest_path": str(manifest_path), "metadata": metadata, "entry_count": len(entries)}


def _run_ffpp(ctx: Dict[str, Any]) -> Dict[str, Any]:
    root = _resolve_root(ctx["ffpp_root"], get_ffpp_root, "FF++ (FaceForensics++)")
    splits = _get_ffpp_splits()
    split_lookup = _build_split_lookup(splits)
    manipulations = list(FFPP_MANIPULATIONS)
    compressions = tuple(ctx["compressions"]) or ("c23", "c40")
    jobs = []
    for compression in compressions:
        real_dir = _resolve_dir(
            root / "original_sequences" / "youtube" / compression / "videos",
            root / "youtube" / compression / "videos",
            root / compression / "videos",
        )
        if real_dir is None:
            raise FileNotFoundError(f"FF++ youtube real videos not found for compression {compression}; expected {root / 'original_sequences' / 'youtube' / compression / 'videos'}")
        for video_path in _list_videos(real_dir):
            stem = video_path.stem
            split = split_lookup(stem)
            jobs.append(
                {
                    "path": video_path,
                    "label": 0,
                    "manipulation": "youtube",
                    "compression": compression,
                    "split": split,
                    "video_id": stem,
                    "rel_dir": f"{split or 'unsplit'}/{compression}/youtube/{stem}",
                    "mask": None,
                    "multi_face": False,
                    "extra_fields": {},
                }
            )
        for manipulation in manipulations:
            manip_dir = _resolve_dir(
                root / "manipulated_sequences" / manipulation / compression / "videos",
                root / manipulation / compression / "videos",
            )
            if manip_dir is None:
                logger.warning("FF++ %s videos not found for compression %s; skipping this manipulation", manipulation, compression)
                continue
            for video_path in _list_videos(manip_dir):
                stem = video_path.stem
                split = split_lookup(stem)
                jobs.append(
                    {
                        "path": video_path,
                        "label": 1,
                        "manipulation": manipulation,
                        "compression": compression,
                        "split": split,
                        "video_id": stem,
                        "rel_dir": f"{split or 'unsplit'}/{compression}/{manipulation}/{stem}",
                        "mask": _ffpp_mask_video_path(root, manipulation, stem),
                        "multi_face": False,
                        "extra_fields": {},
                    }
                )
    if not jobs:
        raise FileNotFoundError(f"no FF++ videos found under {root}")
    real_count = sum(1 for job in jobs if job["label"] == 0)
    logger.info("ffpp: queued %d youtube real videos and %d manipulated videos for compressions %s", real_count, len(jobs) - real_count, ", ".join(compressions))
    return _process_jobs(
        "ffpp",
        jobs,
        ctx,
        ctx["output_dir"] / "manifest_ffpp_v3.json",
        extra_metadata={"compressions": list(compressions), "manipulations": manipulations},
    )


def _run_faceshifter(ctx: Dict[str, Any]) -> Dict[str, Any]:
    root = _resolve_root(ctx["ffpp_root"], get_ffpp_root, "FF++ (FaceForensics++)")
    test_split = _extract_test_split(_get_ffpp_splits())
    compressions = tuple(ctx["compressions"]) or ("c23", "c40")
    jobs = []
    for compression in compressions:
        videos_dir = _faceshifter_videos_dir(ctx["faceshifter_root"], root, compression)
        if videos_dir is None:
            raise FileNotFoundError(f"FaceShifter videos directory not found for compression {compression}; pass faceshifter_root or place the dataset next to the FF++ root")
        videos = _list_videos(videos_dir)
        kept = [video_path for video_path in videos if _in_split(test_split, video_path.stem)]
        logger.info("faceshifter %s: %d of %d videos pass the official FF++ test split", compression, len(kept), len(videos))
        for video_path in kept:
            stem = video_path.stem
            jobs.append(
                {
                    "path": video_path,
                    "label": 1,
                    "manipulation": "FaceShifter",
                    "compression": compression,
                    "split": "test",
                    "video_id": stem,
                    "rel_dir": f"{compression}/{stem}",
                    "mask": None,
                    "multi_face": False,
                    "extra_fields": {},
                }
            )
    if not jobs:
        raise FileNotFoundError("no FaceShifter videos matched the official FF++ test split")
    return _process_jobs(
        "faceshifter",
        jobs,
        ctx,
        ctx["output_dir"] / "manifest_faceshifter_v3.json",
        extra_metadata={"compressions": list(compressions)},
    )


def _run_dfd(ctx: Dict[str, Any], mask_guided: bool = False) -> Dict[str, Any]:
    """DFD c23/c40. mask_guided=True extracts only the fake videos, choosing in every frame the
    face the manipulation mask covers (supplementary "clean" set; the reals are the standard
    largest-face actors crops)."""
    root = _resolve_root(ctx["ffpp_root"], get_ffpp_root, "FF++ (FaceForensics++)")
    compressions = tuple(ctx["compressions"]) or ("c23", "c40")
    jobs = []
    for compression in compressions:
        actors_dir = _resolve_dir(
            root / "original_sequences" / "actors" / compression / "videos",
            root / "actors" / compression / "videos",
        )
        if actors_dir is None:
            raise FileNotFoundError(f"DeepFakeDetection actors videos not found for compression {compression}; expected {root / 'original_sequences' / 'actors' / compression / 'videos'}")
        dfd_dir = _resolve_dir(
            root / "manipulated_sequences" / "DeepFakeDetection" / compression / "videos",
            root / "DeepFakeDetection" / compression / "videos",
        )
        if dfd_dir is None:
            raise FileNotFoundError(f"DeepFakeDetection fake videos not found for compression {compression}; expected {root / 'manipulated_sequences' / 'DeepFakeDetection' / compression / 'videos'}")
        actor_videos = _list_videos(actors_dir)
        dfd_videos = _list_videos(dfd_dir)
        logger.info("dfd %s: found %d actors videos and %d DeepFakeDetection videos", compression, len(actor_videos), len(dfd_videos))
        if len(actor_videos) != 363:
            logger.warning("dfd %s: expected 363 actors videos, found %d", compression, len(actor_videos))
        if len(dfd_videos) != 3068:
            logger.warning("dfd %s: expected 3068 DeepFakeDetection videos, found %d", compression, len(dfd_videos))
        for video_path in ([] if mask_guided else actor_videos):
            stem = video_path.stem
            jobs.append(
                {
                    "path": video_path,
                    "label": 0,
                    "manipulation": "actors",
                    "compression": compression,
                    "split": "test",
                    "video_id": stem,
                    "rel_dir": f"{compression}/actors/{stem}",
                    "mask": None,
                    "multi_face": False,
                    "extra_fields": {},
                }
            )
        for video_path in dfd_videos:
            stem = video_path.stem
            jobs.append(
                {
                    "path": video_path,
                    "label": 1,
                    "manipulation": "DeepFakeDetection",
                    "compression": compression,
                    "split": "test",
                    "video_id": stem,
                    "rel_dir": f"{compression}/DeepFakeDetection/{stem}",
                    "mask": _dfd_mask_video_path(root, stem),
                    "multi_face": False,
                    "face_select": "mask" if mask_guided else "largest",
                    "extra_fields": {},
                }
            )
    if not jobs:
        raise FileNotFoundError(f"no DeepFakeDetection videos found under {root}")
    name = "dfd_maskguided" if mask_guided else "dfd"
    extra: Dict[str, Any] = {"compressions": list(compressions)}
    if mask_guided:
        extra.update({"face_select": "mask_overlap", "min_mask_overlap": MASK_GUIDED_MIN_OVERLAP, "reals_from": "manifest_dfd_v3.json"})
    return _process_jobs(name, jobs, ctx, ctx["output_dir"] / f"manifest_{name}_v3.json", extra_metadata=extra)


def _run_celebdf(ctx: Dict[str, Any]) -> Dict[str, Any]:
    root = _resolve_root(ctx["celebdf_root"], get_celebdf_root, "Celeb-DF")
    list_file = _first_existing_file(
        root / "List_of_testing_videos.txt",
        root / "list_of_testing_videos.txt",
        root / "lists" / "List_of_testing_videos.txt",
    )
    if list_file is None:
        raise FileNotFoundError(f"Celeb-DF List_of_testing_videos.txt not found under {root}")
    jobs = []
    for raw_line in list_file.read_text(encoding="utf-8", errors="ignore").splitlines():
        token = raw_line.strip().replace("\\", "/")
        if not token:
            continue
        label = 0 if ("YouTube-real" in token or "Celeb-real" in token) else 1
        if "/" in token:
            category = token.split("/")[0]
        else:
            category = "Celeb-synthesis" if label == 1 else "Celeb-real"
        candidates = [root / token]
        if "/" not in token:
            candidates.extend(
                [
                    root / "Celeb-real" / token,
                    root / "Celeb-synthesis" / token,
                    root / "YouTube-real" / token,
                    root / "Celeb-fake" / token,
                ]
            )
        video_path = _first_existing_file(*candidates)
        if video_path is None:
            logger.warning("celebdf: listed video not found: %s", token)
            continue
        stem = video_path.stem
        jobs.append(
            {
                "path": video_path,
                "label": label,
                "manipulation": category,
                "compression": None,
                "split": "test",
                "video_id": stem,
                "rel_dir": f"{category}/{stem}",
                "mask": None,
                "multi_face": False,
                "extra_fields": {"official_518_test_list": True},
            }
        )
    if not jobs:
        raise FileNotFoundError(f"no Celeb-DF test videos could be resolved from {list_file}")
    if len(jobs) != 518:
        logger.warning("celebdf: expected 518 official test videos, resolved %d", len(jobs))
    return _process_jobs(
        "celebdf",
        jobs,
        ctx,
        ctx["output_dir"] / "manifest_celebdf_v3.json",
        extra_metadata={"official_518_test_list": True, "test_list_file": str(list_file)},
    )


def _run_ffiw(ctx: Dict[str, Any]) -> Dict[str, Any]:
    root = _resolve_root(ctx["ffiw_root"], get_ffiw_root, "FFIW10K")
    split = "val"
    source_dir = _resolve_dir(root / "source" / split, root / split / "source")
    target_dir = _resolve_dir(root / "target" / split, root / split / "target")
    mask_dir = _resolve_dir(root / "target_mask" / split, root / split / "target_mask", root / "mask" / split)
    if source_dir is None or target_dir is None:
        raise FileNotFoundError(f"FFIW10K {split} directories not found under {root}; expected source/{split} and target/{split}")
    source_videos = _list_videos(source_dir)
    target_videos = _list_videos(target_dir)
    logger.info("ffiw10k: found %d source real videos and %d target fake videos in %s", len(source_videos), len(target_videos), split)
    if len(source_videos) != 250:
        logger.warning("ffiw10k: expected 250 source val videos, found %d", len(source_videos))
    if len(target_videos) != 250:
        logger.warning("ffiw10k: expected 250 target val videos, found %d", len(target_videos))
    jobs = []
    for video_path in source_videos:
        stem = video_path.stem
        jobs.append(
            {
                "path": video_path,
                "label": 0,
                "manipulation": "source",
                "compression": None,
                "split": split,
                "video_id": stem,
                "rel_dir": f"{split}/source/{stem}",
                "mask": None,
                "multi_face": True,
                "extra_fields": {},
            }
        )
    for video_path in target_videos:
        stem = video_path.stem
        mask = None
        if mask_dir is not None:
            mask = _first_existing_file(mask_dir / f"{stem}_mask.mp4", mask_dir / f"{stem}.mp4")
        jobs.append(
            {
                "path": video_path,
                "label": 1,
                "manipulation": "target",
                "compression": None,
                "split": split,
                "video_id": stem,
                "rel_dir": f"{split}/target/{stem}",
                "mask": mask,
                "mask_reduce": "max",
                "multi_face": True,
                "extra_fields": {},
            }
        )
    if not jobs:
        raise FileNotFoundError(f"no FFIW10K val videos found under {root}")
    return _process_jobs(
        "ffiw10k",
        jobs,
        ctx,
        ctx["output_dir"] / "manifest_ffiw10k_v3.json",
        extra_metadata={"val_split": split, "multi_face": True, "max_faces": int(ctx["max_faces"]), "mask_reduce": "max"},
    )


def run_extraction_v3(
    dataset_mode: str = "all",
    detector_name: str = "scrfd",
    model_path: Optional[Union[str, Path]] = None,
    score_threshold: float = 0.50,
    output_dir: Optional[Union[str, Path]] = None,
    compressions: Sequence[str] = ("c23", "c40"),
    frames_per_video: Optional[int] = None,
    crop_scale: Optional[float] = None,
    img_size: Optional[int] = None,
    max_faces: int = 8,
    ffpp_root: Optional[Union[str, Path]] = None,
    faceshifter_root: Optional[Union[str, Path]] = None,
    celebdf_root: Optional[Union[str, Path]] = None,
    ffiw_root: Optional[Union[str, Path]] = None,
    allow_fallback: bool = False,
    overwrite: bool = False,
    detector: Optional[Any] = None,
    retinaface_backend: str = "retinaface_pytorch",
) -> Dict[str, Any]:
    dataset_mode = str(dataset_mode).strip().lower()
    if dataset_mode not in {"ffpp", "faceshifter", "dfd", "dfd_maskguided", "celebdf", "ffiw10k", "all"}:
        raise ValueError(f"unknown dataset_mode {dataset_mode!r}; expected ffpp, faceshifter, dfd, dfd_maskguided, celebdf, ffiw10k or all")
    num_frames = int(frames_per_video) if frames_per_video else int(FRAMES_PER_VIDEO)
    scale = float(crop_scale) if crop_scale else float(CROP_SCALE)
    size = int(img_size) if img_size else int(IMG_SAVE_SIZE)
    out_dir = Path(output_dir) if output_dir else Path(get_processed_v3_root())
    out_dir.mkdir(parents=True, exist_ok=True)
    active_detector = detector
    if active_detector is None:
        active_detector = create_detector(detector_name, model_path=model_path, score_threshold=score_threshold, allow_fallback=allow_fallback, retinaface_backend=retinaface_backend)
    detector_label = str(getattr(active_detector, "name", str(detector_name).strip().lower()))
    detector_backend = getattr(active_detector, "_backend", None)
    logger.info("detector %s (backend=%s, requested=%s)", detector_label, detector_backend, detector_name)
    ctx: Dict[str, Any] = {
        "detector": active_detector,
        "detector_name": detector_label,
        "detector_backend": detector_backend,
        "detector_requested": str(detector_name),
        "num_frames": num_frames,
        "out_size": (size, size),
        "crop_scale": scale,
        "compressions": tuple(compressions) if compressions else ("c23", "c40"),
        "output_dir": out_dir,
        "overwrite": bool(overwrite),
        "max_faces": int(max_faces),
        "ffpp_root": ffpp_root,
        "faceshifter_root": faceshifter_root,
        "celebdf_root": celebdf_root,
        "ffiw_root": ffiw_root,
    }
    runners = {
        "ffpp": _run_ffpp,
        "faceshifter": _run_faceshifter,
        "dfd": _run_dfd,
        "dfd_maskguided": lambda run_ctx: _run_dfd(run_ctx, mask_guided=True),
        "celebdf": _run_celebdf,
        "ffiw10k": _run_ffiw,
    }
    names = list(runners.keys()) if dataset_mode == "all" else [dataset_mode]
    results: Dict[str, Any] = {}
    for name in names:
        try:
            results[name] = runners[name](ctx)
        except (FileNotFoundError, RuntimeError) as exc:
            if dataset_mode == "all":
                logger.warning("dataset %s skipped (%s)", name, exc)
                results[name] = None
            else:
                raise
    return results


def run_smoke_test() -> int:
    rng = np.random.default_rng(2026)
    img = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[:, 128:] = 255
    landmarks = np.asarray(ARCFACE_DST_112, dtype=np.float64) * (256.0 / 112.0)
    aligned_face, aligned_mask, affine = img_align_crop(img, landmarks, outsize=(256, 256), scale=1.3, mask=mask)
    assert aligned_face.shape == (256, 256, 3)
    assert aligned_face.dtype == np.uint8
    assert affine is not None and affine.shape == (2, 3)
    assert aligned_mask is not None and aligned_mask.shape == (256, 256)
    mask_values = set(int(value) for value in np.unique(aligned_mask))
    assert mask_values.issubset({0, 255}), f"aligned mask must be binary, got {mask_values}"
    indices = get_uniform_frame_indices(1000, 32)
    assert len(indices) == 32
    assert indices[0] == 0 and indices[-1] == 999
    assert indices == sorted(set(indices))
    assert get_uniform_frame_indices(0, 32) == []
    assert get_uniform_frame_indices(10, 32) == list(range(10))
    fake_a = ((10.0, 20.0, 50.0, 60.0), 0.80, np.zeros((5, 2), dtype=np.float32))
    fake_b = ((5.0, 5.0, 80.0, 90.0), 0.60, np.zeros((5, 2), dtype=np.float32))
    detected = [fake_a, fake_b]
    assert select_largest_face(detected) is fake_b
    assert select_largest_face([]) is None
    single = select_faces_for_frame(detected, multi_face=False)
    assert len(single) == 1 and single[0] is fake_b
    multi = select_faces_for_frame(detected, multi_face=True, max_faces=8)
    assert len(multi) == 2 and multi[0] is fake_a and multi[1] is fake_b
    assert select_faces_for_frame([], multi_face=True) == []
    print("OK")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="extractor_v3")
    parser.add_argument("--dataset_mode", default="all", choices=["ffpp", "faceshifter", "dfd", "dfd_maskguided", "celebdf", "ffiw10k", "all"])
    parser.add_argument("--detector", default="scrfd", choices=["scrfd", "yunet", "retinaface"])
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--score_threshold", type=float, default=0.50)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--compressions", nargs="+", default=["c23", "c40"])
    parser.add_argument("--frames_per_video", type=int, default=None)
    parser.add_argument("--img_size", type=int, default=None)
    parser.add_argument("--crop_scale", type=float, default=None)
    parser.add_argument("--max_faces", type=int, default=8)
    parser.add_argument("--ffpp_root", default=None)
    parser.add_argument("--faceshifter_root", default=None)
    parser.add_argument("--celebdf_root", default=None)
    parser.add_argument("--ffiw_root", default=None)
    parser.add_argument("--allow_fallback", action="store_true")
    parser.add_argument("--retinaface_backend", default="retinaface_pytorch", choices=["retinaface_pytorch", "auto"])
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--smoke_test", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = build_arg_parser().parse_args(argv)
    if args.smoke_test:
        return run_smoke_test()
    results = run_extraction_v3(
        dataset_mode=args.dataset_mode,
        detector_name=args.detector,
        model_path=args.model_path,
        score_threshold=args.score_threshold,
        output_dir=args.output_dir,
        compressions=tuple(args.compressions),
        frames_per_video=args.frames_per_video,
        img_size=args.img_size,
        crop_scale=args.crop_scale,
        max_faces=args.max_faces,
        ffpp_root=args.ffpp_root,
        faceshifter_root=args.faceshifter_root,
        celebdf_root=args.celebdf_root,
        ffiw_root=args.ffiw_root,
        allow_fallback=args.allow_fallback,
        overwrite=args.overwrite,
        retinaface_backend=args.retinaface_backend,
    )
    for dataset_name in results:
        summary = results[dataset_name]
        if summary is None:
            logger.info("dataset %s was skipped", dataset_name)
        else:
            metadata = summary.get("metadata", {})
            logger.info(
                "dataset %s done: %d entries, %d faces, %d masks, manifest at %s",
                dataset_name,
                summary.get("entry_count", 0),
                metadata.get("faces_saved", 0),
                metadata.get("masks_saved", 0),
                summary.get("manifest_path"),
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
