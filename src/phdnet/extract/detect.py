"""Face detectors: RetinaFace (retinaface_pytorch), SCRFD and YuNet.

Ports of the corresponding classes in the reference extractor. Unlike the reference there is no
backend fallback chain: a detector that cannot be built raises.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple, Protocol

import cv2
import numpy as np

from phdnet.extract.config import ExtractConfig
from phdnet.paths import ProjectPaths
from phdnet.registry import Registry


class FaceDetection(NamedTuple):
    bbox_xywh: tuple[float, float, float, float]
    score: float
    kps: np.ndarray | None  # (5, 2) float32 or None


class Detector(Protocol):
    name: str
    backend: str
    score_threshold: float

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]: ...


DETECTORS: Registry[type] = Registry("detector")

SCRFD_MODEL = "scrfd_10g_bnkps.onnx"
YUNET_MODEL = "face_detection_yunet_2023mar.onnx"


def _nms(dets: np.ndarray, iou_threshold: float) -> list[int]:
    if dets.shape[0] == 0:
        return []
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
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
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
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
        preds.append(points[:, i % 2] + distance[:, i])
        preds.append(points[:, i % 2 + 1] + distance[:, i + 1])
    return np.stack(preds, axis=-1)


def _model_file(paths: ProjectPaths, file_name: str) -> Path:
    path = paths.project / "models" / file_name
    if not path.is_file():
        raise FileNotFoundError(f"detector model not found: {path}")
    return path


@DETECTORS.register("scrfd")
class ScrfdDetector:
    name = "scrfd"
    backend = "onnxruntime"

    def __init__(
        self,
        model_path: Path,
        score_threshold: float = 0.50,
        nms_threshold: float = 0.40,
        input_size: tuple[int, int] = (640, 640),
    ) -> None:
        import onnxruntime as ort

        if not Path(model_path).is_file():
            raise FileNotFoundError(f"SCRFD model not found: {model_path}")
        self.model_path = Path(model_path)
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self.fmc = 3
        self._feat_stride_fpn = [8, 16, 32]
        self._num_anchors = 2
        self._center_cache: dict[tuple[int, int, int, int], np.ndarray] = {}
        options = ort.SessionOptions()
        options.log_severity_level = 3
        available = ort.get_available_providers()
        self.providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in available else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), sess_options=options, providers=self.providers)
        self._input_name = self.session.get_inputs()[0].name
        num_outputs = len(self.session.get_outputs())
        if num_outputs not in (6, 9):
            raise RuntimeError(f"unexpected SCRFD onnx output count {num_outputs} in {self.model_path}")
        self.use_kps = num_outputs == 9

    @classmethod
    def from_config(cls, config: ExtractConfig, paths: ProjectPaths) -> ScrfdDetector:
        return cls(_model_file(paths, SCRFD_MODEL), score_threshold=config.score_threshold)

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

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        frame_h, frame_w = frame_bgr.shape[:2]
        target_w, target_h = self.input_size
        blob = cv2.dnn.blobFromImage(frame_bgr, 1.0 / 128.0, (target_w, target_h), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.session.run(None, {self._input_name: blob})
        scores_list: list[np.ndarray] = []
        boxes_list: list[np.ndarray] = []
        kpss_list: list[np.ndarray] = []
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
                raise RuntimeError(
                    f"SCRFD onnx layout mismatch in {self.model_path}: {scores_flat.shape[0]} predictions "
                    f"vs {anchor_centers.shape[0]} anchors at stride {stride}"
                )
            pos_inds = np.where(scores_flat[:, 0] >= self.score_threshold)[0]
            if pos_inds.size == 0:
                continue
            boxes = _distance2bbox(anchor_centers, bbox_flat)
            scores_list.append(scores_flat[pos_inds])
            boxes_list.append(boxes[pos_inds])
            if kps_preds is not None:
                kps_flat = kps_preds.reshape(-1, 10)
                if kps_flat.shape[0] != anchor_centers.shape[0]:
                    raise RuntimeError(
                        f"SCRFD onnx layout mismatch in {self.model_path}: kps rows {kps_flat.shape[0]} "
                        f"vs anchors {anchor_centers.shape[0]}"
                    )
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
        results: list[FaceDetection] = []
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
            if kpss is not None:
                kps = np.empty((5, 2), dtype=np.float32)
                kps[:, 0] = np.clip(kpss[row, :, 0] * scale_x, 0.0, frame_w - 1.0)
                kps[:, 1] = np.clip(kpss[row, :, 1] * scale_y, 0.0, frame_h - 1.0)
            results.append(FaceDetection((x1, y1, width, height), float(dets[row, 4]), kps))
        return results


@DETECTORS.register("yunet")
class YunetDetector:
    name = "yunet"
    backend = "opencv_dnn"

    def __init__(
        self,
        model_path: Path,
        score_threshold: float = 0.50,
        nms_threshold: float = 0.30,
        top_k: int = 5000,
    ) -> None:
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"YuNet model not found: {model_path}")
        self.model_path = Path(model_path)
        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.top_k = int(top_k)
        self._detector = cv2.FaceDetectorYN.create(
            str(self.model_path), "", (320, 320), self.score_threshold, self.nms_threshold, self.top_k
        )
        self._input_size = (320, 320)

    @classmethod
    def from_config(cls, config: ExtractConfig, paths: ProjectPaths) -> YunetDetector:
        return cls(_model_file(paths, YUNET_MODEL), score_threshold=config.score_threshold)

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        frame_h, frame_w = frame_bgr.shape[:2]
        if self._input_size != (frame_w, frame_h):
            self._detector.setInputSize((frame_w, frame_h))
            self._input_size = (frame_w, frame_h)
        _, faces = self._detector.detect(frame_bgr)
        if faces is None or len(faces) == 0:
            return []
        results: list[FaceDetection] = []
        for face in faces:
            x, y, width, height = float(face[0]), float(face[1]), float(face[2]), float(face[3])
            score = float(face[-1])
            if width <= 2.0 or height <= 2.0:
                continue
            if score < self.score_threshold:
                continue
            kps = None
            if len(face) >= 15:
                kps = np.array(
                    [[face[4], face[5]], [face[6], face[7]], [face[8], face[9]], [face[10], face[11]], [face[12], face[13]]],
                    dtype=np.float32,
                )
            results.append(FaceDetection((x, y, width, height), score, kps))
        return results


@DETECTORS.register("retinaface")
class RetinaFaceDetector:
    """ResNet50 RetinaFace from the ``retinaface_pytorch`` package (weights from the torch cache)."""

    name = "retinaface"
    backend = "retinaface_pytorch"
    weights_name = "resnet50_2020-07-20"

    def __init__(
        self,
        score_threshold: float = 0.50,
        nms_threshold: float = 0.40,
        input_size: tuple[int, int] = (640, 640),
    ) -> None:
        import torch
        from retinaface.pre_trained_models import get_model

        self.score_threshold = float(score_threshold)
        self.nms_threshold = float(nms_threshold)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = get_model(self.weights_name, max_size=max(self.input_size), device=device)
        self._model.eval()

    @classmethod
    def from_config(cls, config: ExtractConfig, paths: ProjectPaths) -> RetinaFaceDetector:
        # config.retinaface_backend is validated to be "retinaface_pytorch" by the schema
        return cls(score_threshold=config.score_threshold)

    def detect(self, frame_bgr: np.ndarray) -> list[FaceDetection]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        response = self._model.predict_jsons(rgb, confidence_threshold=self.score_threshold, nms_threshold=self.nms_threshold)
        results: list[FaceDetection] = []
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
            results.append(FaceDetection((x1, y1, width, height), score, kps))
        return results


def build_detector(config: ExtractConfig, paths: ProjectPaths) -> Detector:
    return DETECTORS.get(config.detector).from_config(config, paths)
