"""ONNX Runtime object detector supporting end2end and raw YOLO outputs."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Literal

import numpy as np

from multi_ai_sec.core.schemas import BBox, ClassCandidate, Detection, FramePacket

OutputFormat = Literal["auto", "end2end", "yolo_raw"]

DEFAULT_COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


class ONNXDetectorError(RuntimeError):
    """Raised when ONNX Runtime initialization or inference fails."""


def resolve_onnx_providers(preferred: list[str]) -> list[str]:
    """Intersect preferred execution providers with available ONNX Runtime providers."""
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ONNXDetectorError(
            "onnxruntime is required for ONNXDetector. Install with `pip install -e .[onnx]`."
        ) from exc

    available = set(ort.get_available_providers())
    selected = [provider for provider in preferred if provider in available]
    if "CPUExecutionProvider" in available and "CPUExecutionProvider" not in selected:
        selected.append("CPUExecutionProvider")
    if not selected:
        selected = list(available)
    return selected


def _nms_class_aware(
    boxes: np.ndarray,
    scores: np.ndarray,
    class_ids: np.ndarray,
    iou_threshold: float,
) -> list[int]:
    """Pure-NumPy class-aware Non-Maximum Suppression returning kept indices."""
    kept: list[int] = []
    for cls_id in np.unique(class_ids):
        cls_indices = np.nonzero(class_ids == cls_id)[0]
        order = cls_indices[np.argsort(scores[cls_indices])[::-1]]
        while order.size > 0:
            best = int(order[0])
            kept.append(best)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(boxes[best, 0], boxes[rest, 0])
            yy1 = np.maximum(boxes[best, 1], boxes[rest, 1])
            xx2 = np.minimum(boxes[best, 2], boxes[rest, 2])
            yy2 = np.minimum(boxes[best, 3], boxes[rest, 3])
            inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            area_best = (boxes[best, 2] - boxes[best, 0]) * (boxes[best, 3] - boxes[best, 1])
            area_rest = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
            union = area_best + area_rest - inter
            ious = np.where(union > 0.0, inter / union, 0.0)
            order = rest[ious <= iou_threshold]
    return kept


def _parse_class_names(raw_names: str | None) -> dict[int, str]:
    if not raw_names:
        return dict(enumerate(DEFAULT_COCO_CLASSES))
    try:
        parsed = ast.literal_eval(raw_names)
    except (ValueError, SyntaxError):
        return dict(enumerate(DEFAULT_COCO_CLASSES))
    if isinstance(parsed, dict):
        return {int(k): str(v) for k, v in parsed.items()}
    if isinstance(parsed, (list, tuple)):
        return {idx: str(val) for idx, val in enumerate(parsed)}
    return dict(enumerate(DEFAULT_COCO_CLASSES))


def decode_end2end(
    preds: np.ndarray,
    scale: float,
    pad_x: float,
    pad_y: float,
    frame_w: int,
    frame_h: int,
    conf_threshold: float,
) -> list[tuple[float, float, float, float, float, int]]:
    """Decode NMS-free end-to-end detections [N, 6] = [x1, y1, x2, y2, score, class_id]."""
    arr = np.asarray(preds, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[1] < 6:
        return []

    scores = arr[:, 4]
    keep = scores >= conf_threshold
    if not np.any(keep):
        return []

    selected = arr[keep]
    results: list[tuple[float, float, float, float, float, int]] = []
    for row in selected:
        x1 = float(np.clip((row[0] - pad_x) / scale, 0.0, float(frame_w)))
        y1 = float(np.clip((row[1] - pad_y) / scale, 0.0, float(frame_h)))
        x2 = float(np.clip((row[2] - pad_x) / scale, 0.0, float(frame_w)))
        y2 = float(np.clip((row[3] - pad_y) / scale, 0.0, float(frame_h)))
        if x2 <= x1 or y2 <= y1:
            continue
        score = min(max(float(row[4]), 0.0), 1.0)
        cls_id = max(0, int(round(float(row[5]))))
        results.append((x1, y1, x2, y2, score, cls_id))
    return results


def decode_yolo_raw_topk(
    raw: np.ndarray,
    scale: float,
    pad_x: float,
    pad_y: float,
    frame_w: int,
    frame_h: int,
    conf_threshold: float,
    nms_iou_threshold: float,
    top_k: int = 3,
) -> list[tuple[float, float, float, float, float, int, list[tuple[int, float]]]]:
    """Decode raw YOLO [1, 4+C, N] or [1, N, 4+C] outputs with NMS and top-K class scores."""
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 3:
        preds = arr[0]
    elif arr.ndim == 2:
        preds = arr
    else:
        return []

    if preds.shape[0] < preds.shape[1] and preds.shape[0] <= 128:
        preds = preds.T
    if preds.shape[1] < 5:
        return []

    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    cls_scores = preds[:, 4:]
    class_ids = np.argmax(cls_scores, axis=1)
    confidences = cls_scores[np.arange(cls_scores.shape[0]), class_ids]

    keep_mask = confidences >= conf_threshold
    if not np.any(keep_mask):
        return []

    cx = cx[keep_mask]
    cy = cy[keep_mask]
    bw = bw[keep_mask]
    bh = bh[keep_mask]
    class_ids = class_ids[keep_mask]
    confidences = confidences[keep_mask]
    kept_cls_scores = cls_scores[keep_mask]

    x1 = np.clip((cx - bw * 0.5 - pad_x) / scale, 0.0, float(frame_w))
    y1 = np.clip((cy - bh * 0.5 - pad_y) / scale, 0.0, float(frame_h))
    x2 = np.clip((cx + bw * 0.5 - pad_x) / scale, 0.0, float(frame_w))
    y2 = np.clip((cy + bh * 0.5 - pad_y) / scale, 0.0, float(frame_h))
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    kept_indices = _nms_class_aware(boxes, confidences, class_ids, nms_iou_threshold)
    k = max(1, min(top_k, kept_cls_scores.shape[1]))
    results: list[tuple[float, float, float, float, float, int, list[tuple[int, float]]]] = []
    for idx in kept_indices:
        bx1, by1, bx2, by2 = boxes[idx]
        if bx2 <= bx1 or by2 <= by1:
            continue
        score = min(max(float(confidences[idx]), 0.0), 1.0)
        row_scores = kept_cls_scores[idx]
        top_idx = np.argsort(row_scores)[::-1][:k]
        top_list = [
            (int(c_id), min(max(float(row_scores[c_id]), 0.0), 1.0))
            for c_id in top_idx
            if float(row_scores[c_id]) >= 0.01
        ]
        results.append(
            (float(bx1), float(by1), float(bx2), float(by2), score, int(class_ids[idx]), top_list)
        )
    return results


def decode_yolo_raw(
    raw: np.ndarray,
    scale: float,
    pad_x: float,
    pad_y: float,
    frame_w: int,
    frame_h: int,
    conf_threshold: float,
    nms_iou_threshold: float,
) -> list[tuple[float, float, float, float, float, int]]:
    """Decode raw YOLO [1, 4+C, N] or [1, N, 4+C] outputs and apply class-aware NMS."""
    with_topk = decode_yolo_raw_topk(
        raw,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        frame_w=frame_w,
        frame_h=frame_h,
        conf_threshold=conf_threshold,
        nms_iou_threshold=nms_iou_threshold,
        top_k=1,
    )
    return [(x1, y1, x2, y2, score, cls_id) for x1, y1, x2, y2, score, cls_id, _ in with_topk]


class ONNXDetector:
    """ONNX Runtime object detector supporting end-to-end (YOLO26) and raw YOLO outputs."""

    def __init__(
        self,
        model_path: Path | str,
        providers: list[str] | None = None,
        confidence_threshold: float = 0.35,
        nms_iou_threshold: float = 0.45,
        input_size: int = 640,
        output_format: OutputFormat = "auto",
        class_allowlist: list[str] | None = None,
        class_names: dict[int, str] | tuple[str, ...] | None = None,
    ) -> None:
        self._model_path = Path(model_path)
        if not self._model_path.exists():
            raise ONNXDetectorError(f"ONNX model file not found: {self._model_path}")

        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ONNXDetectorError(
                "onnxruntime is required for ONNXDetector. Install with `pip install -e .[onnx]`."
            ) from exc

        preferred = providers or [
            "DmlExecutionProvider",
            "CUDAExecutionProvider",
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ]
        self.active_providers = resolve_onnx_providers(preferred)
        self._session = ort.InferenceSession(
            str(self._model_path),
            providers=self.active_providers,
        )
        input_meta = self._session.get_inputs()[0]
        self._input_name = input_meta.name

        # Read static H/W from model input shape if fixed ints are present
        resolved_size = input_size
        if len(input_meta.shape) == 4 and isinstance(input_meta.shape[2], int):
            if input_meta.shape[2] > 0:
                resolved_size = int(input_meta.shape[2])
        self._input_size = resolved_size

        meta_map = self._session.get_modelmeta().custom_metadata_map
        if class_names is None:
            self._class_names = _parse_class_names(meta_map.get("names"))
        elif isinstance(class_names, dict):
            self._class_names = {int(k): str(v) for k, v in class_names.items()}
        else:
            self._class_names = dict(enumerate(class_names))

        self._output_format = self._resolve_output_format(output_format, meta_map)
        self._confidence_threshold = confidence_threshold
        self._nms_iou_threshold = nms_iou_threshold
        self._top_k_labels = 3
        self._class_allowlist = set(class_allowlist) if class_allowlist else set()

    def _resolve_output_format(
        self,
        requested: OutputFormat,
        meta_map: dict[str, str],
    ) -> Literal["end2end", "yolo_raw"]:
        if requested in ("end2end", "yolo_raw"):
            return requested
        if str(meta_map.get("end2end", "")).strip().lower() == "true":
            return "end2end"
        out_shape = self._session.get_outputs()[0].shape
        if (
            len(out_shape) == 3
            and out_shape[2] == 6
            and isinstance(out_shape[1], int)
            and out_shape[1] <= 1000
        ):
            return "end2end"
        return "yolo_raw"

    @property
    def name(self) -> str:
        return f"onnx:{self._model_path.stem}"

    @property
    def output_format(self) -> Literal["end2end", "yolo_raw"]:
        return self._output_format

    @property
    def input_size(self) -> int:
        return self._input_size

    @property
    def confidence_threshold(self) -> float:
        return self._confidence_threshold

    @confidence_threshold.setter
    def confidence_threshold(self, value: float) -> None:
        self._confidence_threshold = min(max(float(value), 0.01), 0.99)

    @property
    def top_k_labels(self) -> int:
        return self._top_k_labels

    @top_k_labels.setter
    def top_k_labels(self, value: int) -> None:
        self._top_k_labels = max(1, min(int(value), 5))

    def class_names_list(self) -> list[str]:
        return [self._class_names[k] for k in sorted(self._class_names)]

    def _preprocess(
        self,
        image: np.ndarray,
        pixel_format: str,
    ) -> tuple[np.ndarray, float, float, float]:
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ONNXDetectorError(
                "opencv-python-headless is required for ONNXDetector image preprocessing."
            ) from exc

        h, w = image.shape[:2]
        scale = min(self._input_size / w, self._input_size / h)
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        if pixel_format == "BGR":
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

        pad_x = (self._input_size - new_w) * 0.5
        pad_y = (self._input_size - new_h) * 0.5
        canvas = np.full((self._input_size, self._input_size, 3), 114, dtype=np.uint8)
        top = int(round(pad_y - 0.1))
        left = int(round(pad_x - 0.1))
        canvas[top : top + new_h, left : left + new_w] = resized

        blob = canvas.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(blob), scale, float(left), float(top)

    def detect_full(
        self,
        frame: FramePacket,
        raw_floor: float = 0.05,
        max_raw: int = 60,
    ) -> tuple[list[Detection], list[Detection]]:
        """Run a single forward pass returning (active_detections, low_threshold_raw_detections)."""
        if frame.image is None or not isinstance(frame.image, np.ndarray):
            return ([], [])

        blob, scale, pad_x, pad_y = self._preprocess(frame.image, frame.pixel_format)
        outputs: list[Any] = self._session.run(None, {self._input_name: blob})
        raw = np.asarray(outputs[0], dtype=np.float32)
        if raw.ndim != 3:
            raise ONNXDetectorError(f"Unexpected ONNX detector output shape: {raw.shape}")

        effective_floor = min(raw_floor, self._confidence_threshold)
        if self._output_format == "end2end":
            decoded_e2e = decode_end2end(
                raw,
                scale=scale,
                pad_x=pad_x,
                pad_y=pad_y,
                frame_w=frame.width,
                frame_h=frame.height,
                conf_threshold=effective_floor,
            )
            decoded_full = [
                (bx1, by1, bx2, by2, score, cls_id, [(cls_id, score)])
                for bx1, by1, bx2, by2, score, cls_id in decoded_e2e
            ]
        else:
            decoded_full = decode_yolo_raw_topk(
                raw,
                scale=scale,
                pad_x=pad_x,
                pad_y=pad_y,
                frame_w=frame.width,
                frame_h=frame.height,
                conf_threshold=effective_floor,
                nms_iou_threshold=self._nms_iou_threshold,
                top_k=self._top_k_labels,
            )

        raw_detections: list[Detection] = []
        active_detections: list[Detection] = []
        for bx1, by1, bx2, by2, score, cls_id, top_pairs in decoded_full:
            cls_name = self._class_names.get(cls_id, f"class_{cls_id}")
            if self._class_allowlist and cls_name not in self._class_allowlist:
                continue
            top_k_classes = [
                ClassCandidate(
                    class_id=c_id,
                    class_name=self._class_names.get(c_id, f"class_{c_id}"),
                    confidence=c_score,
                )
                for c_id, c_score in top_pairs
            ]
            det = Detection(
                bbox=BBox.from_pixels(
                    bx1,
                    by1,
                    bx2,
                    by2,
                    frame.width,
                    frame.height,
                    clamp=True,
                ),
                class_id=cls_id,
                class_name=cls_name,
                confidence=score,
                detector_name=self.name,
                top_k_classes=top_k_classes,
            )
            raw_detections.append(det)
            if score >= self._confidence_threshold:
                active_detections.append(det)

        raw_detections.sort(key=lambda d: d.confidence, reverse=True)
        return (active_detections, raw_detections[:max_raw])

    def detect(self, frame: FramePacket) -> list[Detection]:
        active, _ = self.detect_full(frame, raw_floor=self._confidence_threshold)
        return active
