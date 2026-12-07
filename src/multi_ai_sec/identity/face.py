"""OpenCV YuNet face detection and composite face quality/pose scoring."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from multi_ai_sec.identity.quality import compute_sharpness


@dataclass(frozen=True)
class FaceAssessment:
    """Result of detecting and scoring a face inside a person crop."""

    has_face: bool
    face_crop: np.ndarray
    face_score: float
    sharpness: float
    quality_score: float
    source_image: np.ndarray
    yunet_row: np.ndarray | None = None


def _brightness_factor(crop: np.ndarray) -> float:
    mean_val = float(crop.mean()) if crop.size else 0.0
    if mean_val < 25.0 or mean_val > 235.0:
        return 0.35
    if mean_val < 45.0 or mean_val > 215.0:
        return 0.75
    return 1.0


def _frontal_pose_factor(row: np.ndarray) -> float:
    """Estimate head frontality [0.4..1.0] from YuNet 5-point landmarks (eyes, nose)."""
    # YuNet row: [x, y, w, h, re_x, re_y, le_x, le_y, nose_x, nose_y, rm_x, rm_y, lm_x, lm_y, score]
    if row.size < 15:
        return 0.8
    re_x, le_x, nose_x = float(row[4]), float(row[6]), float(row[8])
    eye_span = abs(le_x - re_x)
    if eye_span < 4.0:
        return 0.5
    mid_eye = (re_x + le_x) * 0.5
    yaw_ratio = abs(nose_x - mid_eye) / eye_span
    return float(max(0.4, min(1.0, 1.0 - yaw_ratio)))


class FaceAnalyzer:
    """Detects faces via OpenCV YuNet (MIT) and scores face clarity, size, and frontality."""

    def __init__(
        self,
        yunet_path: Path | str = "models/face_detection_yunet_2023mar.onnx",
        score_threshold: float = 0.65,
    ) -> None:
        self._yunet_path = Path(yunet_path)
        self._score_threshold = score_threshold
        self._lock = threading.Lock()
        self._detector: Any = None
        self._init_detector()

    def _init_detector(self) -> None:
        if not self._yunet_path.is_file():
            return
        try:
            import cv2  # type: ignore[import-not-found]

            if hasattr(cv2, "FaceDetectorYN"):
                self._detector = cv2.FaceDetectorYN.create(
                    str(self._yunet_path),
                    "",
                    (320, 320),
                    self._score_threshold,
                    0.3,
                    50,
                    cv2.dnn.DNN_BACKEND_OPENCV,
                    cv2.dnn.DNN_TARGET_CPU,
                )
        except Exception:  # noqa: BLE001
            self._detector = None

    @property
    def has_face_detector(self) -> bool:
        return self._detector is not None

    def analyze_person_crop(self, person_crop_bgr: np.ndarray) -> FaceAssessment:
        """Locate clearest face inside a person crop and compute quality score in [0, 1]."""
        h, w = int(person_crop_bgr.shape[0]), int(person_crop_bgr.shape[1])
        # Inspect upper 65% of person box for faces (avoids false positives on torsos/legs)
        upper_h = max(1, int(round(h * 0.65)))
        search_roi = np.ascontiguousarray(person_crop_bgr[:upper_h, :])
        sh, sw = int(search_roi.shape[0]), int(search_roi.shape[1])

        if self._detector is not None and sw >= 24 and sh >= 24:
            with self._lock:
                self._detector.setInputSize((sw, sh))
                _, faces = self._detector.detect(search_roi)
            if faces is not None and len(faces) > 0:
                best_row = max(faces, key=lambda r: float(r[14]) * max(1.0, float(r[2] * r[3])))
                fx, fy, fw, fh = (
                    float(best_row[0]),
                    float(best_row[1]),
                    float(best_row[2]),
                    float(best_row[3]),
                )
                f_score = min(max(float(best_row[14]), 0.0), 1.0)

                # Pad face crop by 20% for cleaner visual review in Verification UI
                pad_x = fw * 0.20
                pad_y = fh * 0.20
                x1 = max(0, int(round(fx - pad_x)))
                y1 = max(0, int(round(fy - pad_y)))
                x2 = min(sw, int(round(fx + fw + pad_x)))
                y2 = min(sh, int(round(fy + fh + pad_y)))
                face_crop = search_roi[y1:y2, x1:x2]
                if face_crop.size > 0:
                    sharp = compute_sharpness(face_crop)
                    size_factor = min(1.0, min(fw, fh) / 110.0)
                    sharp_factor = min(1.0, sharp / 140.0)
                    pose_factor = _frontal_pose_factor(best_row)
                    bright_factor = _brightness_factor(face_crop)
                    quality = (
                        0.32 * f_score
                        + 0.28 * sharp_factor
                        + 0.22 * size_factor
                        + 0.18 * pose_factor
                    ) * bright_factor
                    return FaceAssessment(
                        has_face=True,
                        face_crop=face_crop.copy(),
                        face_score=round(f_score, 4),
                        sharpness=round(sharp, 2),
                        quality_score=round(min(max(quality, 0.0), 1.0), 4),
                        source_image=search_roi,
                        yunet_row=np.asarray(best_row, dtype=np.float32),
                    )

        # Fallback when no face is detected (or YuNet absent) — scored below real faces
        head_h = max(1, int(round(h * 0.48)))
        fallback_crop = person_crop_bgr[:head_h, :].copy()
        sharp = compute_sharpness(fallback_crop)
        size_factor = min(1.0, min(w, head_h) / 120.0)
        sharp_factor = min(1.0, sharp / 140.0)
        bright_factor = _brightness_factor(fallback_crop)
        # Cap fallback quality below genuine YuNet faces when YuNet is loaded
        cap = 0.30 if self._detector is not None else 0.55
        quality = min(cap, (0.5 * sharp_factor + 0.5 * size_factor) * bright_factor * cap)
        return FaceAssessment(
            has_face=False,
            face_crop=fallback_crop,
            face_score=0.0,
            sharpness=round(sharp, 2),
            quality_score=round(min(max(quality, 0.0), 1.0), 4),
            source_image=search_roi,
            yunet_row=None,
        )
