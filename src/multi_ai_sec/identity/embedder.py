"""Face/appearance embedders (OpenCV SFace Apache-2.0, custom ONNX, and appearance fallback)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from multi_ai_sec.core.schemas import BBox


class CropEmbedder(Protocol):
    """Protocol for extracting L2-normalized embedding vectors from person/face crops."""

    @property
    def model_name(self) -> str:
        ...

    def embed(
        self,
        crop_bgr: np.ndarray,
        *,
        source_image: np.ndarray | None = None,
        yunet_row: np.ndarray | None = None,
    ) -> np.ndarray:
        ...


def crop_bbox(image: np.ndarray, bbox: BBox) -> np.ndarray | None:
    """Extract pixel crop for a normalized BBox from an image array."""
    if image is None or not isinstance(image, np.ndarray) or image.ndim != 3:
        return None
    h, w = int(image.shape[0]), int(image.shape[1])
    x1, y1, x2, y2 = bbox.to_pixels(w, h)
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(x1 + 1, min(x2, w))
    y2 = max(y1 + 1, min(y2, h))
    crop = image[y1:y2, x1:x2]
    return crop if crop.size > 0 else None


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return arr / norm


class AppearanceEmbedder:
    """Zero-extra-weight 128-d L2-normalized upper-body/face color + gradient descriptor."""

    @property
    def model_name(self) -> str:
        return "appearance-v1"

    def embed(
        self,
        crop_bgr: np.ndarray,
        *,
        source_image: np.ndarray | None = None,
        yunet_row: np.ndarray | None = None,
    ) -> np.ndarray:
        del source_image, yunet_row
        try:
            import cv2  # type: ignore[import-not-found]

            resized = cv2.resize(crop_bgr, (64, 96), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
        except ImportError:
            h, w = crop_bgr.shape[:2]
            ys = np.linspace(0, max(0, h - 1), 96).astype(int)
            xs = np.linspace(0, max(0, w - 1), 64).astype(int)
            resized = crop_bgr[np.ix_(ys, xs)]
            hsv = resized
            gray = resized.mean(axis=2).astype(np.float32)

        split = 38
        feats: list[np.ndarray] = []
        for region in (hsv[:split], hsv[split:]):
            h_hist, _ = np.histogram(region[:, :, 0], bins=16, range=(0, 256))
            s_hist, _ = np.histogram(region[:, :, 1], bins=12, range=(0, 256))
            v_hist, _ = np.histogram(region[:, :, 2], bins=12, range=(0, 256))
            feats.extend(
                [
                    h_hist.astype(np.float32),
                    s_hist.astype(np.float32),
                    v_hist.astype(np.float32),
                ]
            )

        gx = np.diff(gray, axis=1, append=gray[:, -1:])
        gy = np.diff(gray, axis=0, append=gray[-1:, :])
        mag = np.hypot(gx, gy)
        ang = (np.arctan2(gy, gx) + np.pi) / (2.0 * np.pi)
        for r in range(3):
            for c in range(2):
                cell_ang = ang[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32]
                cell_mag = mag[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32]
                g_hist, _ = np.histogram(cell_ang, bins=8, range=(0.0, 1.0), weights=cell_mag)
                feats.append(g_hist.astype(np.float32))

        vec = np.concatenate(feats).astype(np.float32)
        return _l2_normalize(vec)


class SFaceEmbedder:
    """OpenCV SFace (Apache-2.0) landmark-aligned 128-d face recognition embedder."""

    def __init__(self, model_path: Path | str) -> None:
        import cv2  # type: ignore[import-not-found]

        self._path = Path(model_path)
        self._lock = threading.Lock()
        self._rec: Any = cv2.FaceRecognizerSF.create(
            str(self._path),
            "",
            cv2.dnn.DNN_BACKEND_OPENCV,
            cv2.dnn.DNN_TARGET_CPU,
        )

    @property
    def model_name(self) -> str:
        return "sface-2021dec"

    def embed(
        self,
        crop_bgr: np.ndarray,
        *,
        source_image: np.ndarray | None = None,
        yunet_row: np.ndarray | None = None,
    ) -> np.ndarray:
        import cv2  # type: ignore[import-not-found]

        with self._lock:
            if source_image is not None and yunet_row is not None:
                aligned = self._rec.alignCrop(source_image, yunet_row)
            else:
                aligned = cv2.resize(crop_bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
            feat = self._rec.feature(aligned)
        return _l2_normalize(np.asarray(feat, dtype=np.float32))


class ONNXFaceEmbedder:
    """Optional custom ONNX face recognition embedder (112x112 RGB [-1, 1] input)."""

    def __init__(self, model_path: Path | str, providers: list[str] | None = None) -> None:
        import onnxruntime as ort  # type: ignore[import-not-found]

        self._path = Path(model_path)
        self._session = ort.InferenceSession(
            str(self._path),
            providers=providers or ["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name

    @property
    def model_name(self) -> str:
        return f"onnx-face:{self._path.stem}"

    def embed(
        self,
        crop_bgr: np.ndarray,
        *,
        source_image: np.ndarray | None = None,
        yunet_row: np.ndarray | None = None,
    ) -> np.ndarray:
        del source_image, yunet_row
        import cv2  # type: ignore[import-not-found]

        resized = cv2.resize(crop_bgr, (112, 112), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = ((rgb - 127.5) / 128.0).transpose(2, 0, 1)[None, ...]
        out = self._session.run(None, {self._input_name: np.ascontiguousarray(blob)})[0]
        return _l2_normalize(np.asarray(out, dtype=np.float32))


def create_default_embedder(models_dir: Path | str = "models") -> CropEmbedder:
    """Prefer OpenCV SFace -> custom ONNX face model -> AppearanceEmbedder fallback."""
    sface = Path(models_dir) / "face_recognition_sface_2021dec.onnx"
    if sface.is_file():
        try:
            return SFaceEmbedder(sface)
        except Exception:  # noqa: BLE001
            pass
    face_model = Path(models_dir) / "face_embedder.onnx"
    if face_model.is_file():
        try:
            return ONNXFaceEmbedder(face_model)
        except Exception:  # noqa: BLE001
            pass
    return AppearanceEmbedder()
