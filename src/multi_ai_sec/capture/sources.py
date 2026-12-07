"""Camera input adapters for synthetic, USB (DirectShow/MSMF/V4L2), RTSP, and video files."""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np

from multi_ai_sec.core.config import CameraBackend, CameraConfig
from multi_ai_sec.core.protocols import CameraSource
from multi_ai_sec.core.schemas import BBox, FramePacket
from multi_ai_sec.core.time import monotonic_s, utc_now


class CameraSourceError(RuntimeError):
    """Raised when opening or reading from a camera source fails."""


@dataclass
class _SyntheticTargetState:
    x: float
    y: float
    vx: float
    vy: float
    w: float
    h: float


class SyntheticCameraSource:
    """Deterministic dev-only synthetic BGR frame generator with bouncing targets."""

    def __init__(self, cfg: CameraConfig) -> None:
        self._cfg = cfg
        self._open = False
        self._frame_index = 0
        self._targets = self._init_targets(cfg)

    @staticmethod
    def _init_targets(cfg: CameraConfig) -> list[_SyntheticTargetState]:
        rng = np.random.default_rng(cfg.seed)
        targets: list[_SyntheticTargetState] = []
        w = max(24.0, cfg.width * 0.08)
        h = max(48.0, cfg.height * 0.22)
        for idx in range(cfg.synthetic_targets):
            x = float(rng.uniform(10.0, max(12.0, cfg.width - w - 10.0)))
            y = float(rng.uniform(10.0, max(12.0, cfg.height - h - 10.0)))
            speed_x = float(rng.choice([-1.0, 1.0]) * rng.uniform(4.0, 8.0))
            speed_y = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.5, 5.5))
            # Slight per-target offset to reduce initial overlap
            x = min(max(10.0, x + idx * 12.0), max(12.0, cfg.width - w - 10.0))
            targets.append(_SyntheticTargetState(x=x, y=y, vx=speed_x, vy=speed_y, w=w, h=h))
        return targets

    def open(self) -> None:
        self._open = True

    def close(self) -> None:
        self._open = False

    def is_open(self) -> bool:
        return self._open

    def _step_targets(self) -> None:
        max_x = max(1.0, self._cfg.width - 1.0)
        max_y = max(1.0, self._cfg.height - 1.0)
        for target in self._targets:
            target.x += target.vx
            target.y += target.vy
            if target.x <= 4.0:
                target.x = 4.0
                target.vx = abs(target.vx)
            elif target.x + target.w >= max_x - 4.0:
                target.x = max(4.0, max_x - 4.0 - target.w)
                target.vx = -abs(target.vx)
            if target.y <= 4.0:
                target.y = 4.0
                target.vy = abs(target.vy)
            elif target.y + target.h >= max_y - 4.0:
                target.y = max(4.0, max_y - 4.0 - target.h)
                target.vy = -abs(target.vy)

    def current_boxes(self) -> list[BBox]:
        """Return current ground-truth normalized target boxes."""
        return [
            BBox.from_pixels(
                t.x, t.y, t.x + t.w, t.y + t.h, self._cfg.width, self._cfg.height, clamp=True
            )
            for t in self._targets
        ]

    def read(self) -> FramePacket:
        if not self._open:
            raise CameraSourceError(f"Synthetic camera '{self._cfg.camera_id}' is not open")

        if self._frame_index > 0:
            self._step_targets()

        frame = np.full((self._cfg.height, self._cfg.width, 3), fill_value=24, dtype=np.uint8)
        frame[:, :, 1] = 28
        frame[:, :, 2] = 34

        for t in self._targets:
            x1 = max(0, int(round(t.x)))
            y1 = max(0, int(round(t.y)))
            x2 = min(self._cfg.width, int(round(t.x + t.w)))
            y2 = min(self._cfg.height, int(round(t.y + t.h)))
            if x2 > x1 and y2 > y1:
                # High-contrast green BGR blob for deterministic SyntheticBlobDetector detection
                frame[y1:y2, x1:x2] = (50, 235, 50)

        idx = self._frame_index
        self._frame_index += 1
        return FramePacket(
            camera_id=self._cfg.camera_id,
            frame_index=idx,
            captured_monotonic_s=monotonic_s(),
            captured_utc=utc_now(),
            width=self._cfg.width,
            height=self._cfg.height,
            source_kind="synthetic",
            pixel_format="BGR",
            image=frame,
        )


def _resolve_cv2_backend(cv2_mod: Any, backend: CameraBackend) -> int:
    if backend == "dshow":
        return int(getattr(cv2_mod, "CAP_DSHOW", cv2_mod.CAP_ANY))
    if backend == "msmf":
        return int(getattr(cv2_mod, "CAP_MSMF", cv2_mod.CAP_ANY))
    if backend == "v4l2":
        return int(getattr(cv2_mod, "CAP_V4L2", cv2_mod.CAP_ANY))
    if backend == "any":
        return int(cv2_mod.CAP_ANY)
    # backend == "auto"
    if os.name == "nt":
        return int(getattr(cv2_mod, "CAP_DSHOW", cv2_mod.CAP_ANY))
    return int(getattr(cv2_mod, "CAP_V4L2", cv2_mod.CAP_ANY))


class OpenCVCameraSource:
    """OpenCV-backed camera adapter for USB, RTSP, and video file sources."""

    def __init__(self, cfg: CameraConfig) -> None:
        self._cfg = cfg
        self._cap: Any = None
        self._frame_index = 0

    @staticmethod
    def _import_cv2() -> Any:
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise CameraSourceError(
                "opencv-python-headless is required for USB/RTSP/video_file sources. "
                "Install with `pip install -e .[vision]`."
            ) from exc
        return cv2

    def open(self) -> None:
        cv2 = self._import_cv2()
        self.close()

        if self._cfg.source_type == "usb":
            api_pref = _resolve_cv2_backend(cv2, self._cfg.backend)
            cap = cv2.VideoCapture(int(self._cfg.device_index), api_pref)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self._cfg.width))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self._cfg.height))
            cap.set(cv2.CAP_PROP_FPS, float(self._cfg.target_fps))
        elif self._cfg.source_type == "rtsp":
            cap = cv2.VideoCapture(str(self._cfg.uri))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif self._cfg.source_type == "video_file":
            cap = cv2.VideoCapture(str(self._cfg.uri))
        else:
            raise CameraSourceError(f"Unsupported OpenCV source_type: {self._cfg.source_type}")

        if not cap.isOpened():
            cap.release()
            raise CameraSourceError(f"Failed to open camera source '{self._cfg.camera_id}'")
        self._cap = cap

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def is_open(self) -> bool:
        return self._cap is not None and bool(self._cap.isOpened())

    def read(self) -> FramePacket:
        if self._cap is None:
            raise CameraSourceError(f"Camera '{self._cfg.camera_id}' is not open")

        ok, frame = self._cap.read()
        if (
            (not ok or frame is None)
            and self._cfg.source_type == "video_file"
            and self._cfg.loop_video
        ):
            cv2 = self._import_cv2()
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()

        if not ok or frame is None:
            raise CameraSourceError(f"Failed to read frame from '{self._cfg.camera_id}'")

        h, w = int(frame.shape[0]), int(frame.shape[1])
        idx = self._frame_index
        self._frame_index += 1
        return FramePacket(
            camera_id=self._cfg.camera_id,
            frame_index=idx,
            captured_monotonic_s=monotonic_s(),
            captured_utc=utc_now(),
            width=w,
            height=h,
            source_kind=self._cfg.source_type,
            pixel_format="BGR",
            image=frame,
        )


def create_camera_source(cfg: CameraConfig) -> CameraSource:
    """Instantiate the appropriate CameraSource adapter for cfg."""
    if cfg.source_type == "synthetic":
        return SyntheticCameraSource(cfg)
    return OpenCVCameraSource(cfg)


@contextmanager
def _suppress_cv2_logs(cv2_mod: Any) -> Any:
    """Temporarily lower OpenCV log level during camera probing."""
    prev_level = None
    try:
        if hasattr(cv2_mod, "getLogLevel") and hasattr(cv2_mod, "setLogLevel"):
            prev_level = cv2_mod.getLogLevel()
            silent = getattr(cv2_mod, "LOG_LEVEL_SILENT", 0)
            cv2_mod.setLogLevel(silent)
        yield
    finally:
        if prev_level is not None and hasattr(cv2_mod, "setLogLevel"):
            cv2_mod.setLogLevel(prev_level)


def probe_local_cameras(
    max_index: int = 5,
    backend: CameraBackend = "auto",
) -> list[dict[str, Any]]:
    """Probe local USB/physical camera indices 0..max_index-1 and return working devices."""
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise CameraSourceError(
            "opencv-python-headless is required to probe local cameras. "
            "Install with `pip install -e .[vision]`."
        ) from exc

    api_pref = _resolve_cv2_backend(cv2, backend)
    found: list[dict[str, Any]] = []
    with _suppress_cv2_logs(cv2):
        for idx in range(max_index):
            cap = cv2.VideoCapture(idx, api_pref)
            try:
                if not cap.isOpened():
                    continue
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                found.append(
                    {
                        "device_index": idx,
                        "name": f"Camera #{idx} ({backend})",
                        "backend": backend,
                        "width": int(frame.shape[1]),
                        "height": int(frame.shape[0]),
                        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
                    }
                )
            finally:
                cap.release()
    return found


def discover_local_cameras(
    max_index: int = 6,
    backend: CameraBackend = "auto",
) -> list[dict[str, Any]]:
    """List local cameras with OS-friendly names without opening/locking video streams."""
    try:
        import cv2  # type: ignore[import-not-found]
        from cv2_enumerate_cameras import enumerate_cameras  # type: ignore[import-not-found]
    except ImportError:
        return probe_local_cameras(max_index=max_index, backend=backend)

    backends_to_query: list[tuple[CameraBackend, int]] = []
    if os.name == "nt":
        if backend == "auto":
            backends_to_query = [
                ("dshow", int(getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY))),
                ("msmf", int(getattr(cv2, "CAP_MSMF", cv2.CAP_ANY))),
            ]
        else:
            backends_to_query = [(backend, _resolve_cv2_backend(cv2, backend))]
    else:
        resolved_label: CameraBackend = "v4l2" if backend == "auto" else backend
        backends_to_query = [(resolved_label, _resolve_cv2_backend(cv2, backend))]

    devices: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    seen_keys: set[tuple[str, int]] = set()
    try:
        for label, api_pref in backends_to_query:
            for cam in enumerate_cameras(api_pref):
                raw_idx = int(cam.index)
                dev_idx = raw_idx % 100 if raw_idx >= 100 else raw_idx
                name = str(cam.name).strip() or f"Camera #{dev_idx}"
                key = (label, dev_idx)
                if key in seen_keys:
                    continue
                # When querying both dshow & msmf in auto mode, avoid duplicate entries
                if backend == "auto" and name in seen_names:
                    continue
                seen_keys.add(key)
                seen_names.add(name)
                devices.append(
                    {
                        "device_index": dev_idx,
                        "name": name,
                        "backend": label,
                        "path": str(getattr(cam, "path", "") or ""),
                    }
                )
    except Exception:  # noqa: BLE001
        return probe_local_cameras(max_index=max_index, backend=backend)

    if not devices:
        return probe_local_cameras(max_index=max_index, backend=backend)
    return devices
