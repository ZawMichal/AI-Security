"""Thread-safe latest JPEG frame store for snapshot and MJPEG endpoints."""

from __future__ import annotations

import threading


class PreviewStore:
    """Holds the most recent JPEG preview bytes and frame index per camera."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frames: dict[str, tuple[int, bytes]] = {}

    def update(self, camera_id: str, frame_index: int, jpeg: bytes) -> None:
        """Store latest JPEG bytes for camera_id."""
        with self._lock:
            self._frames[camera_id] = (frame_index, jpeg)

    def latest(self, camera_id: str) -> tuple[int, bytes] | None:
        """Return (frame_index, jpeg_bytes) for camera_id, or None if no frame yet."""
        with self._lock:
            return self._frames.get(camera_id)

    def remove(self, camera_id: str) -> None:
        """Remove cached preview frame for a deleted camera."""
        with self._lock:
            self._frames.pop(camera_id, None)
