"""Segmented rolling WebM (VP8) clip recorder for detection timestamp playback."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class _ActiveSegment:
    recording_id: str
    path: Path
    writer: Any
    started_monotonic: float
    frame_size: tuple[int, int]
    fps: float
    frames_written: int = 0


class RollingClipRecorder:
    """Writes bounded rolling WebM (VP8) segments per camera with rotation on demand."""

    def __init__(
        self,
        recordings_dir: Path | str = "data/recordings",
        *,
        segment_seconds: float = 30.0,
        max_width: int = 640,
        max_clips_per_camera: int = 30,
        enabled: bool = True,
    ) -> None:
        self.recordings_dir = Path(recordings_dir)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)
        self.segment_seconds = segment_seconds
        self.max_width = max_width
        self.max_clips_per_camera = max_clips_per_camera
        self.enabled = enabled
        self._lock = threading.Lock()
        self._active: dict[str, _ActiveSegment] = {}
        self._index: dict[str, Path] = {}
        self._scan_existing()

    def _scan_existing(self) -> None:
        for webm in self.recordings_dir.rglob("*.webm"):
            self._index[webm.stem] = webm

    def _close_segment_unlocked(self, camera_id: str) -> None:
        seg = self._active.pop(camera_id, None)
        if seg is not None:
            try:
                seg.writer.release()
            except Exception:  # noqa: BLE001
                pass

    def _prune_camera_unlocked(self, camera_id: str) -> None:
        cam_dir = self.recordings_dir / camera_id
        if not cam_dir.is_dir():
            return
        files = sorted(cam_dir.glob("*.webm"), key=lambda p: p.stat().st_mtime)
        active_path = self._active[camera_id].path if camera_id in self._active else None
        while len(files) > self.max_clips_per_camera:
            oldest = files.pop(0)
            if active_path is not None and oldest == active_path:
                continue
            self._index.pop(oldest.stem, None)
            try:
                oldest.unlink(missing_ok=True)
            except OSError:
                pass

    def write_frame(
        self,
        camera_id: str,
        frame_bgr: np.ndarray | None,
        fps: float = 10.0,
    ) -> tuple[str, float] | None:
        """Append frame to camera's active WebM segment and return (recording_id, offset_s)."""
        if not self.enabled or frame_bgr is None or not isinstance(frame_bgr, np.ndarray):
            return None
        if frame_bgr.ndim != 3:
            return None
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError:
            return None

        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
        if w > self.max_width and w > 0:
            scale = self.max_width / float(w)
            new_w = self.max_width
            new_h = max(2, int(round(h * scale)) & ~1)
            out_frame = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            new_w = max(2, w & ~1)
            new_h = max(2, h & ~1)
            out_frame = (
                cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
                if (new_w != w or new_h != h)
                else frame_bgr
            )

        now = time.monotonic()
        safe_fps = max(1.0, min(float(fps or 10.0), 30.0))

        with self._lock:
            seg = self._active.get(camera_id)
            need_new = (
                seg is None
                or seg.frame_size != (new_w, new_h)
                or (now - seg.started_monotonic) >= self.segment_seconds
            )
            if need_new:
                self._close_segment_unlocked(camera_id)
                cam_dir = self.recordings_dir / camera_id
                cam_dir.mkdir(parents=True, exist_ok=True)
                rec_id = f"{camera_id}_{int(time.time())}_{uuid.uuid4().hex[:6]}"
                out_path = cam_dir / f"{rec_id}.webm"
                fourcc = cv2.VideoWriter_fourcc(*"VP80")
                writer = cv2.VideoWriter(str(out_path), fourcc, safe_fps, (new_w, new_h))
                if not writer.isOpened():
                    writer.release()
                    return None
                seg = _ActiveSegment(
                    recording_id=rec_id,
                    path=out_path,
                    writer=writer,
                    started_monotonic=now,
                    frame_size=(new_w, new_h),
                    fps=safe_fps,
                )
                self._active[camera_id] = seg
                self._index[rec_id] = out_path
                self._prune_camera_unlocked(camera_id)

            assert seg is not None
            seg.writer.write(out_frame)
            offset_s = seg.frames_written / seg.fps
            seg.frames_written += 1
            return (seg.recording_id, round(offset_s, 2))

    def get_recording_path(self, recording_id: str) -> Path | None:
        """Return path to recording_id, finalizing it first if it is currently being written."""
        with self._lock:
            for cam_id, seg in list(self._active.items()):
                if seg.recording_id == recording_id:
                    self._close_segment_unlocked(cam_id)
                    break
            path = self._index.get(recording_id)
            if path is None:
                for webm in self.recordings_dir.rglob(f"{recording_id}.webm"):
                    path = webm
                    self._index[recording_id] = webm
                    break
            if path is not None and path.is_file():
                return path
            return None

    def close_all(self) -> None:
        """Finalize and release all open video writers cleanly."""
        with self._lock:
            for cam_id in list(self._active.keys()):
                self._close_segment_unlocked(cam_id)
