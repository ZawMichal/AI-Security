"""Background camera ingest worker with FPS pacing and exponential reconnect backoff."""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable

from multi_ai_sec.capture.queues import DropOldestQueue
from multi_ai_sec.core.protocols import CameraSource
from multi_ai_sec.core.schemas import CameraHealth, FramePacket, SourceKind
from multi_ai_sec.core.time import monotonic_s


class CameraIngestWorker:
    """Runs a CameraSource on a dedicated daemon thread feeding a DropOldestQueue."""

    def __init__(
        self,
        camera_id: str,
        source_kind: SourceKind,
        source: CameraSource,
        queue: DropOldestQueue[FramePacket],
        target_fps: float = 10.0,
        initial_backoff_s: float = 0.2,
        max_backoff_s: float = 5.0,
        on_frame: Callable[[FramePacket], None] | None = None,
    ) -> None:
        self.camera_id = camera_id
        self.source_kind = source_kind
        self.source = source
        self.queue = queue
        self.target_fps = target_fps
        self.initial_backoff_s = initial_backoff_s
        self.max_backoff_s = max_backoff_s
        self._on_frame = on_frame

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._status: str = "stopped"
        self._frames_captured = 0
        self._reconnect_attempts = 0
        self._last_frame_monotonic_s: float | None = None
        self._last_error: str | None = None
        self._capture_times: deque[float] = deque(maxlen=30)

    def start(self) -> None:
        """Start background ingestion thread."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._status = "starting"
            self._thread = threading.Thread(
                target=self._run,
                name=f"ingest-{self.camera_id}",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal worker to stop, wait for thread exit, and close source."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self.source.close()
        with self._lock:
            self._status = "stopped"

    def health(self) -> CameraHealth:
        """Return a snapshot of ingest worker health."""
        now = monotonic_s()
        with self._lock:
            fps = 0.0
            if len(self._capture_times) >= 2:
                span = self._capture_times[-1] - self._capture_times[0]
                if span > 0:
                    fps = (len(self._capture_times) - 1) / span
            last_age = (
                max(0.0, now - self._last_frame_monotonic_s)
                if self._last_frame_monotonic_s is not None
                else None
            )
            return CameraHealth(
                camera_id=self.camera_id,
                source_kind=self.source_kind,
                status=self._status,  # type: ignore[arg-type]
                frames_captured=self._frames_captured,
                frames_dropped=self.queue.dropped_count,
                reconnect_attempts=self._reconnect_attempts,
                actual_fps=round(fps, 2),
                last_frame_age_s=round(last_age, 4) if last_age is not None else None,
                last_error=self._last_error,
            )

    def _run(self) -> None:
        frame_interval = 1.0 / self.target_fps if self.target_fps > 0 else 0.0
        backoff = self.initial_backoff_s

        try:
            while not self._stop_event.is_set():
                loop_start = monotonic_s()
                try:
                    if not self.source.is_open():
                        self.source.open()
                        with self._lock:
                            self._status = "running"
                            self._last_error = None
                        backoff = self.initial_backoff_s

                    packet = self.source.read()
                    if self._on_frame is not None:
                        try:
                            self._on_frame(packet)
                        except Exception:  # noqa: BLE001
                            pass
                    self.queue.put(packet)

                    now = monotonic_s()
                    with self._lock:
                        self._status = "running"
                        self._frames_captured += 1
                        self._last_frame_monotonic_s = now
                        self._capture_times.append(now)
                        self._last_error = None
                    backoff = self.initial_backoff_s
                except Exception as exc:  # noqa: BLE001
                    self.source.close()
                    with self._lock:
                        self._reconnect_attempts += 1
                        self._status = "reconnecting"
                        self._last_error = str(exc)
                    if self._stop_event.wait(timeout=backoff):
                        break
                    backoff = min(self.max_backoff_s, backoff * 2.0)
                    continue

                if frame_interval > 0:
                    elapsed = monotonic_s() - loop_start
                    remaining = frame_interval - elapsed
                    if remaining > 0:
                        self._stop_event.wait(timeout=remaining)
        finally:
            self.source.close()
            with self._lock:
                self._status = "stopped"
