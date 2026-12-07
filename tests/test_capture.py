"""Tests for DropOldestQueue, SyntheticCameraSource, and CameraIngestWorker."""

from __future__ import annotations

import time

from multi_ai_sec.capture.queues import DropOldestQueue
from multi_ai_sec.capture.sources import CameraSourceError, SyntheticCameraSource
from multi_ai_sec.capture.worker import CameraIngestWorker
from multi_ai_sec.core.config import CameraConfig
from multi_ai_sec.core.schemas import FramePacket
from multi_ai_sec.core.time import monotonic_s, utc_now


def test_drop_oldest_queue_drops_oldest_on_overflow() -> None:
    q: DropOldestQueue[int] = DropOldestQueue(maxsize=2)
    assert q.put(1) is False
    assert q.put(2) is False
    assert q.put(3) is True  # drops 1
    assert q.put(4) is True  # drops 2
    assert q.dropped_count == 2
    assert q.enqueued_count == 4
    assert q.qsize == 2
    assert q.get_nowait() == 3
    assert q.get_nowait() == 4
    assert q.get_nowait() is None


def test_synthetic_camera_source_deterministic_frames() -> None:
    cfg = CameraConfig(
        camera_id="sim-test",
        name="Sim Test",
        source_type="synthetic",
        width=320,
        height=240,
        seed=123,
        synthetic_targets=2,
    )
    src_a = SyntheticCameraSource(cfg)
    src_b = SyntheticCameraSource(cfg)
    src_a.open()
    src_b.open()
    try:
        p1_a = src_a.read()
        p1_b = src_b.read()
        p2_a = src_a.read()
        assert p1_a.image.shape == (240, 320, 3)
        assert (p1_a.image == p1_b.image).all()
        assert not (p1_a.image == p2_a.image).all()
    finally:
        src_a.close()
        src_b.close()


class _FlakySource:
    """Fake CameraSource that fails N reads then recovers."""

    def __init__(self, fail_reads: int = 2) -> None:
        self._fail_reads = fail_reads
        self._open = False
        self._calls = 0
        self._frame_idx = 0

    def open(self) -> None:
        self._open = True

    def close(self) -> None:
        self._open = False

    def is_open(self) -> bool:
        return self._open

    def read(self) -> FramePacket:
        self._calls += 1
        if self._calls <= self._fail_reads:
            raise CameraSourceError("transient disconnect")
        idx = self._frame_idx
        self._frame_idx += 1
        return FramePacket(
            camera_id="flaky-1",
            frame_index=idx,
            captured_monotonic_s=monotonic_s(),
            captured_utc=utc_now(),
            width=64,
            height=48,
            source_kind="synthetic",
        )


def test_camera_ingest_worker_reconnects_after_transient_failures() -> None:
    queue: DropOldestQueue[FramePacket] = DropOldestQueue(maxsize=4)
    source = _FlakySource(fail_reads=2)
    worker = CameraIngestWorker(
        camera_id="flaky-1",
        source_kind="synthetic",
        source=source,
        queue=queue,
        target_fps=30.0,
        initial_backoff_s=0.02,
        max_backoff_s=0.08,
    )
    worker.start()
    try:
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if worker.health().frames_captured >= 2:
                break
            time.sleep(0.02)
        health = worker.health()
        assert health.reconnect_attempts >= 2
        assert health.frames_captured >= 2
        assert health.status == "running"
    finally:
        worker.stop()
    assert worker.health().status == "stopped"
