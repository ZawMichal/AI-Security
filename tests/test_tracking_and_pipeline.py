"""Tests for SimpleIOUTracker and MultiCameraOrchestrator fault isolation."""

from __future__ import annotations

import asyncio

import pytest

from multi_ai_sec.core.config import AppConfig, CameraConfig, TrackerConfig
from multi_ai_sec.core.schemas import BBox, Detection, FramePacket
from multi_ai_sec.detection.mock import SyntheticBlobDetector
from multi_ai_sec.pipeline.orchestrator import MultiCameraOrchestrator
from multi_ai_sec.tracking.iou_tracker import SimpleIOUTracker


def _det(x1: float, y1: float, x2: float, y2: float) -> Detection:
    return Detection(
        bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
        class_id=0,
        class_name="person",
        confidence=0.9,
        detector_name="test",
    )


def test_iou_tracker_preserves_id_across_dropped_frames_and_expires_stale() -> None:
    tracker = SimpleIOUTracker(
        camera_id="cam-1",
        iou_threshold=0.3,
        max_age_frames=2,
        min_hits=2,
    )

    # Frame 1 (tentative) and Frame 2 (confirmed)
    t1 = tracker.update([_det(0.10, 0.10, 0.20, 0.30)], timestamp_s=1.0)
    assert t1 == []  # min_hits=2
    t2 = tracker.update([_det(0.12, 0.10, 0.22, 0.30)], timestamp_s=1.1)
    assert len(t2) == 1
    track_id = t2[0].track_id

    # Frame 3: dropped detection (occlusion)
    t3 = tracker.update([], timestamp_s=1.2)
    assert len(t3) == 1
    assert t3[0].track_id == track_id
    assert t3[0].time_since_update == 1

    # Frame 4: reappears near predicted location -> keeps same ID, no duplicate track
    t4 = tracker.update([_det(0.16, 0.10, 0.26, 0.30)], timestamp_s=1.3)
    assert len(t4) == 1
    assert t4[0].track_id == track_id
    assert t4[0].time_since_update == 0

    # Miss 3 frames -> expires since max_age_frames=2
    tracker.update([], timestamp_s=1.4)
    tracker.update([], timestamp_s=1.5)
    t7 = tracker.update([], timestamp_s=1.6)
    assert t7 == []


class _ExplodingDetector:
    @property
    def name(self) -> str:
        return "exploding-detector"

    def detect(self, frame: FramePacket) -> list[Detection]:
        raise RuntimeError("simulated detector crash")


@pytest.mark.asyncio
async def test_multi_camera_orchestrator_isolates_failing_camera() -> None:
    cfg = AppConfig(
        profile="dev",
        cameras=[
            CameraConfig(
                camera_id="healthy-cam",
                name="Healthy Cam",
                source_type="synthetic",
                target_fps=20.0,
                synthetic_targets=2,
            ),
            CameraConfig(
                camera_id="failing-cam",
                name="Failing Cam",
                source_type="synthetic",
                target_fps=20.0,
                synthetic_targets=1,
            ),
        ],
        tracker=TrackerConfig(iou_threshold=0.2, max_age_frames=5, min_hits=2),
    )

    def make_detector(cam_cfg: CameraConfig):
        if cam_cfg.camera_id == "failing-cam":
            return _ExplodingDetector()
        return SyntheticBlobDetector()

    orchestrator = MultiCameraOrchestrator(cfg, detector_factory=make_detector)
    await orchestrator.start()
    try:
        await asyncio.sleep(0.5)
        summaries = {item["camera_id"]: item for item in orchestrator.summary()}
    finally:
        await orchestrator.stop()

    assert summaries["healthy-cam"]["processed_frames"] >= 3
    assert summaries["healthy-cam"]["error_count"] == 0
    assert summaries["healthy-cam"]["active_tracks"] >= 1

    assert summaries["failing-cam"]["error_count"] >= 1
    assert "simulated detector crash" in (summaries["failing-cam"]["last_error"] or "")


def test_iou_tracker_estimates_normalized_velocity() -> None:
    tracker = SimpleIOUTracker(
        camera_id="cam-vel",
        iou_threshold=0.2,
        max_age_frames=3,
        min_hits=2,
    )
    tracker.update([_det(0.10, 0.20, 0.20, 0.40)], timestamp_s=1.0)
    tracks = tracker.update([_det(0.15, 0.22, 0.25, 0.42)], timestamp_s=1.1)
    assert len(tracks) == 1
    # Moved +0.05 in x and +0.02 in y over 0.1s -> vx > 0, vy > 0
    assert tracks[0].vx_per_s > 0.1
    assert tracks[0].vy_per_s > 0.05

    # Unmatched frame damps velocity rather than exploding
    prev_vx = tracks[0].vx_per_s
    damped = tracker.update([], timestamp_s=1.2)
    assert len(damped) == 1
    assert 0.0 < damped[0].vx_per_s < prev_vx


@pytest.mark.asyncio
async def test_detached_preview_streams_faster_than_ai_cap() -> None:
    cfg = AppConfig(
        profile="dev",
        cameras=[
            CameraConfig(
                camera_id="fast-vid",
                name="Fast Video",
                source_type="synthetic",
                target_fps=30.0,
                synthetic_targets=1,
            )
        ],
        tracker=TrackerConfig(iou_threshold=0.2, max_age_frames=5, min_hits=1),
    )

    preview_frames: list[int] = []
    ai_frames: list[int] = []

    def on_preview(cam_id: str, frame_index: int, jpg: bytes) -> None:
        if cam_id == "fast-vid" and len(jpg) > 100:
            preview_frames.append(frame_index)

    def on_result(res) -> None:
        if res.camera_id == "fast-vid":
            ai_frames.append(res.frame_index)

    orchestrator = MultiCameraOrchestrator(
        cfg,
        detector_factory=lambda _: SyntheticBlobDetector(),
        on_result=on_result,
        on_preview=on_preview,
        detached_preview=True,
        detection_max_fps=5.0,
    )
    await orchestrator.start()
    try:
        await asyncio.sleep(0.6)
        summary = orchestrator.summary()[0]
    finally:
        await orchestrator.stop()

    # Video preview should deliver significantly more frames than the 5 FPS AI cap
    assert len(preview_frames) > len(ai_frames)
    assert len(preview_frames) >= 10
    assert 1 <= len(ai_frames) <= 6
    assert summary["ai_fps"] >= 0.0
