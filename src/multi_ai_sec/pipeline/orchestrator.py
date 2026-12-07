"""Per-camera async pipeline and multi-camera orchestrator with fault isolation."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np

from multi_ai_sec.capture.queues import DropOldestQueue
from multi_ai_sec.capture.recorder import RollingClipRecorder
from multi_ai_sec.capture.sources import create_camera_source
from multi_ai_sec.capture.worker import CameraIngestWorker
from multi_ai_sec.core.config import AppConfig, CameraConfig
from multi_ai_sec.core.protocols import CameraSource, ObjectDetector, Tracker
from multi_ai_sec.core.schemas import CameraHealth, Detection, FramePacket, RuntimeSettings, Track
from multi_ai_sec.core.time import monotonic_s
from multi_ai_sec.detection.hardware import providers_for_preference
from multi_ai_sec.detection.mock import SyntheticBlobDetector
from multi_ai_sec.detection.onnx_detector import (
    DEFAULT_COCO_CLASSES,
    ONNXDetector,
    ONNXDetectorError,
)
from multi_ai_sec.identity.embedder import crop_bbox
from multi_ai_sec.identity.matcher import IdentityMatcherEngine
from multi_ai_sec.tracking.iou_tracker import SimpleIOUTracker


@dataclass(frozen=True)
class CameraPipelineResult:
    """Processed output for a single frame on one camera."""

    camera_id: str
    frame_index: int
    captured_utc: datetime
    latency_ms: float
    detections: list[Detection]
    tracks: list[Track]
    width: int = 0
    height: int = 0
    preview_jpeg: bytes | None = None
    track_crops: dict[int, bytes] = field(default_factory=dict)
    raw_detections: list[Detection] = field(default_factory=list)
    recording_id: str | None = None
    recording_offset_s: float = 0.0


def _encode_crop_jpeg(crop: np.ndarray | None, max_dim: int = 240) -> bytes | None:
    if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0 or crop.ndim != 3:
        return None
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        return None
    h, w = crop.shape[:2]
    scale = min(1.0, max_dim / float(max(h, w, 1)))
    if scale < 1.0:
        crop = cv2.resize(
            crop,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return buf.tobytes() if ok else None


def _encode_preview_jpeg(
    image: Any,
    pixel_format: str,
    quality: int,
    max_width: int,
) -> bytes | None:
    if image is None or not isinstance(image, np.ndarray) or image.ndim != 3:
        return None
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        return None

    frame = image
    if pixel_format == "RGB":
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    h, w = frame.shape[:2]
    if w > max_width and w > 0:
        scale = max_width / float(w)
        new_h = max(1, int(round(h * scale)))
        frame = cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return None
    return buf.tobytes()


class CameraPipeline:
    """Owns one camera ingest worker, detector call, and per-camera tracker."""

    def __init__(
        self,
        camera_cfg: CameraConfig,
        detector: ObjectDetector,
        tracker: Tracker,
        source: CameraSource | None = None,
        on_result: Callable[[CameraPipelineResult], None] | None = None,
        on_preview: Callable[[str, int, bytes], None] | None = None,
        preview_jpeg_quality: int = 80,
        preview_max_width: int = 960,
        identity_matcher: IdentityMatcherEngine | None = None,
        identity_enabled: bool = True,
        recorder: RollingClipRecorder | None = None,
        detached_preview: bool = True,
        detection_max_fps: float = 12.0,
    ) -> None:
        self.camera_cfg = camera_cfg
        self.detector = detector
        self.tracker = tracker
        self._on_result = on_result
        self._on_preview = on_preview
        self._preview_jpeg_quality = preview_jpeg_quality
        self._preview_max_width = preview_max_width
        self._identity_matcher = identity_matcher
        self.identity_enabled = identity_enabled
        self._recorder = recorder
        self.detached_preview = detached_preview
        self.detection_max_fps = detection_max_fps
        self._last_encoded_preview: tuple[int, bytes] | None = None
        self.queue: DropOldestQueue[FramePacket] = DropOldestQueue(maxsize=camera_cfg.queue_size)
        cam_source = source if source is not None else create_camera_source(camera_cfg)
        self.worker = CameraIngestWorker(
            camera_id=camera_cfg.camera_id,
            source_kind=camera_cfg.source_type,
            source=cam_source,
            queue=self.queue,
            target_fps=camera_cfg.target_fps,
            on_frame=self._handle_captured_frame,
        )

        self._running = False
        self._task: asyncio.Task[None] | None = None
        self._processed_frames = 0
        self._error_count = 0
        self._last_error: str | None = None
        self._latencies_ms: deque[float] = deque(maxlen=256)
        self._ai_times: deque[float] = deque(maxlen=30)
        self._latest_result: CameraPipelineResult | None = None

    def _handle_captured_frame(self, packet: FramePacket) -> None:
        """Fast path on capture thread: stream 30fps preview JPEG independently of AI speed."""
        if not self.detached_preview or self._on_preview is None:
            return
        jpg = _encode_preview_jpeg(
            packet.image,
            packet.pixel_format,
            quality=self._preview_jpeg_quality,
            max_width=self._preview_max_width,
        )
        if jpg is not None:
            self._last_encoded_preview = (packet.frame_index, jpg)
            self._on_preview(self.camera_id, packet.frame_index, jpg)

    @property
    def camera_id(self) -> str:
        return self.camera_cfg.camera_id

    @property
    def processed_frames(self) -> int:
        return self._processed_frames

    @property
    def error_count(self) -> int:
        return self._error_count

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def latest_result(self) -> CameraPipelineResult | None:
        return self._latest_result

    def start(self) -> None:
        """Start the background ingest worker and async processing task."""
        if self._running:
            return
        self._running = True
        self.worker.start()
        self._task = asyncio.create_task(self._run_loop(), name=f"pipeline-{self.camera_id}")

    async def stop(self) -> None:
        """Stop async processing task and background ingest worker."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        await asyncio.to_thread(self.worker.stop)

    def _process_packet_sync(self, packet: FramePacket) -> CameraPipelineResult:
        t0 = monotonic_s()
        if isinstance(self.detector, ONNXDetector):
            detections, raw_detections = self.detector.detect_full(packet, raw_floor=0.05)
        else:
            detections = self.detector.detect(packet)
            raw_detections = list(detections)
        tracks = self.tracker.update(detections, packet.captured_monotonic_s)
        if self._identity_matcher is not None and self.identity_enabled:
            tracks = self._identity_matcher.evaluate_tracks(
                self.camera_id,
                packet.image,
                tracks,
                packet.frame_index,
            )
        latency_ms = (monotonic_s() - t0) * 1000.0
        cached = self._last_encoded_preview
        if cached is not None and cached[0] == packet.frame_index:
            preview_jpeg: bytes | None = cached[1]
        else:
            preview_jpeg = _encode_preview_jpeg(
                packet.image,
                packet.pixel_format,
                quality=self._preview_jpeg_quality,
                max_width=self._preview_max_width,
            )
        rec_id: str | None = None
        rec_offset = 0.0
        if self._recorder is not None and packet.image is not None:
            rec_fps = (
                min(self.camera_cfg.target_fps, self.detection_max_fps)
                if self.detection_max_fps > 0
                else min(self.camera_cfg.target_fps, 15.0)
            )
            rec_info = self._recorder.write_frame(
                self.camera_id,
                packet.image,
                fps=max(1.0, rec_fps),
            )
            if rec_info is not None:
                rec_id, rec_offset = rec_info

        track_crops: dict[int, bytes] = {}
        if packet.image is not None and isinstance(packet.image, np.ndarray):
            for trk in tracks:
                if trk.class_name == "person" or trk.hits <= 3:
                    # Prefer detected face crop if identity matcher found one
                    crop_arr = None
                    if trk.class_name == "person" and self._identity_matcher is not None:
                        samples = self._identity_matcher.get_best_track_samples(
                            self.camera_id, trk.track_id
                        )
                        if samples:
                            crop_arr = samples[0].crop_bgr
                    if crop_arr is None:
                        crop_arr = crop_bbox(packet.image, trk.bbox)
                    jpg = _encode_crop_jpeg(crop_arr)
                    if jpg is not None:
                        track_crops[trk.track_id] = jpg
        return CameraPipelineResult(
            camera_id=self.camera_id,
            frame_index=packet.frame_index,
            captured_utc=packet.captured_utc,
            latency_ms=latency_ms,
            detections=detections,
            tracks=tracks,
            width=packet.width,
            height=packet.height,
            preview_jpeg=preview_jpeg,
            track_crops=track_crops,
            raw_detections=raw_detections,
            recording_id=rec_id,
            recording_offset_s=rec_offset,
        )

    async def _run_loop(self) -> None:
        while self._running:
            loop_start = monotonic_s()
            packet = await asyncio.to_thread(self.queue.get, 0.1)
            if packet is None:
                continue
            try:
                result = await asyncio.to_thread(self._process_packet_sync, packet)
                self._processed_frames += 1
                self._latencies_ms.append(result.latency_ms)
                self._ai_times.append(monotonic_s())
                self._latest_result = result
                self._last_error = None
            except Exception as exc:  # noqa: BLE001
                self._error_count += 1
                self._last_error = str(exc)
                continue

            if self._on_result is not None:
                try:
                    self._on_result(result)
                except Exception as exc:  # noqa: BLE001
                    self._error_count += 1
                    self._last_error = str(exc)

            # Optional AI FPS cap so detection runs at e.g. 12fps while live video runs at 30fps
            if self.detection_max_fps > 0:
                min_interval = 1.0 / self.detection_max_fps
                remaining = min_interval - (monotonic_s() - loop_start)
                if remaining > 0.002:
                    await asyncio.sleep(remaining)

    def summary(self) -> dict[str, Any]:
        """Return camera health and latency/tracking metrics."""
        health: CameraHealth = self.worker.health()
        p50 = 0.0
        p95 = 0.0
        if self._latencies_ms:
            arr = np.asarray(self._latencies_ms, dtype=np.float64)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))

        active_tracks = len(self._latest_result.tracks) if self._latest_result is not None else 0
        latest_detections = (
            len(self._latest_result.detections) if self._latest_result is not None else 0
        )
        ai_fps = 0.0
        if len(self._ai_times) >= 2:
            span = self._ai_times[-1] - self._ai_times[0]
            if span > 0:
                ai_fps = (len(self._ai_times) - 1) / span
        return {
            "camera_id": self.camera_id,
            "source_kind": health.source_kind,
            "status": health.status,
            "frames_captured": health.frames_captured,
            "frames_dropped": health.frames_dropped,
            "reconnect_attempts": health.reconnect_attempts,
            "actual_fps": health.actual_fps,
            "ai_fps": round(ai_fps, 2),
            "processed_frames": self._processed_frames,
            "error_count": self._error_count,
            "p50_latency_ms": round(p50, 3),
            "p95_latency_ms": round(p95, 3),
            "active_tracks": active_tracks,
            "latest_detections": latest_detections,
            "last_error": self._last_error or health.last_error,
        }


def _build_default_detector(cfg: AppConfig) -> ObjectDetector:
    if cfg.detector.kind == "mock":
        return SyntheticBlobDetector()
    if cfg.detector.model_path is None:
        raise ONNXDetectorError(
            "detector.kind='onnx' requires detector.model_path to be configured"
        )
    return ONNXDetector(
        model_path=cfg.detector.model_path,
        providers=cfg.detector.providers,
        confidence_threshold=cfg.detector.confidence_threshold,
        nms_iou_threshold=cfg.detector.nms_iou_threshold,
        input_size=cfg.detector.input_size,
        output_format=cfg.detector.output_format,
        class_allowlist=cfg.detector.class_allowlist,
    )


class MultiCameraOrchestrator:
    """Manages isolated per-camera pipelines configured by AppConfig."""

    def __init__(
        self,
        config: AppConfig,
        detector_factory: Callable[[CameraConfig], ObjectDetector] | None = None,
        source_factory: Callable[[CameraConfig], CameraSource] | None = None,
        on_result: Callable[[CameraPipelineResult], None] | None = None,
        on_preview: Callable[[str, int, bytes], None] | None = None,
        identity_matcher: IdentityMatcherEngine | None = None,
        recorder: RollingClipRecorder | None = None,
        detached_preview: bool = True,
        detection_max_fps: float = 12.0,
    ) -> None:
        self.config = config
        self._detector_factory = detector_factory
        self._source_factory = source_factory
        self._on_result = on_result
        self._on_preview = on_preview
        self._identity_matcher = identity_matcher
        self._recorder = recorder
        self._identity_enabled = True
        self._detached_preview = detached_preview
        self._detection_max_fps = detection_max_fps
        self._shared_detector: ObjectDetector | None = (
            None if detector_factory is not None else _build_default_detector(config)
        )
        self._synthetic_detector = SyntheticBlobDetector()

        self.pipelines: dict[str, CameraPipeline] = {}
        for cam_cfg in config.cameras:
            if not cam_cfg.enabled:
                continue
            self.add_camera(cam_cfg, start=False)

    @property
    def detector_name(self) -> str:
        if self._shared_detector is not None:
            return self._shared_detector.name
        return self.config.detector.kind

    @property
    def detector_providers(self) -> list[str]:
        if isinstance(self._shared_detector, ONNXDetector):
            return list(self._shared_detector.active_providers)
        return []

    def available_classes(self) -> list[str]:
        """Return all class labels supported by the active detector."""
        if isinstance(self._shared_detector, ONNXDetector):
            return self._shared_detector.class_names_list()
        return list(DEFAULT_COCO_CLASSES)

    def apply_runtime_settings(self, settings: RuntimeSettings) -> None:
        """Hot-reload detector model, compute provider, confidence threshold, and identity."""
        if self._detector_factory is None:
            need_reload = False
            if settings.detector_kind == "mock":
                if not isinstance(self._shared_detector, SyntheticBlobDetector):
                    need_reload = True
            else:
                if not isinstance(self._shared_detector, ONNXDetector):
                    need_reload = True
                else:
                    cur_path = str(self._shared_detector._model_path).replace("\\", "/")
                    req_path = str(settings.model_path or "").replace("\\", "/")
                    req_providers = providers_for_preference(settings.provider_preference)
                    active_p = self._shared_detector.active_providers
                    if cur_path != req_path or (req_providers and req_providers[0] not in active_p):
                        need_reload = True

            if need_reload:
                if settings.detector_kind == "mock":
                    new_det: ObjectDetector = SyntheticBlobDetector()
                else:
                    if not settings.model_path:
                        raise ONNXDetectorError("model_path is required when detector_kind='onnx'")
                    new_det = ONNXDetector(
                        model_path=settings.model_path,
                        providers=providers_for_preference(settings.provider_preference),
                        confidence_threshold=settings.confidence_threshold,
                        nms_iou_threshold=self.config.detector.nms_iou_threshold,
                        input_size=self.config.detector.input_size,
                        output_format=self.config.detector.output_format,
                        class_allowlist=self.config.detector.class_allowlist,
                    )
                self._shared_detector = new_det
                for pipeline in self.pipelines.values():
                    if pipeline.camera_cfg.source_type != "synthetic":
                        pipeline.detector = new_det

            if isinstance(self._shared_detector, ONNXDetector):
                self._shared_detector.confidence_threshold = settings.confidence_threshold
                self._shared_detector.top_k_labels = settings.top_k_labels

        self._identity_enabled = settings.identity_enabled
        self._detached_preview = settings.detached_preview
        self._detection_max_fps = settings.detection_max_fps
        for pipeline in self.pipelines.values():
            pipeline.identity_enabled = settings.identity_enabled
            pipeline.detached_preview = settings.detached_preview
            pipeline.detection_max_fps = settings.detection_max_fps
        if self._identity_matcher is not None:
            self._identity_matcher.update_thresholds(
                similarity_threshold=settings.identity_similarity_threshold,
                margin_threshold=settings.identity_margin_threshold,
                top_k=settings.top_k_identities,
                refresh_interval_frames=settings.identity_refresh_interval_frames,
                min_face_quality=settings.min_face_quality,
                best_samples_limit=settings.daily_best_candidates_limit,
            )
        if self._recorder is not None:
            self._recorder.enabled = settings.recording_enabled

    def _detector_for(self, cam_cfg: CameraConfig) -> ObjectDetector:
        if self._detector_factory is not None:
            return self._detector_factory(cam_cfg)
        if cam_cfg.source_type == "synthetic":
            return self._synthetic_detector
        assert self._shared_detector is not None
        return self._shared_detector

    def add_camera(self, cam_cfg: CameraConfig, *, start: bool = True) -> CameraPipeline:
        """Register a camera pipeline at runtime and optionally start it."""
        if cam_cfg.camera_id in self.pipelines:
            raise ValueError(f"Camera '{cam_cfg.camera_id}' already exists")
        if self.config.profile == "prod" and cam_cfg.source_type in ("synthetic", "video_file"):
            raise ValueError(
                "Production profile ('prod') forbids dev/debug camera sources "
                f"('{cam_cfg.source_type}')"
            )

        detector = self._detector_for(cam_cfg)
        tracker = SimpleIOUTracker(
            camera_id=cam_cfg.camera_id,
            iou_threshold=self.config.tracker.iou_threshold,
            max_age_frames=self.config.tracker.max_age_frames,
            min_hits=self.config.tracker.min_hits,
        )
        source = self._source_factory(cam_cfg) if self._source_factory is not None else None
        pipeline = CameraPipeline(
            camera_cfg=cam_cfg,
            detector=detector,
            tracker=tracker,
            source=source,
            on_result=self._on_result,
            on_preview=self._on_preview,
            preview_jpeg_quality=self.config.api.preview_jpeg_quality,
            preview_max_width=self.config.api.preview_max_width,
            identity_matcher=self._identity_matcher,
            identity_enabled=self._identity_enabled,
            recorder=self._recorder,
            detached_preview=self._detached_preview,
            detection_max_fps=self._detection_max_fps,
        )
        self.pipelines[cam_cfg.camera_id] = pipeline
        if start and cam_cfg.enabled:
            pipeline.start()
        return pipeline

    async def remove_camera(self, camera_id: str) -> bool:
        """Stop and remove a camera pipeline."""
        pipeline = self.pipelines.pop(camera_id, None)
        if pipeline is None:
            return False
        await pipeline.stop()
        return True

    def start_camera(self, camera_id: str) -> bool:
        """Start an existing camera pipeline."""
        pipeline = self.pipelines.get(camera_id)
        if pipeline is None:
            return False
        pipeline.camera_cfg = pipeline.camera_cfg.model_copy(update={"enabled": True})
        pipeline.start()
        return True

    async def stop_camera(self, camera_id: str) -> bool:
        """Stop an existing camera pipeline without deleting it."""
        pipeline = self.pipelines.get(camera_id)
        if pipeline is None:
            return False
        pipeline.camera_cfg = pipeline.camera_cfg.model_copy(update={"enabled": False})
        await pipeline.stop()
        return True

    async def start(self) -> None:
        """Start all enabled camera pipelines."""
        for pipeline in self.pipelines.values():
            if pipeline.camera_cfg.enabled:
                pipeline.start()

    async def stop(self) -> None:
        """Stop all camera pipelines cleanly."""
        await asyncio.gather(*(p.stop() for p in self.pipelines.values()), return_exceptions=True)

    def summary(self) -> list[dict[str, Any]]:
        """Return per-camera metrics summaries."""
        return [pipeline.summary() for pipeline in self.pipelines.values()]
