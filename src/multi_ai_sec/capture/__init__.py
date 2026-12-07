"""Camera sources, bounded drop-oldest queues, and background ingest workers."""

from multi_ai_sec.capture.queues import DropOldestQueue
from multi_ai_sec.capture.sources import (
    CameraSourceError,
    OpenCVCameraSource,
    SyntheticCameraSource,
    create_camera_source,
    discover_local_cameras,
    probe_local_cameras,
)
from multi_ai_sec.capture.worker import CameraIngestWorker

__all__ = [
    "CameraIngestWorker",
    "CameraSourceError",
    "DropOldestQueue",
    "OpenCVCameraSource",
    "SyntheticCameraSource",
    "create_camera_source",
    "discover_local_cameras",
    "probe_local_cameras",
]
