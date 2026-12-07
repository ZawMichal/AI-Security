"""Core domain schemas, protocols, config, and time helpers."""

from multi_ai_sec.core.config import (
    AppConfig,
    BoostBudgetConfig,
    CameraBackend,
    CameraConfig,
    DetectorConfig,
    RuntimeProfile,
    StorageConfig,
    TrackerConfig,
    load_config,
)
from multi_ai_sec.core.protocols import CameraSource, ObjectDetector, Tracker
from multi_ai_sec.core.schemas import (
    AlertEvent,
    AlertSeverity,
    BBox,
    CameraHealth,
    Detection,
    FramePacket,
    IdentityCandidate,
    IdentityMatch,
    Point2D,
    SourceKind,
    Track,
    Zone,
)
from multi_ai_sec.core.time import monotonic_ns, monotonic_s, utc_now

__all__ = [
    "AlertEvent",
    "AlertSeverity",
    "AppConfig",
    "BBox",
    "BoostBudgetConfig",
    "CameraBackend",
    "CameraConfig",
    "CameraHealth",
    "CameraSource",
    "Detection",
    "DetectorConfig",
    "FramePacket",
    "IdentityCandidate",
    "IdentityMatch",
    "ObjectDetector",
    "Point2D",
    "RuntimeProfile",
    "SourceKind",
    "StorageConfig",
    "Track",
    "Tracker",
    "TrackerConfig",
    "Zone",
    "load_config",
    "monotonic_ns",
    "monotonic_s",
    "utc_now",
]
