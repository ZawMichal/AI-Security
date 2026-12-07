"""Canonical domain schemas shared across all subsystems."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from multi_ai_sec.core.time import utc_now

SourceKind = Literal["rtsp", "usb", "video_file", "synthetic"]
AlertSeverity = Literal["warning", "critical"]


class BBox(BaseModel):
    """Normalized [0, 1] xyxy bounding box."""

    model_config = ConfigDict(frozen=True)

    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_order(self) -> BBox:
        if self.x1 >= self.x2 or self.y1 >= self.y2:
            raise ValueError(
                f"Invalid BBox coordinates: expected x1 < x2 and y1 < y2, got "
                f"({self.x1}, {self.y1}, {self.x2}, {self.y2})"
            )
        return self

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    def iou(self, other: BBox) -> float:
        """Compute Intersection over Union with another normalized BBox."""
        ix1 = max(self.x1, other.x1)
        iy1 = max(self.y1, other.y1)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        union = self.area + other.area - inter
        if union <= 0.0:
            return 0.0
        return inter / union

    def to_pixels(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        """Convert normalized coordinates to integer pixel xyxy."""
        if frame_w <= 0 or frame_h <= 0:
            raise ValueError("frame_w and frame_h must be positive")
        return (
            int(round(self.x1 * frame_w)),
            int(round(self.y1 * frame_h)),
            int(round(self.x2 * frame_w)),
            int(round(self.y2 * frame_h)),
        )

    @classmethod
    def from_pixels(
        cls,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        frame_w: int,
        frame_h: int,
        clamp: bool = True,
    ) -> BBox:
        """Create normalized BBox from pixel coordinates."""
        if frame_w <= 0 or frame_h <= 0:
            raise ValueError("frame_w and frame_h must be positive")
        nx1 = x1 / frame_w
        ny1 = y1 / frame_h
        nx2 = x2 / frame_w
        ny2 = y2 / frame_h
        if clamp:
            nx1 = min(max(nx1, 0.0), 1.0)
            ny1 = min(max(ny1, 0.0), 1.0)
            nx2 = min(max(nx2, 0.0), 1.0)
            ny2 = min(max(ny2, 0.0), 1.0)
        return cls(x1=nx1, y1=ny1, x2=nx2, y2=ny2)


class Point2D(BaseModel):
    """Normalized [0, 1] 2D point."""

    model_config = ConfigDict(frozen=True)

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)


class FramePacket(BaseModel):
    """Single captured frame with monotonic and UTC timestamps."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    camera_id: str = Field(min_length=1)
    frame_index: int = Field(ge=0)
    captured_monotonic_s: float
    captured_utc: datetime
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_kind: SourceKind
    pixel_format: Literal["BGR", "RGB"] = "BGR"
    image: Any = Field(default=None, exclude=True)


class ClassCandidate(BaseModel):
    """Alternative object class score for a detection."""

    class_id: int = Field(ge=0)
    class_name: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class Detection(BaseModel):
    """Single object detection result in normalized coordinates."""

    bbox: BBox
    class_id: int = Field(ge=0)
    class_name: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    detector_name: str = Field(min_length=1)
    top_k_classes: list[ClassCandidate] = Field(default_factory=list)


class IdentityCandidate(BaseModel):
    """Candidate identity ranked by embedding similarity (never probability)."""

    person_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    similarity: float = Field(ge=-1.0, le=1.0)


class IdentityMatch(BaseModel):
    """Aggregated multi-frame identity match state for a person track."""

    status: Literal["matched", "unknown", "pending", "low_quality"]
    matched_person_id: str | None = None
    display_name: str = "Unknown"
    top_k: list[IdentityCandidate] = Field(default_factory=list)
    margin: float | None = Field(default=None, ge=0.0)
    frames_aggregated: int = Field(default=0, ge=0)
    metric: Literal["cosine_similarity"] = "cosine_similarity"
    updated_utc: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_status_match(self) -> IdentityMatch:
        if self.status != "matched" and self.matched_person_id is not None:
            raise ValueError("matched_person_id must be None when status is not 'matched'")
        if self.status == "matched" and not self.matched_person_id:
            raise ValueError("matched_person_id is required when status is 'matched'")
        return self


class Track(BaseModel):
    """Per-camera tracked object state."""

    track_id: int = Field(ge=1)
    camera_id: str = Field(min_length=1)
    bbox: BBox
    class_id: int = Field(ge=0)
    class_name: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    age_frames: int = Field(ge=1)
    hits: int = Field(ge=1)
    time_since_update: int = Field(ge=0)
    first_seen_monotonic_s: float
    last_seen_monotonic_s: float
    vx_per_s: float = 0.0
    vy_per_s: float = 0.0
    identity: IdentityMatch | None = None
    top_k_classes: list[ClassCandidate] = Field(default_factory=list)


class Zone(BaseModel):
    """Normalized [0, 1] polygon zone on a camera view."""

    zone_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    polygon: list[Point2D] = Field(min_length=3)
    severity: AlertSeverity = "warning"
    enabled: bool = True
    target_classes: list[str] = Field(default_factory=list)


class AlertEvent(BaseModel):
    """Alert generated by zone/watchlist rules; defaults to human review required."""

    alert_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    zone_id: str | None = None
    track_id: int | None = None
    severity: AlertSeverity
    rule_name: str = Field(min_length=1)
    message: str = Field(min_length=1)
    created_utc: datetime = Field(default_factory=utc_now)
    requires_human_review: bool = True
    acknowledged: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class CameraHealth(BaseModel):
    """Runtime health metrics for a camera ingest worker."""

    camera_id: str = Field(min_length=1)
    source_kind: SourceKind
    status: Literal["starting", "running", "reconnecting", "stopped", "error"]
    frames_captured: int = Field(default=0, ge=0)
    frames_dropped: int = Field(default=0, ge=0)
    reconnect_attempts: int = Field(default=0, ge=0)
    actual_fps: float = Field(default=0.0, ge=0.0)
    last_frame_age_s: float | None = Field(default=None, ge=0.0)
    last_error: str | None = None


class PolicyRule(BaseModel):
    """Global or per-camera allowlist/watchlist rule for an object class or enrolled person."""

    rule_id: str = Field(min_length=1)
    scope: str = Field(default="global", min_length=1)  # 'global' or camera_id
    entity_type: Literal["object", "person"]
    entity_id: str = Field(min_length=1)  # class name for object, person_id for person
    entity_name: str = Field(min_length=1)
    list_type: Literal["allowlist", "watchlist"]
    severity: AlertSeverity = "warning"
    enabled: bool = True
    created_utc: datetime = Field(default_factory=utc_now)


class PersonRecord(BaseModel):
    """Metadata view of an enrolled known person."""

    person_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    list_type: Literal["allowlist", "watchlist", "neutral"] = "neutral"
    consent_note: str = ""
    enrolled_at_utc: datetime
    expires_at_utc: datetime | None = None
    embedding_count: int = Field(default=0, ge=0)


class DetectionLogRecord(BaseModel):
    """Persisted detection/appearance record for spreadsheet browsing and unknown-person history."""

    event_id: str = Field(min_length=1)
    camera_id: str = Field(min_length=1)
    track_id: int = Field(ge=1)
    class_name: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    top_k_classes: list[ClassCandidate] = Field(default_factory=list)
    identity_status: str = "none"
    matched_person_id: str | None = None
    display_name: str = "Unknown"
    top_k_identities: list[IdentityCandidate] = Field(default_factory=list)
    first_seen_utc: datetime
    last_seen_utc: datetime
    duration_seconds: float = Field(default=0.0, ge=0.0)
    frame_count: int = Field(default=1, ge=1)
    has_crop: bool = False
    has_scene: bool = False
    raw_detections: list[Detection] = Field(default_factory=list)
    recording_id: str | None = None
    recording_offset_s: float = Field(default=0.0, ge=0.0)


class VerificationCandidate(BaseModel):
    """Clear face/person snapshot queued for manual operator verification or daily update."""

    candidate_id: str = Field(min_length=1)
    candidate_type: Literal["daily_update", "unknown_person"]
    group_key: str = Field(min_length=1)
    person_id: str | None = None
    display_name: str = "Unknown"
    camera_id: str = Field(min_length=1)
    event_id: str | None = None
    captured_date: str = Field(min_length=10)
    captured_utc: datetime
    quality_score: float = Field(ge=0.0, le=1.0)
    sharpness: float = Field(default=0.0, ge=0.0)
    has_face: bool = False
    face_score: float = Field(default=0.0, ge=0.0, le=1.0)
    status: Literal["pending", "approved", "dismissed"] = "pending"
    has_crop: bool = True


class RuntimeSettings(BaseModel):
    """Live operator-configurable model, threshold, overlay, identity, and compute settings."""

    detector_kind: Literal["mock", "onnx"] = "onnx"
    model_path: str | None = "models/yolo26m.onnx"
    provider_preference: Literal["auto", "cpu", "cuda", "directml", "openvino"] = "auto"
    confidence_threshold: float = Field(default=0.35, ge=0.05, le=0.95)
    min_label_confidence: float = Field(default=0.35, ge=0.05, le=0.95)
    top_k_labels: int = Field(default=1, ge=1, le=3)
    top_k_identities: int = Field(default=3, ge=1, le=3)
    identity_enabled: bool = True
    identity_similarity_threshold: float = Field(default=0.55, ge=0.1, le=0.99)
    identity_margin_threshold: float = Field(default=0.05, ge=0.0, le=0.5)
    identity_refresh_interval_frames: int = Field(default=6, ge=1, le=60)
    min_face_quality: float = Field(default=0.35, ge=0.0, le=0.95)
    daily_best_candidates_limit: int = Field(default=3, ge=1, le=10)
    min_initial_templates: int = Field(default=3, ge=1, le=10)
    max_templates_per_person: int = Field(default=12, ge=3, le=30)
    reappear_grace_seconds: float = Field(default=5.0, ge=0.0, le=60.0)
    recording_enabled: bool = True
    detached_preview: bool = True
    detection_max_fps: float = Field(default=12.0, ge=0.0, le=60.0)
    smooth_overlay_boxes: bool = True
    motion_hold_seconds: float = Field(default=4.0, ge=1.0, le=30.0)
