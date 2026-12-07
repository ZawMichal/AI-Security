"""Typed YAML + environment configuration with dev/prod profile separation."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from multi_ai_sec.core.schemas import SourceKind

RuntimeProfile = Literal["dev", "prod"]
CameraBackend = Literal["auto", "dshow", "msmf", "v4l2", "any"]


class CameraConfig(BaseModel):
    """Configuration for a single camera input."""

    camera_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    enabled: bool = True
    source_type: SourceKind
    uri: str | None = None
    device_index: int | None = Field(default=None, ge=0)
    backend: CameraBackend = "auto"
    target_fps: float = Field(default=10.0, gt=0.0, le=120.0)
    width: int = Field(default=640, gt=0)
    height: int = Field(default=480, gt=0)
    queue_size: int = Field(default=2, ge=1, le=64)
    loop_video: bool = True
    seed: int = 42
    synthetic_targets: int = Field(default=2, ge=0, le=16)

    @model_validator(mode="after")
    def _validate_source_fields(self) -> CameraConfig:
        if self.source_type == "usb" and self.device_index is None:
            raise ValueError(
                f"Camera '{self.camera_id}' with source_type='usb' requires device_index"
            )
        if self.source_type in ("rtsp", "video_file") and not self.uri:
            raise ValueError(
                f"Camera '{self.camera_id}' with source_type='{self.source_type}' requires uri"
            )
        return self


class DetectorConfig(BaseModel):
    """Configuration for object detection backend."""

    kind: Literal["mock", "onnx"] = "mock"
    model_path: Path | None = None
    providers: list[str] = Field(
        default_factory=lambda: [
            "DmlExecutionProvider",
            "CUDAExecutionProvider",
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ]
    )
    output_format: Literal["auto", "end2end", "yolo_raw"] = "auto"
    class_allowlist: list[str] = Field(default_factory=list)
    confidence_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    nms_iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    input_size: int = Field(default=640, gt=0)


class TrackerConfig(BaseModel):
    """Configuration for per-camera tracking."""

    iou_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    max_age_frames: int = Field(default=10, ge=1)
    min_hits: int = Field(default=2, ge=1)


class StorageConfig(BaseModel):
    """SQLite storage and retention configuration."""

    db_path: Path = Path("data/multi_ai_sec.db")
    alert_retention_days: int = Field(default=30, ge=1)
    embedding_retention_days: int = Field(default=365, ge=1)
    embedding_key_env: str = Field(default="AI_SEC_EMBEDDING_KEY", min_length=1)


class BoostBudgetConfig(BaseModel):
    """Global compute/FPS boost budget limits."""

    max_concurrent_boosted_cameras: int = Field(default=1, ge=0)
    max_boost_fps: float = Field(default=20.0, gt=0.0)
    boost_ttl_s: float = Field(default=15.0, gt=0.0)
    cooldown_s: float = Field(default=30.0, ge=0.0)


class AlertsConfig(BaseModel):
    """Zone-entry alert and cooldown configuration."""

    zone_entry_cooldown_s: float = Field(default=30.0, ge=0.0)


class ApiConfig(BaseModel):
    """FastAPI server and MJPEG preview configuration."""

    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)
    preview_jpeg_quality: int = Field(default=80, ge=10, le=95)
    preview_max_width: int = Field(default=960, ge=64)


class AppConfig(BaseModel):
    """Root application configuration."""

    profile: RuntimeProfile = "dev"
    cameras: list[CameraConfig] = Field(default_factory=list)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    boost_budget: BoostBudgetConfig = Field(default_factory=BoostBudgetConfig)
    alerts: AlertsConfig = Field(default_factory=AlertsConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)

    @model_validator(mode="after")
    def _enforce_prod_camera_separation(self) -> AppConfig:
        if self.profile == "prod":
            disallowed = [
                cam.camera_id
                for cam in self.cameras
                if cam.enabled and cam.source_type in ("synthetic", "video_file")
            ]
            if disallowed:
                raise ValueError(
                    "Production profile ('prod') forbids enabled dev/debug camera sources "
                    f"(synthetic, video_file): {', '.join(disallowed)}"
                )
        return self


def load_config(path: Path | str, env: Mapping[str, str] | None = None) -> AppConfig:
    """Load YAML config and apply supported AI_SEC_* environment overrides."""
    config_path = Path(path)
    raw_text = config_path.read_text(encoding="utf-8")
    data: dict[str, Any] = yaml.safe_load(raw_text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at top level of {config_path}")

    env_map = os.environ if env is None else env

    if profile := env_map.get("AI_SEC_PROFILE"):
        data["profile"] = profile.strip()

    if db_path := env_map.get("AI_SEC_DB_PATH"):
        storage_cfg = dict(data.get("storage") or {})
        storage_cfg["db_path"] = db_path.strip()
        data["storage"] = storage_cfg

    if detector_kind := env_map.get("AI_SEC_DETECTOR_KIND"):
        detector_cfg = dict(data.get("detector") or {})
        detector_cfg["kind"] = detector_kind.strip()
        data["detector"] = detector_cfg

    if model_path := env_map.get("AI_SEC_DETECTOR_MODEL_PATH"):
        detector_cfg = dict(data.get("detector") or {})
        detector_cfg["model_path"] = model_path.strip()
        data["detector"] = detector_cfg

    return AppConfig.model_validate(data)
