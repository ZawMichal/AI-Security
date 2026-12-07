"""Tests for core schemas, protocols, and YAML/env configuration."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from multi_ai_sec.core.config import load_config
from multi_ai_sec.core.schemas import BBox, IdentityCandidate, IdentityMatch


def test_bbox_validation_iou_and_pixel_conversion() -> None:
    box_a = BBox(x1=0.1, y1=0.2, x2=0.5, y2=0.6)
    box_b = BBox(x1=0.3, y1=0.4, x2=0.7, y2=0.8)
    assert box_a.width == pytest.approx(0.4)
    assert box_a.height == pytest.approx(0.4)
    assert box_a.center == pytest.approx((0.3, 0.4))
    # Intersection is 0.2 x 0.2 = 0.04; Union = 0.16 + 0.16 - 0.04 = 0.28
    assert box_a.iou(box_b) == pytest.approx(0.04 / 0.28)
    assert box_a.to_pixels(1000, 500) == (100, 100, 500, 300)

    from_px = BBox.from_pixels(-10, 50, 500, 300, frame_w=1000, frame_h=500, clamp=True)
    assert from_px == BBox(x1=0.0, y1=0.1, x2=0.5, y2=0.6)

    with pytest.raises(ValidationError):
        BBox(x1=0.5, y1=0.2, x2=0.5, y2=0.6)


def test_identity_match_enforces_unknown_and_similarity_metric() -> None:
    unknown = IdentityMatch(
        status="unknown",
        top_k=[IdentityCandidate(person_id="p1", display_name="Alice", similarity=0.42)],
        margin=0.05,
        frames_aggregated=3,
    )
    assert unknown.metric == "cosine_similarity"
    assert unknown.matched_person_id is None

    with pytest.raises(ValidationError):
        IdentityMatch(status="unknown", matched_person_id="p1")

    with pytest.raises(ValidationError):
        IdentityMatch(status="matched", matched_person_id=None)


def test_load_config_yaml_and_env_overrides(tmp_path: Path) -> None:
    cfg_file = tmp_path / "dev.yaml"
    cfg_file.write_text(
        """
profile: dev
cameras:
  - camera_id: cam-1
    name: Synthetic 1
    enabled: true
    source_type: synthetic
""",
        encoding="utf-8",
    )
    cfg = load_config(
        cfg_file,
        env={
            "AI_SEC_DB_PATH": str(tmp_path / "custom.db"),
            "AI_SEC_DETECTOR_KIND": "onnx",
        },
    )
    assert cfg.profile == "dev"
    assert cfg.storage.db_path == tmp_path / "custom.db"
    assert cfg.detector.kind == "onnx"


def test_prod_profile_rejects_synthetic_and_video_file_cameras(tmp_path: Path) -> None:
    synth_cfg = tmp_path / "prod_synth.yaml"
    synth_cfg.write_text(
        """
profile: prod
cameras:
  - camera_id: sim-1
    name: Bad Synthetic
    enabled: true
    source_type: synthetic
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="Production profile"):
        load_config(synth_cfg)

    file_cfg = tmp_path / "prod_file.yaml"
    file_cfg.write_text(
        """
profile: prod
cameras:
  - camera_id: vid-1
    name: Bad File
    enabled: true
    source_type: video_file
    uri: sample.mp4
""",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="Production profile"):
        load_config(file_cfg)
