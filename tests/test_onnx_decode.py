"""Tests for ONNXDetector end2end and raw YOLO decoders."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from multi_ai_sec.core.schemas import FramePacket
from multi_ai_sec.core.time import monotonic_s, utc_now
from multi_ai_sec.detection.onnx_detector import ONNXDetector, decode_end2end, decode_yolo_raw


def test_decode_end2end_unletterboxes_and_filters() -> None:
    # Simulate 1280x720 frame letterboxed to 640x640:
    # scale = 640 / 1280 = 0.5, scaled h = 360, pad_x = 0, pad_y = 140
    preds = np.zeros((300, 6), dtype=np.float32)
    # Valid person box: frame pixels [100, 80, 300, 480] -> letterboxed [50, 180, 150, 380]
    preds[0] = [50.0, 180.0, 150.0, 380.0, 0.88, 0.0]
    # Below threshold -> filtered
    preds[1] = [50.0, 180.0, 150.0, 380.0, 0.20, 2.0]

    decoded = decode_end2end(
        preds,
        scale=0.5,
        pad_x=0.0,
        pad_y=140.0,
        frame_w=1280,
        frame_h=720,
        conf_threshold=0.35,
    )
    assert len(decoded) == 1
    x1, y1, x2, y2, score, cls_id = decoded[0]
    assert x1 == pytest.approx(100.0)
    assert y1 == pytest.approx(80.0)
    assert x2 == pytest.approx(300.0)
    assert y2 == pytest.approx(480.0)
    assert score == pytest.approx(0.88)
    assert cls_id == 0


def test_decode_yolo_raw_applies_nms() -> None:
    # [1, 4+2, 10] with two overlapping class-0 boxes and one distinct class-1 box
    raw = np.zeros((1, 6, 10), dtype=np.float32)
    # Anchor 0: center (100, 100), size (40, 40), class 0 score 0.9
    raw[0, :, 0] = [100.0, 100.0, 40.0, 40.0, 0.9, 0.05]
    # Anchor 1: overlapping (102, 102), size (40, 40), class 0 score 0.7 -> suppressed by NMS
    raw[0, :, 1] = [102.0, 102.0, 40.0, 40.0, 0.7, 0.05]
    # Anchor 2: center (300, 300), size (50, 50), class 1 score 0.8
    raw[0, :, 2] = [300.0, 300.0, 50.0, 50.0, 0.05, 0.8]

    decoded = decode_yolo_raw(
        raw,
        scale=1.0,
        pad_x=0.0,
        pad_y=0.0,
        frame_w=640,
        frame_h=640,
        conf_threshold=0.35,
        nms_iou_threshold=0.45,
    )
    assert len(decoded) == 2
    assert [item[5] for item in decoded] == [0, 1]


@pytest.mark.skipif(not Path("models/yolo26n.onnx").exists(), reason="yolo26n.onnx not exported")
def test_real_yolo26n_onnx_inference() -> None:
    detector = ONNXDetector("models/yolo26n.onnx", confidence_threshold=0.35)
    assert detector.output_format in ("end2end", "yolo_raw")

    zeros = FramePacket(
        camera_id="test",
        frame_index=0,
        captured_monotonic_s=monotonic_s(),
        captured_utc=utc_now(),
        width=1280,
        height=720,
        source_kind="synthetic",
        pixel_format="BGR",
        image=np.zeros((720, 1280, 3), dtype=np.uint8),
    )
    assert isinstance(detector.detect(zeros), list)

    noise = zeros.model_copy(
        update={"image": np.random.default_rng(1).integers(0, 256, (720, 1280, 3), dtype=np.uint8)}
    )
    assert isinstance(detector.detect(noise), list)
