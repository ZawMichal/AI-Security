"""Reproducible CPU/GPU latency and detection benchmark for ONNXDetector."""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from multi_ai_sec.capture.sources import OpenCVCameraSource
from multi_ai_sec.core.config import CameraConfig, DetectorConfig
from multi_ai_sec.core.schemas import FramePacket
from multi_ai_sec.core.time import monotonic_s, utc_now
from multi_ai_sec.detection.onnx_detector import ONNXDetector


def _collect_usb_frames(device_index: int, count: int = 20) -> list[FramePacket]:
    cfg = CameraConfig(
        camera_id=f"bench-usb-{device_index}",
        name="Benchmark USB",
        source_type="usb",
        device_index=device_index,
        backend="dshow",
        width=1280,
        height=720,
        target_fps=30.0,
    )
    src = OpenCVCameraSource(cfg)
    frames: list[FramePacket] = []
    src.open()
    try:
        for _ in range(count):
            frames.append(src.read())
    finally:
        src.close()
    return frames


def _generate_synthetic_frames(
    count: int = 20,
    width: int = 1280,
    height: int = 720,
) -> list[FramePacket]:
    rng = np.random.default_rng(42)
    frames: list[FramePacket] = []
    for idx in range(count):
        img = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
        frames.append(
            FramePacket(
                camera_id="bench-synthetic",
                frame_index=idx,
                captured_monotonic_s=monotonic_s(),
                captured_utc=utc_now(),
                width=width,
                height=height,
                source_kind="synthetic",
                pixel_format="BGR",
                image=img,
            )
        )
    return frames


def benchmark_model(
    model_path: Path,
    frames: list[FramePacket],
    iterations: int,
    warmup: int,
) -> dict[str, Any]:
    defaults = DetectorConfig()
    detector = ONNXDetector(
        model_path=model_path,
        providers=defaults.providers,
        confidence_threshold=defaults.confidence_threshold,
        nms_iou_threshold=defaults.nms_iou_threshold,
        input_size=defaults.input_size,
        output_format="auto",
    )

    for i in range(warmup):
        detector.detect(frames[i % len(frames)])

    latencies_ms: list[float] = []
    det_counts: list[int] = []
    for i in range(iterations):
        frame = frames[i % len(frames)]
        t0 = time.perf_counter()
        dets = detector.detect(frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        det_counts.append(len(dets))

    arr = np.asarray(latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    fps = 1000.0 / p50 if p50 > 0 else 0.0
    size_mb = model_path.stat().st_size / (1024 * 1024)

    return {
        "model": model_path.name,
        "model_path": str(model_path),
        "size_mb": round(size_mb, 2),
        "input_size": detector.input_size,
        "output_format": detector.output_format,
        "active_providers": detector.active_providers,
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "fps_from_p50": round(fps, 2),
        "mean_detections": round(float(np.mean(det_counts)), 2),
    }


def main() -> int:
    import onnxruntime as ort

    parser = argparse.ArgumentParser(description="Benchmark ONNX YOLO26 models")
    parser.add_argument(
        "--models",
        nargs="+",
        type=Path,
        default=[
            Path("models/yolo26n.onnx"),
            Path("models/yolo26s.onnx"),
            Path("models/yolo26m.onnx"),
        ],
    )
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--source", choices=["usb", "synthetic"], default="usb")
    parser.add_argument("--device-index", type=int, default=1)
    args = parser.parse_args()

    actual_source = args.source
    if args.source == "usb":
        try:
            frames = _collect_usb_frames(args.device_index, count=20)
        except Exception as exc:  # noqa: BLE001
            print(
                f"USB camera index {args.device_index} unavailable ({exc}); "
                "falling back to synthetic."
            )
            actual_source = "synthetic"
            frames = _generate_synthetic_frames(count=20)
    else:
        frames = _generate_synthetic_frames(count=20)

    results = [
        benchmark_model(path, frames, iterations=args.iterations, warmup=args.warmup)
        for path in args.models
    ]

    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_dir = Path("benchmarks/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "cpu": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "onnxruntime_version": ort.__version__,
        "frame_source": actual_source,
        "frame_resolution": f"{frames[0].width}x{frames[0].height}",
        "iterations": args.iterations,
        "warmup": args.warmup,
        "results": results,
    }
    out_file = out_dir / f"detector_{ts}.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\nBenchmark ({actual_source} {frames[0].width}x{frames[0].height}, "
        f"ort {ort.__version__}):"
    )
    print(
        f"{'Model':<16} {'Size(MB)':>8} {'p50(ms)':>8} {'p95(ms)':>8} "
        f"{'FPS':>7} {'MeanDet':>8} Providers"
    )
    for r in results:
        print(
            f"{r['model']:<16} {r['size_mb']:>8.2f} {r['p50_ms']:>8.2f} "
            f"{r['p95_ms']:>8.2f} {r['fps_from_p50']:>7.2f} {r['mean_detections']:>8.2f} "
            f"{','.join(r['active_providers'])}"
        )
    print(f"\nSaved benchmark report to {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
