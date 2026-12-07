"""Hardware acceleration detection, model listing, and in-app CPU/GPU benchmarking."""

from __future__ import annotations

import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from multi_ai_sec.core.schemas import FramePacket
from multi_ai_sec.core.time import monotonic_s, utc_now
from multi_ai_sec.detection.onnx_detector import ONNXDetector, ONNXDetectorError

PROVIDER_MAP: dict[str, list[str]] = {
    "auto": [
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
        "OpenVINOExecutionProvider",
        "CPUExecutionProvider",
    ],
    "cpu": ["CPUExecutionProvider"],
    "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "directml": ["DmlExecutionProvider", "CPUExecutionProvider"],
    "openvino": ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
}


def providers_for_preference(pref: str) -> list[str]:
    """Resolve user provider preference into ordered ONNX Runtime provider list."""
    return list(PROVIDER_MAP.get(pref, PROVIDER_MAP["auto"]))


def _detect_nvidia_gpu() -> dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"present": False, "name": None, "driver": None}
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            first_line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in first_line.split(",")]
            return {
                "present": True,
                "name": parts[0] if parts else "NVIDIA GPU",
                "driver": parts[1] if len(parts) > 1 else None,
            }
    except (OSError, subprocess.SubprocessError):
        pass
    return {"present": False, "name": None, "driver": None}


def probe_hardware() -> dict[str, Any]:
    """Inspect CPU, NVIDIA GPU presence, and available ONNX Runtime execution providers."""
    ort_version = None
    available_providers: list[str] = []
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]

        ort_version = ort.__version__
        available_providers = list(ort.get_available_providers())
    except ImportError:
        pass

    nvidia = _detect_nvidia_gpu()
    cuda_ready = "CUDAExecutionProvider" in available_providers
    dml_ready = "DmlExecutionProvider" in available_providers
    openvino_ready = "OpenVINOExecutionProvider" in available_providers

    if cuda_ready:
        cuda_note = "CUDAExecutionProvider is available and ready."
    elif nvidia["present"]:
        cuda_note = (
            f"NVIDIA GPU ({nvidia['name']}) detected, but onnxruntime-gpu is not installed "
            "in .venv (CPU-only onnxruntime is installed)."
        )
    else:
        cuda_note = "No NVIDIA CUDA GPU detected on this machine."

    return {
        "cpu": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "onnxruntime_version": ort_version,
        "available_providers": available_providers,
        "cuda_ready": cuda_ready,
        "directml_ready": dml_ready,
        "openvino_ready": openvino_ready,
        "nvidia_gpu": nvidia,
        "cuda_note": cuda_note,
    }


def list_available_models(models_dir: Path | str = "models") -> list[dict[str, Any]]:
    """List exported ONNX models under models/ plus the built-in mock detector."""
    root = Path(models_dir)
    models: list[dict[str, Any]] = []
    if root.is_dir():
        for path in sorted(root.glob("*.onnx")):
            size_mb = round(path.stat().st_size / (1024 * 1024), 2)
            models.append(
                {
                    "id": path.name,
                    "name": path.stem,
                    "kind": "onnx",
                    "model_path": str(path).replace("\\", "/"),
                    "size_mb": size_mb,
                }
            )
    models.append(
        {
            "id": "mock",
            "name": "Built-in Synthetic Mock Detector",
            "kind": "mock",
            "model_path": None,
            "size_mb": 0.0,
        }
    )
    return models


def benchmark_models_sync(
    model_paths: list[Path],
    provider_names: list[str] | None = None,
    iterations: int = 20,
    warmup: int = 5,
) -> list[dict[str, Any]]:
    """Run a quick in-app benchmark across models and available ONNX Runtime providers."""
    hw = probe_hardware()
    available = hw["available_providers"]
    target_providers = [
        p for p in (provider_names or available) if p in available
    ]
    if not target_providers:
        target_providers = ["CPUExecutionProvider"]

    rng = np.random.default_rng(42)
    frames = [
        FramePacket(
            camera_id="bench",
            frame_index=i,
            captured_monotonic_s=monotonic_s(),
            captured_utc=utc_now(),
            width=1280,
            height=720,
            source_kind="synthetic",
            pixel_format="BGR",
            image=rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8),
        )
        for i in range(6)
    ]

    results: list[dict[str, Any]] = []
    for path in model_paths:
        if not path.is_file():
            continue
        size_mb = round(path.stat().st_size / (1024 * 1024), 2)
        for prov in target_providers:
            try:
                det = ONNXDetector(model_path=path, providers=[prov], confidence_threshold=0.35)
                for i in range(warmup):
                    det.detect(frames[i % len(frames)])
                times_ms: list[float] = []
                for i in range(iterations):
                    t0 = time.perf_counter()
                    det.detect(frames[i % len(frames)])
                    times_ms.append((time.perf_counter() - t0) * 1000.0)
                arr = np.asarray(times_ms, dtype=np.float64)
                p50 = float(np.percentile(arr, 50))
                p95 = float(np.percentile(arr, 95))
                results.append(
                    {
                        "model": path.name,
                        "model_path": str(path).replace("\\", "/"),
                        "size_mb": size_mb,
                        "provider": prov,
                        "active_providers": det.active_providers,
                        "p50_ms": round(p50, 2),
                        "p95_ms": round(p95, 2),
                        "fps": round(1000.0 / p50, 2) if p50 > 0 else 0.0,
                        "error": None,
                    }
                )
            except (ONNXDetectorError, Exception) as exc:  # noqa: BLE001
                results.append(
                    {
                        "model": path.name,
                        "model_path": str(path).replace("\\", "/"),
                        "size_mb": size_mb,
                        "provider": prov,
                        "active_providers": [],
                        "p50_ms": 0.0,
                        "p95_ms": 0.0,
                        "fps": 0.0,
                        "error": str(exc),
                    }
                )
    return results
