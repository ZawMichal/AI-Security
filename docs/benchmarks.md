# Detector Benchmarks

- **Date (UTC):** 2026-12-07T18:54:47Z
- **CPU / Platform:** AMD Ryzen 9 9900X 12-Core Processor (`AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD`), `Windows-11-10.0.26300-SP0`
- **Inference Engine:** `onnxruntime` `1.32.0` (`CPUExecutionProvider`)
- **Frame Source & Resolution:** `synthetic` `1280x720` (USB camera index 1 unavailable from sandbox during benchmark run; 10 warmup + 60 timed iterations, letterboxed to `640x640`)
- **Export Format:** Ultralytics `8.4.230` ONNX (`[1, 84, 8400]` raw output, `end2end=False` -> decoded with `decode_yolo_raw` + class-aware NMS)

| Model | Size (MB) | p50 (ms) | p95 (ms) | FPS (1000/p50) | Mean Detections | Active Providers |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `yolo26n.onnx` | 9.47 | 14.86 | 15.83 | 67.28 | 0.00 | `CPUExecutionProvider` |
| `yolo26s.onnx` | 36.51 | 29.47 | 31.81 | 33.93 | 0.00 | `CPUExecutionProvider` |
| `yolo26m.onnx` | 78.16 | 67.68 | 71.68 | 14.78 | 0.00 | `CPUExecutionProvider` |

## Default Selection

- **Chosen default:** `models/yolo26m.onnx`
- **Reason:** Largest model meeting the `p50 <= 80 ms` target (`67.68 ms` / `14.78 FPS` on CPU), providing higher detection accuracy while keeping real-time headroom for the `15 FPS` webcam feed. Step down to `yolo26s.onnx` (`29.47 ms`, `33.93 FPS`) or `yolo26n.onnx` (`14.86 ms`, `67.28 FPS`) if adding multiple concurrent cameras.
- **License note:** Ultralytics YOLO26 weights are licensed under **AGPL-3.0**; exporting to ONNX does not change weight licensing. Keep permissive-licensed alternatives configurable for closed-source commercial use.
