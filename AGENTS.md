# AGENTS.md

Engineering guidelines and repository conventions for contributors and AI coding agents working on **Multi_AI_Sec** (AI-Security).

## Overview

Multi_AI_Sec is a cross-platform (Windows-first, Linux/container-ready), privacy-conscious multi-camera video analytics application:

- **Backend (`src/multi_ai_sec/`)**: Python 3.12+, FastAPI (REST + WebSocket + detached MJPEG preview), ONNX Runtime (`YOLO26` default, pluggable execution providers), OpenCV YuNet/SFace face detection & recognition, SQLite with AES-256-GCM encrypted face embeddings, and rolling WebM clip recording.
- **Frontend (`frontend/`)**: React + TypeScript + Vite operator UI with client-side HTML5 `<canvas>` overlays (60 Hz velocity-smoothed box tracking), multi-camera layouts (`1x1`, `2x2`, `3x3`, `4x4`, `1+5`), Verification workflow, Detection Logs with clip playback & scene re-thresholding, People & Policy Lists, and live Settings.
- **Launcher (`main.py`, `start.bat`)**: Starts the local API/UI server and opens an app window without requiring a pre-connected camera.

## Architecture & Invariants

1. **Canonical Contracts (`src/multi_ai_sec/core/`)**:
   - Use normalized `[0, 1]` `xyxy` coordinates (`BBox`) across detection, tracking, zones, and UI overlays.
   - Use monotonic timestamps for tracking/latency and UTC ISO-8601 timestamps for logs, audit records, and UI display.
   - Gate `synthetic` and `video_file` camera sources behind `profile="dev"`; reject them in `profile="prod"`.
2. **Detached Capture & Async Isolation (`capture/`, `pipeline/`)**:
   - Each camera runs its own capture worker with a bounded `DropOldestQueue` so one slow feed cannot stall others.
   - Live MJPEG preview streams independently at camera capture FPS while AI detection paces separately (`detection_max_fps`), reusing the cached JPEG to avoid double-encoding.
3. **Honest Identity Matching (`identity/`)**:
   - Run face detection/alignment/embedding only on quality-gated person tracks (minimum size, sharpness, track age, configurable refresh interval) — never on every raw frame.
   - Enforce both a cosine similarity threshold and a rank-1/rank-2 margin. Always surface an explicit `"Unknown"` option and label scores as **cosine similarity** (never probability).
   - Never trigger consequential automated actions solely from identity matches; require human verification.
4. **Client-Side Overlays (`frontend/`)**:
   - Never burn bounding boxes, labels, or zones into server-side preview video. Render all interactive overlays on `<canvas>` so operators can toggle layers, inspect tracks, and adjust thresholds live.
5. **Security, Privacy & Licensing (`storage/`)**:
   - Encrypt face embeddings at rest with AES-256-GCM (`AI_SEC_EMBEDDING_KEY`); fail closed if an invalid key is supplied.
   - Keep the operator audit log append-only (SQLite `UPDATE`/`DELETE` triggers + SHA-256 hash chaining).
   - Protect destructive admin actions behind PBKDF2-salted admin authentication when configured.
   - Never commit secrets, `.env` files, encryption keys, SQLite databases, video recordings, or model weights (`*.onnx`, `*.pt`).
   - Keep `ultralytics`/PyTorch isolated to `benchmarks/` export scripts; run exported ONNX models in production. Document weight licenses before commercial use.

## Repository Layout

```text
Multi_AI_Sec/
├── AGENTS.md               # Engineering rules and repo guide for contributors/agents
├── README.md               # Quick start, setup, and operator documentation
├── main.py                 # Standalone launcher (API + UI window)
├── start.bat               # Windows double-click launcher
├── pyproject.toml          # Python dependencies, pytest, and ruff configuration
├── configs/                # Sample YAML profiles (app.yaml, dev.yaml, webcam.yaml)
├── docs/                   # Benchmarks and technical documentation
├── benchmarks/             # ONNX export, face model downloader, and CPU/GPU benchmarks
├── src/multi_ai_sec/
│   ├── core/               # Schemas, protocols, config, and time utilities
│   ├── storage/            # SQLite DB, AES-256-GCM crypto, permissions, audit log
│   ├── capture/            # Camera sources, DropOldestQueue, ingest worker, WebM recorder
│   ├── detection/          # ONNX Runtime detector, hardware probe, mock detector
│   ├── tracking/           # Per-camera IOU tracker with velocity estimation
│   ├── identity/           # Face analyzer (YuNet/SFace), quality gate, multi-template matcher
│   ├── alerts/             # Polygon zones, allowlist/watchlist policies, cooldowns
│   ├── pipeline/           # Per-camera async orchestrator and runtime hot-reload
│   └── api/                # FastAPI REST/WS/MJPEG endpoints and admin auth
├── frontend/               # React + TypeScript + Vite operator UI
└── tests/                  # Pytest unit and integration test suite
```

## Development & Verification Commands

Run these checks before committing or opening a PR:

```powershell
# Python tests & lint
.venv\Scripts\pytest.exe -v
.venv\Scripts\ruff.exe check main.py src tests benchmarks

# Frontend tests & production build
npm --prefix frontend test
npm --prefix frontend run build
```

## Coding Standards

- Prefer small, testable, modular changes; inspect existing code and tests before adding dependencies.
- Keep `src/multi_ai_sec/` cleanly typed and `ruff`-clean; keep `frontend/` strict TypeScript (`tsc -b`) clean.
- Add focused unit tests for new pipeline behavior, geometry/overlay logic, storage invariants, or API routes.
