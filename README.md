# Multi_AI_Sec

A maintainable, privacy-conscious, cross-platform (Windows-first, Linux & container-ready) multi-camera video analytics app.

## Launching the App (No Terminal Flags Required)

- **Windows Explorer (easiest):** Double-click **`start.bat`** in the project folder.
- **Terminal / VS Code:**
  ```powershell
  .venv\Scripts\python.exe main.py
  ```

What happens automatically:
1. Starts the local backend (`configs/app.yaml`) with **zero cameras auto-connected** — it will never blindly hijack your USB or phone camera on startup.
2. Automatically opens a **standalone desktop app window** (Edge/Chrome `--app` mode, or your default browser).
3. Inside the UI, click **Scan Local Cameras** (or **`+ Add Camera`** in the header) to see every connected camera by its real OS name (e.g., `GENERAL WEBCAM`, `Galaxy S24...`, `OBS Virtual Camera`), connect an RTSP stream, or launch a 1-click **Synthetic Demo** feed without any camera.

## First-Time Setup (Windows)

1. **Create `.venv` and install backend dependencies:**

   ```powershell
   C:\Users\micha\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv
   .venv\Scripts\python.exe -m pip install --upgrade pip
   .venv\Scripts\python.exe -m pip install -e ".[dev,vision,api,onnx]"
   ```

2. **One-time model export (isolated `.venv-export` for `ultralytics`):**

   ```powershell
   C:\Users\micha\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv-export
   .venv-export\Scripts\python.exe -m pip install ultralytics onnxruntime
   .venv-export\Scripts\python.exe benchmarks\export_ultralytics.py --models yolo26n yolo26s yolo26m
   ```

   See [docs/benchmarks.md](docs/benchmarks.md) for latency benchmarks and why `yolo26m.onnx` is the default (`main.py` automatically falls back to `yolo26s`, `yolo26n`, or `mock` if weights are absent).

3. **Build the React + TypeScript operator UI:**

   ```powershell
   cd frontend
   npm install
   npm run build
   cd ..
   ```

4. **Launch:** double-click `start.bat` or run `.venv\Scripts\python.exe main.py`.

## Operator UI Tour

- **Camera Manager (`+ Add Camera`):** Discover local USB/phone/virtual cameras by real device name, add RTSP IP streams, or start a synthetic test feed. Each tile supports **Start / Stop**, **Expand**, and **Remove** live without restarting.
- **Layer toggles (header):** Toggle bounding boxes, class labels, track IDs, polygon zones, and per-class filter chips live on `<canvas>`.
- **Inspect a track:** Click any bounding box to inspect live class, confidence, track ID, age, and normalized coordinates in **Track Details**.
- **Polygon zones:** Click **Expand** -> **Draw zone** -> click 3+ points (`Esc` cancels) -> **Finish** -> set name, severity (`warning`/`critical`), optional target classes -> **Save**.
- **Live alerts:** Zone entries appear in **Live Alerts** with an **Acknowledge** button logged to the append-only SQLite audit log.

## Frontend Dev Mode (Hot Reload)

```powershell
# Terminal 1
.venv\Scripts\python.exe main.py --no-window

# Terminal 2
cd frontend
npm run dev
```

Open [http://localhost:5173](http://localhost:5173).

## Useful CLI & Verification Commands

```powershell
# List local cameras with friendly OS names
.venv\Scripts\python.exe -m multi_ai_sec.cli probe-cameras

# Run with synthetic demo preset directly
.venv\Scripts\python.exe main.py --config configs/dev.yaml

# Generate a 256-bit key for AI_SEC_EMBEDDING_KEY
.venv\Scripts\python.exe -m multi_ai_sec.cli generate-key

# Run backend tests & lint
.venv\Scripts\pytest.exe -v
.venv\Scripts\ruff.exe check main.py src tests benchmarks

# Run frontend unit tests
cd frontend; npm test
```

## Known Limitations (Current MVP)

- **Identity matching deferred:** Face quality gating, alignment, embedding extraction, and similarity/margin matching are not wired yet (storage encryption and schemas are ready).
- **Boost budget deferred:** Global multi-camera FPS boost scheduling is not enabled yet.
- **No operator login / RBAC yet:** The API server binds to `127.0.0.1` only; add authentication and RBAC before exposing beyond localhost.
- **Tracker:** Uses `SimpleIOUTracker` (constant-velocity IoU) rather than full ByteTrack with appearance features.
- **MJPEG browser connection limit:** HTTP/1.1 browsers typically limit concurrent MJPEG streams per origin to ~5-6 tiles.
