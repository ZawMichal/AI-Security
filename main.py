"""Top-level launcher for Multi_AI_Sec.

Run directly (`python main.py`, `.venv\\Scripts\\python.exe main.py`, or double-click `start.bat`).
Starts the local FastAPI backend with zero hardcoded cameras and opens a standalone UI window.
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Sequence
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent


def _ensure_project_venv() -> None:
    """Re-exec with the project's .venv interpreter if launched from outside .venv."""
    if os.environ.get("MULTI_AI_SEC_NO_REEXEC") == "1":
        return
    venv_python = (
        ROOT_DIR / ".venv" / "Scripts" / "python.exe"
        if os.name == "nt"
        else ROOT_DIR / ".venv" / "bin" / "python"
    )
    if not venv_python.is_file():
        return
    try:
        if Path(sys.executable).resolve() == venv_python.resolve():
            return
    except OSError:
        return
    env = dict(os.environ)
    env["MULTI_AI_SEC_NO_REEXEC"] = "1"
    cmd = [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]]
    raise SystemExit(subprocess.call(cmd, env=env))


def find_available_port(host: str, preferred_port: int, max_attempts: int = 20) -> int:
    """Return preferred_port if free, otherwise the next available port."""
    for offset in range(max_attempts):
        candidate = preferred_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, candidate))
                return candidate
            except OSError:
                continue
    last_port = preferred_port + max_attempts - 1
    raise RuntimeError(
        f"No free TCP port found on {host} in range {preferred_port}..{last_port}"
    )


def prepare_config(config_path: Path | str):
    """Load AppConfig and gracefully fall back if configured ONNX weights are absent."""
    from multi_ai_sec.core.config import AppConfig, load_config

    cfg_file = Path(config_path)
    cfg = load_config(cfg_file) if cfg_file.is_file() else AppConfig(profile="dev", cameras=[])

    if cfg.detector.kind == "onnx":
        model_path = cfg.detector.model_path
        if model_path is None or not Path(model_path).is_file():
            fallback_candidates = [
                ROOT_DIR / "models" / "yolo26m.onnx",
                ROOT_DIR / "models" / "yolo26s.onnx",
                ROOT_DIR / "models" / "yolo26n.onnx",
            ]
            found = next((p for p in fallback_candidates if p.is_file()), None)
            if found is not None:
                cfg = cfg.model_copy(
                    update={"detector": cfg.detector.model_copy(update={"model_path": found})}
                )
            else:
                print(
                    "Note: No exported ONNX model found under models/; "
                    "falling back to mock detector so the UI can still launch."
                )
                fallback_det = cfg.detector.model_copy(update={"kind": "mock", "model_path": None})
                cfg = cfg.model_copy(update={"detector": fallback_det})
    return cfg


def _find_chromium_app_browser() -> str | None:
    """Locate Edge or Chrome on Windows/Linux for standalone --app= window mode."""
    candidates: list[str] = []
    if os.name == "nt":
        program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        candidates.extend(
            [
                str(Path(program_files_x86) / "Microsoft" / "Edge" / "Application" / "msedge.exe"),
                str(Path(program_files) / "Microsoft" / "Edge" / "Application" / "msedge.exe"),
                str(Path(program_files) / "Google" / "Chrome" / "Application" / "chrome.exe"),
                str(Path(program_files_x86) / "Google" / "Chrome" / "Application" / "chrome.exe"),
            ]
        )
        if local_app_data:
            candidates.append(
                str(Path(local_app_data) / "Google" / "Chrome" / "Application" / "chrome.exe")
            )
    else:
        for exe in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
            found = shutil.which(exe)
            if found:
                candidates.append(found)

    for path in candidates:
        if Path(path).is_file():
            return path
    return None


def open_app_window(url: str) -> str:
    """Open url in a standalone Edge/Chrome --app window, falling back to default browser."""
    browser = _find_chromium_app_browser()
    if browser is not None:
        try:
            subprocess.Popen(
                [browser, f"--app={url}", "--window-size=1360,860"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return f"app_window:{Path(browser).name}"
        except OSError:
            pass
    webbrowser.open(url)
    return "default_browser"


def _wait_and_open_window(url: str, health_url: str, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as resp:
                if resp.status == 200:
                    mode = open_app_window(url)
                    print(f"Opened Operator UI ({mode}): {url}")
                    return
        except (urllib.error.URLError, OSError):
            time.sleep(0.2)
    print(f"Server still starting; open {url} manually in your browser.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Launch Multi_AI_Sec Operator Console (auto-opens standalone UI window).",
    )
    parser.add_argument(
        "--config",
        default=str(ROOT_DIR / "configs" / "app.yaml"),
        help="Path to YAML config (default: configs/app.yaml, starts with zero cameras).",
    )
    parser.add_argument("--host", default=None, help="Bind host (default from config: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Preferred port (default: 8000)")
    parser.add_argument(
        "--frontend-dist",
        default=str(ROOT_DIR / "frontend" / "dist"),
        help="Built frontend dist directory.",
    )
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="Start server without opening a browser/app window.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _ensure_project_venv()
    os.chdir(ROOT_DIR)

    import uvicorn

    from multi_ai_sec.api.app import create_app

    args = build_parser().parse_args(list(argv) if argv is not None else None)
    cfg = prepare_config(args.config)
    host = args.host or cfg.api.host
    preferred_port = args.port or cfg.api.port
    port = find_available_port(host, preferred_port)
    dist_path = Path(args.frontend_dist)

    if not (dist_path / "index.html").is_file():
        print(
            "Warning: UI bundle missing. Build it once with: "
            "cd frontend && npm install && npm run build"
        )

    url = f"http://{host}:{port}"
    print("============================================================")
    print(f"  Multi_AI_Sec Operator Console -> {url}")
    print(f"  Config:   {args.config}")
    print(f"  Detector: {cfg.detector.kind} ({cfg.detector.model_path or 'built-in'})")
    print("  Press Ctrl+C or close this terminal to stop the server.")
    print("============================================================")

    if not args.no_window:
        watcher = threading.Thread(
            target=_wait_and_open_window,
            args=(url, f"{url}/api/health"),
            name="ui-window-opener",
            daemon=True,
        )
        watcher.start()

    app = create_app(cfg, frontend_dist=dist_path)
    uvicorn.run(app, host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
