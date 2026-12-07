"""Command-line entrypoints for Multi_AI_Sec."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

from multi_ai_sec.capture.sources import CameraSourceError, discover_local_cameras
from multi_ai_sec.core.config import CameraBackend, load_config
from multi_ai_sec.pipeline.orchestrator import MultiCameraOrchestrator
from multi_ai_sec.storage.crypto import generate_embedding_key


async def _run_smoke_test(config_path: str, seconds: float) -> list[dict[str, object]]:
    cfg = load_config(config_path)
    orchestrator = MultiCameraOrchestrator(cfg)
    await orchestrator.start()
    try:
        await asyncio.sleep(seconds)
        return orchestrator.summary()
    finally:
        await orchestrator.stop()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="multi-ai-sec",
        description="Multi_AI_Sec CLI tools",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    probe_p = sub.add_parser("probe-cameras", help="Probe local USB/physical camera devices")
    probe_p.add_argument("--max-index", type=int, default=5)
    probe_p.add_argument(
        "--backend",
        choices=["auto", "dshow", "msmf", "v4l2", "any"],
        default="auto",
    )

    smoke_p = sub.add_parser(
        "smoke-test",
        help="Run multi-camera ingestion+detection+tracking test",
    )
    smoke_p.add_argument("--config", default="configs/dev.yaml")
    smoke_p.add_argument("--seconds", type=float, default=3.0)

    serve_p = sub.add_parser("serve", help="Start FastAPI backend and operator UI")
    serve_p.add_argument("--config", default="configs/dev.yaml")
    serve_p.add_argument("--host", default=None)
    serve_p.add_argument("--port", type=int, default=None)
    serve_p.add_argument("--frontend-dist", default="frontend/dist")

    sub.add_parser("generate-key", help="Generate a 256-bit base64url key for AI_SEC_EMBEDDING_KEY")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "generate-key":
        print(generate_embedding_key())
        return 0

    if args.command == "probe-cameras":
        backend: CameraBackend = args.backend
        try:
            devices = discover_local_cameras(max_index=args.max_index, backend=backend)
        except CameraSourceError as exc:
            print(f"Error: {exc}")
            return 1
        if not devices:
            print("No local cameras detected.")
            return 0
        print(json.dumps(devices, indent=2))
        return 0

    if args.command == "smoke-test":
        summary = asyncio.run(_run_smoke_test(args.config, args.seconds))
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "serve":
        import uvicorn

        from multi_ai_sec.api.app import create_app

        cfg = load_config(args.config)
        host = args.host or cfg.api.host
        port = args.port or cfg.api.port
        dist_path = Path(args.frontend_dist)
        if not (dist_path / "index.html").is_file():
            print("Warning: UI not built: run npm run build in frontend/")
        print(f"Open http://{host}:{port}")
        app = create_app(cfg, frontend_dist=dist_path)
        uvicorn.run(app, host=host, port=port, log_level="info")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
