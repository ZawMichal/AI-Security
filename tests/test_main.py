"""Tests for main.py launcher helpers."""

from __future__ import annotations

import importlib.util
import socket
from pathlib import Path

_MAIN_PATH = Path(__file__).resolve().parents[1] / "main.py"
_SPEC = importlib.util.spec_from_file_location("multi_ai_sec_main", _MAIN_PATH)
assert _SPEC is not None and _SPEC.loader is not None
launcher = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(launcher)


def test_find_available_port_skips_occupied_port() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    occupied = sock.getsockname()[1]
    try:
        picked = launcher.find_available_port("127.0.0.1", occupied, max_attempts=10)
        assert picked != occupied
        assert picked > occupied
    finally:
        sock.close()


def test_prepare_config_falls_back_when_onnx_missing(tmp_path: Path, monkeypatch) -> None:
    cfg_file = tmp_path / "missing_model.yaml"
    cfg_file.write_text(
        """
profile: dev
cameras: []
detector:
  kind: onnx
  model_path: does_not_exist.onnx
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(launcher, "ROOT_DIR", tmp_path)
    cfg = launcher.prepare_config(cfg_file)
    assert cfg.detector.kind == "mock"
    assert cfg.cameras == []
