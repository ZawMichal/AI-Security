"""FastAPI backend for live streams, metadata WebSocket, zones, and alerts."""

from multi_ai_sec.api.app import create_app
from multi_ai_sec.api.hub import EventHub
from multi_ai_sec.api.preview import PreviewStore

__all__ = ["EventHub", "PreviewStore", "create_app"]
