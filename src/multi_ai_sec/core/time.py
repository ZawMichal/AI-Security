"""Monotonic and UTC time helpers."""

from __future__ import annotations

import time
from datetime import UTC, datetime


def monotonic_s() -> float:
    """Return monotonic clock time in seconds for latency and tracking."""
    return time.monotonic()


def monotonic_ns() -> int:
    """Return monotonic clock time in nanoseconds."""
    return time.monotonic_ns()


def utc_now() -> datetime:
    """Return timezone-aware current UTC timestamp for logs, DB, and UI."""
    return datetime.now(UTC)
