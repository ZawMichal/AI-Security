"""Thread-safe bounded drop-oldest queue for frame ingestion."""

from __future__ import annotations

import threading
from collections import deque


class DropOldestQueue[T]:
    """Bounded FIFO queue that drops the oldest item when full."""

    def __init__(self, maxsize: int = 2) -> None:
        if maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize}")
        self._maxsize = maxsize
        self._buffer: deque[T] = deque()
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._dropped_count = 0
        self._enqueued_count = 0

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def qsize(self) -> int:
        with self._lock:
            return len(self._buffer)

    @property
    def dropped_count(self) -> int:
        with self._lock:
            return self._dropped_count

    @property
    def enqueued_count(self) -> int:
        with self._lock:
            return self._enqueued_count

    def put(self, item: T) -> bool:
        """Append item, dropping the oldest item if full. Returns True if an item was dropped."""
        dropped = False
        with self._not_empty:
            if len(self._buffer) >= self._maxsize:
                self._buffer.popleft()
                self._dropped_count += 1
                dropped = True
            self._buffer.append(item)
            self._enqueued_count += 1
            self._not_empty.notify()
        return dropped

    def get(self, timeout: float | None = None) -> T | None:
        """Wait up to timeout seconds for an item, or return None on timeout."""
        with self._not_empty:
            if not self._buffer:
                if timeout is not None and timeout <= 0:
                    return None
                self._not_empty.wait(timeout=timeout)
            if not self._buffer:
                return None
            return self._buffer.popleft()

    def get_nowait(self) -> T | None:
        """Return the oldest item immediately if available, else None."""
        with self._lock:
            if not self._buffer:
                return None
            return self._buffer.popleft()
