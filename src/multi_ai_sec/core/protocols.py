"""Protocol interfaces decoupling capture, detection, and tracking."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from multi_ai_sec.core.schemas import Detection, FramePacket, Track


@runtime_checkable
class CameraSource(Protocol):
    """Synchronous frame source consumed by a CameraIngestWorker."""

    def open(self) -> None:
        """Open the camera/stream/generator or raise on failure."""
        ...

    def read(self) -> FramePacket:
        """Read and return the next FramePacket or raise on failure."""
        ...

    def close(self) -> None:
        """Release underlying camera resources."""
        ...

    def is_open(self) -> bool:
        """Return True if the source is currently open."""
        ...


@runtime_checkable
class ObjectDetector(Protocol):
    """Stateless object detector operating on a single FramePacket."""

    @property
    def name(self) -> str:
        """Human-readable detector identifier."""
        ...

    def detect(self, frame: FramePacket) -> list[Detection]:
        """Run detection on frame and return normalized detections."""
        ...


@runtime_checkable
class Tracker(Protocol):
    """Per-camera object tracker associating detections across frames."""

    def update(self, detections: list[Detection], timestamp_s: float) -> list[Track]:
        """Advance tracker one frame and return active tracks."""
        ...

    def reset(self) -> None:
        """Clear all internal track state."""
        ...
