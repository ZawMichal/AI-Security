"""Normalized 2D geometry helpers for zone hit-testing."""

from __future__ import annotations

from multi_ai_sec.core.schemas import BBox, Point2D


def track_anchor(bbox: BBox) -> tuple[float, float]:
    """Return bottom-center anchor (cx, y2) of a normalized bounding box."""
    cx, _ = bbox.center
    return (cx, bbox.y2)


def point_in_polygon(x: float, y: float, polygon: list[Point2D]) -> bool:
    """Ray-casting point-in-polygon check in normalized [0, 1] coordinates."""
    n = len(polygon)
    if n < 3:
        return False

    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i].x, polygon[i].y
        xj, yj = polygon[j].x, polygon[j].y
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) if (yj != yi) else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside
