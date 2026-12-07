"""Tests for polygon geometry and AlertEngine cooldown/transition logic."""

from __future__ import annotations

from multi_ai_sec.alerts.engine import AlertEngine
from multi_ai_sec.alerts.geometry import point_in_polygon, track_anchor
from multi_ai_sec.core.schemas import BBox, Point2D, Track, Zone


def _make_zone(
    zone_id: str = "z1",
    camera_id: str = "cam-1",
    enabled: bool = True,
    target_classes: list[str] | None = None,
) -> Zone:
    return Zone(
        zone_id=zone_id,
        name="Entry Zone",
        camera_id=camera_id,
        polygon=[
            Point2D(x=0.2, y=0.2),
            Point2D(x=0.8, y=0.2),
            Point2D(x=0.8, y=0.8),
            Point2D(x=0.2, y=0.8),
        ],
        severity="critical",
        enabled=enabled,
        target_classes=target_classes or [],
    )


def _make_track(
    track_id: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    class_name: str = "person",
) -> Track:
    return Track(
        track_id=track_id,
        camera_id="cam-1",
        bbox=BBox(x1=x1, y1=y1, x2=x2, y2=y2),
        class_id=0,
        class_name=class_name,
        confidence=0.9,
        age_frames=3,
        hits=3,
        time_since_update=0,
        first_seen_monotonic_s=1.0,
        last_seen_monotonic_s=2.0,
    )


def test_point_in_polygon_concave_and_anchor() -> None:
    concave = [
        Point2D(x=0.1, y=0.1),
        Point2D(x=0.9, y=0.1),
        Point2D(x=0.9, y=0.9),
        Point2D(x=0.5, y=0.4),
        Point2D(x=0.1, y=0.9),
    ]
    assert point_in_polygon(0.2, 0.2, concave) is True
    assert point_in_polygon(0.5, 0.75, concave) is False
    assert point_in_polygon(0.05, 0.5, concave) is False
    assert track_anchor(BBox(x1=0.2, y1=0.1, x2=0.4, y2=0.5)) == (0.30000000000000004, 0.5)


def test_alert_engine_entry_cooldown_and_reentry() -> None:
    engine = AlertEngine(zones=[_make_zone()], cooldown_s=30.0)

    outside = _make_track(1, 0.02, 0.02, 0.10, 0.15)
    inside = _make_track(1, 0.40, 0.40, 0.60, 0.70)

    # Starts outside -> no alert
    assert engine.process("cam-1", [outside], now_s=10.0) == []
    # Outside -> inside transition -> fires
    alerts_1 = engine.process("cam-1", [inside], now_s=11.0)
    assert len(alerts_1) == 1
    assert alerts_1[0].severity == "critical"
    assert alerts_1[0].requires_human_review is True
    # Remains inside -> no duplicate alert
    assert engine.process("cam-1", [inside], now_s=12.0) == []

    # Leaves and re-enters within 30s cooldown -> suppressed
    assert engine.process("cam-1", [outside], now_s=20.0) == []
    assert engine.process("cam-1", [inside], now_s=25.0) == []

    # Leaves and re-enters after cooldown -> fires again
    assert engine.process("cam-1", [outside], now_s=45.0) == []
    alerts_2 = engine.process("cam-1", [inside], now_s=46.0)
    assert len(alerts_2) == 1


def test_alert_engine_filters_classes_disabled_and_clears_on_set_zones() -> None:
    zone = _make_zone(target_classes=["car"])
    engine = AlertEngine(zones=[zone], cooldown_s=10.0)

    person_in = _make_track(1, 0.4, 0.4, 0.6, 0.7, class_name="person")
    car_in = _make_track(2, 0.4, 0.4, 0.6, 0.7, class_name="car")

    assert engine.process("cam-1", [person_in], now_s=1.0) == []
    assert len(engine.process("cam-1", [car_in], now_s=2.0)) == 1

    # Replacing zones resets presence state; disabled zone emits nothing
    engine.set_zones("cam-1", [_make_zone(enabled=False)])
    assert engine.process("cam-1", [car_in], now_s=20.0) == []

    engine.set_zones("cam-1", [_make_zone(enabled=True)])
    assert len(engine.process("cam-1", [car_in], now_s=25.0)) == 1
