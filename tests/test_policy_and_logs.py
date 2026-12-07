"""Tests for global/per-camera policies, detection log queries, unknown history, and admin auth."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from multi_ai_sec.alerts.engine import AlertEngine
from multi_ai_sec.api.auth import AdminAuthManager
from multi_ai_sec.core.schemas import (
    BBox,
    DetectionLogRecord,
    IdentityMatch,
    Point2D,
    PolicyRule,
    Track,
    Zone,
)
from multi_ai_sec.core.time import utc_now
from multi_ai_sec.storage.crypto import EmbeddingEncryptor, generate_embedding_key
from multi_ai_sec.storage.database import SQLiteStore


def _track(tid: int, cls_name: str, person_id: str | None = None) -> Track:
    ident = (
        IdentityMatch(status="matched", matched_person_id=person_id, display_name="Bob")
        if person_id
        else None
    )
    return Track(
        track_id=tid,
        camera_id="cam-1",
        bbox=BBox(x1=0.3, y1=0.3, x2=0.6, y2=0.7),
        class_id=0,
        class_name=cls_name,
        confidence=0.9,
        age_frames=3,
        hits=3,
        time_since_update=0,
        first_seen_monotonic_s=1.0,
        last_seen_monotonic_s=2.0,
        identity=ident,
    )


def test_alert_engine_global_and_per_camera_watchlist_and_allowlist() -> None:
    zone = Zone(
        zone_id="z1",
        name="Restricted",
        camera_id="cam-1",
        polygon=[
            Point2D(x=0.0, y=0.0),
            Point2D(x=1.0, y=0.0),
            Point2D(x=1.0, y=1.0),
            Point2D(x=0.0, y=1.0),
        ],
        severity="warning",
    )
    rules = [
        PolicyRule(
            rule_id="r-global-knife",
            scope="global",
            entity_type="object",
            entity_id="knife",
            entity_name="knife",
            list_type="watchlist",
            severity="critical",
        ),
        PolicyRule(
            rule_id="r-cam1-allow-bob",
            scope="cam-1",
            entity_type="person",
            entity_id="p-bob",
            entity_name="Bob",
            list_type="allowlist",
            severity="warning",
        ),
    ]
    engine = AlertEngine(zones=[zone], cooldown_s=30.0, policies=rules)

    # Bob is allowlisted on cam-1 -> zone entry alert suppressed
    assert engine.process("cam-1", [_track(1, "person", person_id="p-bob")], now_s=1.0) == []

    # Knife triggers global watchlist critical alert + zone entry
    alerts = engine.process("cam-1", [_track(2, "knife")], now_s=2.0)
    rule_names = {a.rule_name for a in alerts}
    assert "watchlist_object" in rule_names
    assert any(a.severity == "critical" for a in alerts)


def test_detection_log_filtering_similar_unknowns_and_admin_auth(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "logs.db")
    enc = EmbeddingEncryptor(generate_embedding_key())
    try:
        v1 = np.zeros(16, dtype=np.float32)
        v1[0] = 1.0
        v2 = np.zeros(16, dtype=np.float32)
        v2[0] = 0.99
        v2[1] = 0.14
        v2 /= np.linalg.norm(v2)

        now = utc_now()
        rec1 = DetectionLogRecord(
            event_id="ev-1",
            camera_id="cam-a",
            track_id=1,
            class_name="person",
            confidence=0.91,
            identity_status="unknown",
            display_name="Unknown",
            first_seen_utc=now,
            last_seen_utc=now,
            frame_count=5,
        )
        rec2 = DetectionLogRecord(
            event_id="ev-2",
            camera_id="cam-b",
            track_id=4,
            class_name="person",
            confidence=0.85,
            identity_status="unknown",
            display_name="Unknown",
            first_seen_utc=now,
            last_seen_utc=now,
            frame_count=3,
        )
        store.upsert_detection_event(
            rec1,
            encrypted_embedding=enc.encrypt_vector(v1, aad=b"det:ev-1"),
            embedding_dim=16,
        )
        store.upsert_detection_event(
            rec2,
            encrypted_embedding=enc.encrypt_vector(v2, aad=b"det:ev-2"),
            embedding_dim=16,
        )

        items, total = store.query_detections(camera_id="cam-a", min_confidence=0.8)
        assert total == 1
        assert items[0].event_id == "ev-1"

        similar = store.find_similar_detections("ev-1", enc, min_similarity=0.8)
        assert len(similar) == 1
        assert similar[0]["event"]["event_id"] == "ev-2"
        assert similar[0]["metric"] == "cosine_similarity"

        # Admin password auth
        auth = AdminAuthManager(store)
        assert auth.is_configured() is False
        assert auth.is_authorized(None) is True

        token = auth.set_password("secret123")
        assert auth.is_configured() is True
        assert auth.is_authorized(None) is False
        assert auth.is_authorized(token) is True
        assert auth.login("wrong") is None
        assert auth.login("secret123") is not None

        with pytest.raises(PermissionError):
            auth.set_password("newpass", current_password="wrong")

        assert store.verify_audit_chain() is True
    finally:
        store.close()
