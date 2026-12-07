"""Tests for AES-256-GCM embedding encryption, SQLite store, audit log, and retention."""

from __future__ import annotations

import sqlite3
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from multi_ai_sec.core.config import CameraConfig
from multi_ai_sec.core.schemas import AlertEvent, Point2D, Zone
from multi_ai_sec.core.time import utc_now
from multi_ai_sec.storage.crypto import (
    EmbeddingCryptoError,
    EmbeddingEncryptor,
    generate_embedding_key,
)
from multi_ai_sec.storage.database import SQLiteStore


def test_embedding_encryptor_roundtrip_and_tamper_rejection() -> None:
    key = generate_embedding_key()
    enc = EmbeddingEncryptor(key)
    vec = np.linspace(-0.5, 0.5, 128, dtype=np.float32)

    blob = enc.encrypt_vector(vec, aad=b"p1:arcface")
    restored = enc.decrypt_vector(blob, expected_dim=128, aad=b"p1:arcface")
    assert np.allclose(vec, restored)

    # Wrong key fails
    other = EmbeddingEncryptor(generate_embedding_key())
    with pytest.raises(EmbeddingCryptoError):
        other.decrypt_vector(blob, aad=b"p1:arcface")

    # Tampered ciphertext fails
    tampered = bytearray(blob)
    tampered[-1] ^= 0xFF
    with pytest.raises(EmbeddingCryptoError):
        enc.decrypt_vector(bytes(tampered), aad=b"p1:arcface")

    # Wrong AAD fails
    with pytest.raises(EmbeddingCryptoError):
        enc.decrypt_vector(blob, aad=b"p2:arcface")


def test_embedding_encryptor_from_env_fails_closed() -> None:
    with pytest.raises(EmbeddingCryptoError, match="AI_SEC_EMBEDDING_KEY"):
        EmbeddingEncryptor.from_env("AI_SEC_EMBEDDING_KEY", env={})


def test_sqlite_encrypted_embeddings_never_store_plaintext(tmp_path: Path) -> None:
    db_path = tmp_path / "sec.db"
    enc = EmbeddingEncryptor(generate_embedding_key())
    vec = np.arange(1, 65, dtype=np.float32) * 0.125
    raw_bytes = np.ascontiguousarray(vec, dtype=np.float32).tobytes()

    store = SQLiteStore(db_path)
    try:
        store.enroll_person("person-1", "Alice", list_type="allowlist", actor="op-1")
        store.add_embedding("person-1", vec, model_name="test-embed", encryptor=enc, actor="op-1")
        loaded = store.load_embeddings(enc)
        assert len(loaded) == 1
        assert loaded[0].person_id == "person-1"
        assert np.allclose(loaded[0].vector, vec)
        assert store.verify_audit_chain() is True
    finally:
        store.close()

    # Plaintext float32 sequence must never appear in the raw SQLite file
    db_bytes = db_path.read_bytes()
    assert raw_bytes not in db_bytes


def test_append_only_audit_log_blocks_update_and_delete(tmp_path: Path) -> None:
    db_path = tmp_path / "audit.db"
    store = SQLiteStore(db_path)
    try:
        store.append_audit("op-1", "login", "session", "s-1", {"ip": "127.0.0.1"})
        store.append_audit("op-1", "view_camera", "camera", "cam-1")
        assert store.verify_audit_chain() is True
    finally:
        store.close()

    # Direct SQLite UPDATE / DELETE must be blocked by triggers
    conn = sqlite3.connect(str(db_path))
    try:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("UPDATE audit_log SET action = 'tampered' WHERE seq = 1")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            conn.execute("DELETE FROM audit_log WHERE seq = 1")
    finally:
        conn.close()


def test_audit_chain_detects_tampering_without_triggers(tmp_path: Path) -> None:
    db_path = tmp_path / "tamper.db"
    store = SQLiteStore(db_path)
    try:
        store.append_audit("op-1", "create", "zone", "z-1")
        store.append_audit("op-1", "update", "zone", "z-1")
        assert store.verify_audit_chain() is True
    finally:
        store.close()

    # Simulate offline DB tampering by dropping trigger and modifying row
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("DROP TRIGGER trg_audit_no_update")
        conn.execute("UPDATE audit_log SET action = 'forged' WHERE seq = 1")
        conn.commit()
    finally:
        conn.close()

    reopened = SQLiteStore(db_path)
    try:
        assert reopened.verify_audit_chain() is False
    finally:
        reopened.close()


def test_retention_pruning_deletes_expired_persons_and_old_alerts_keeps_audit(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "retention.db"
    enc = EmbeddingEncryptor(generate_embedding_key())
    now = utc_now()
    vec = np.ones(16, dtype=np.float32)

    store = SQLiteStore(db_path)
    try:
        store.enroll_person(
            "expired-person",
            "Expired",
            expires_at_utc=now - timedelta(days=1),
        )
        store.add_embedding("expired-person", vec, "m1", enc)
        store.enroll_person(
            "active-person",
            "Active",
            expires_at_utc=now + timedelta(days=10),
        )
        store.add_embedding("active-person", vec, "m1", enc)

        old_alert = AlertEvent(
            alert_id="a-old",
            camera_id="cam-1",
            severity="warning",
            rule_name="zone_entry",
            message="Old alert",
            created_utc=now - timedelta(days=45),
        )
        new_alert = AlertEvent(
            alert_id="a-new",
            camera_id="cam-1",
            severity="critical",
            rule_name="watchlist_match",
            message="New alert",
            created_utc=now - timedelta(days=1),
        )
        store.save_alert(old_alert)
        store.save_alert(new_alert)

        counts = store.prune_expired(now_utc=now, alert_retention_days=30)
        assert counts == {"persons_deleted": 1, "embeddings_deleted": 1, "alerts_deleted": 1}

        remaining_emb = store.load_embeddings(enc)
        assert [item.person_id for item in remaining_emb] == ["active-person"]

        remaining_alerts = store.list_alerts()
        assert [item.alert_id for item in remaining_alerts] == ["a-new"]
        assert store.verify_audit_chain() is True
    finally:
        store.close()


def test_sqlite_zones_and_acknowledge_alert(tmp_path: Path) -> None:
    db_path = tmp_path / "zones_ack.db"
    store = SQLiteStore(db_path)
    try:
        zone = Zone(
            zone_id="z-1",
            name="Door",
            camera_id="cam-1",
            polygon=[
                Point2D(x=0.1, y=0.1),
                Point2D(x=0.5, y=0.1),
                Point2D(x=0.5, y=0.5),
            ],
            severity="critical",
        )
        store.replace_zones("cam-1", [zone], actor="op-1")
        assert [z.zone_id for z in store.list_zones("cam-1")] == ["z-1"]

        store.replace_zones("cam-1", [], actor="op-1")
        assert store.list_zones("cam-1") == []

        alert = AlertEvent(
            alert_id="a-1",
            camera_id="cam-1",
            zone_id="z-1",
            track_id=1,
            severity="critical",
            rule_name="zone_entry",
            message="person #1 entered Door",
        )
        store.save_alert(alert)
        acked = store.acknowledge_alert("a-1", actor="op-1")
        assert acked is not None
        assert acked.acknowledged is True
        assert store.acknowledge_alert("missing", actor="op-1") is None
        assert store.verify_audit_chain() is True
    finally:
        store.close()


def test_sqlite_camera_persistence_and_audit(tmp_path: Path) -> None:
    db_path = tmp_path / "cameras.db"
    store = SQLiteStore(db_path)
    try:
        cam = CameraConfig(
            camera_id="usb-0",
            name="GENERAL WEBCAM",
            source_type="usb",
            device_index=0,
            backend="dshow",
        )
        store.save_camera(cam, actor="op-1")
        listed = store.list_cameras()
        assert len(listed) == 1
        assert listed[0].camera_id == "usb-0"
        assert listed[0].name == "GENERAL WEBCAM"

        assert store.delete_camera("usb-0", actor="op-1") is True
        assert store.delete_camera("usb-0", actor="op-1") is False
        assert store.list_cameras() == []
        assert store.verify_audit_chain() is True
    finally:
        store.close()
