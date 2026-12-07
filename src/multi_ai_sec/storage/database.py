"""SQLite metadata store, encrypted embedding storage, retention TTL, and append-only audit log."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np

from multi_ai_sec.core.config import CameraConfig
from multi_ai_sec.core.schemas import (
    AlertEvent,
    DetectionLogRecord,
    PersonRecord,
    PolicyRule,
    RuntimeSettings,
    VerificationCandidate,
    Zone,
)
from multi_ai_sec.core.time import utc_now
from multi_ai_sec.storage.crypto import EmbeddingEncryptor
from multi_ai_sec.storage.permissions import PermissionResult, restrict_file_permissions

ListType = Literal["allowlist", "watchlist", "neutral"]

_GENESIS_HASH = "0" * 64

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS persons (
    person_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    list_type TEXT NOT NULL CHECK(list_type IN ('allowlist', 'watchlist', 'neutral')),
    consent_note TEXT NOT NULL DEFAULT '',
    enrolled_at_utc TEXT NOT NULL,
    expires_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS face_embeddings (
    embedding_id TEXT PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES persons(person_id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    dim INTEGER NOT NULL,
    encrypted_blob BLOB NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    zone_id TEXT,
    track_id INTEGER,
    severity TEXT NOT NULL CHECK(severity IN ('warning', 'critical')),
    rule_name TEXT NOT NULL,
    message TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    acknowledged_at_utc TEXT,
    acknowledged_by TEXT
);

CREATE TABLE IF NOT EXISTS zones (
    zone_id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cameras (
    camera_id TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS policy_rules (
    rule_id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    entity_type TEXT NOT NULL CHECK(entity_type IN ('object', 'person')),
    entity_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detection_events (
    event_id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    confidence REAL NOT NULL,
    identity_status TEXT NOT NULL DEFAULT 'none',
    matched_person_id TEXT,
    display_name TEXT NOT NULL DEFAULT 'Unknown',
    payload_json TEXT NOT NULL,
    crop_path TEXT,
    encrypted_embedding BLOB,
    embedding_dim INTEGER,
    first_seen_utc TEXT NOT NULL,
    last_seen_utc TEXT NOT NULL,
    frame_count INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_det_events_last_seen ON detection_events(last_seen_utc DESC);
CREATE INDEX IF NOT EXISTS idx_det_events_cam_class ON detection_events(camera_id, class_name);

CREATE TABLE IF NOT EXISTS admin_auth (
    id INTEGER PRIMARY KEY CHECK(id = 1),
    salt_hex TEXT NOT NULL,
    hash_hex TEXT NOT NULL,
    iterations INTEGER NOT NULL,
    updated_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS verification_candidates (
    candidate_id TEXT PRIMARY KEY,
    candidate_type TEXT NOT NULL CHECK(candidate_type IN ('daily_update', 'unknown_person')),
    group_key TEXT NOT NULL,
    person_id TEXT,
    display_name TEXT NOT NULL DEFAULT 'Unknown',
    camera_id TEXT NOT NULL,
    event_id TEXT,
    captured_date TEXT NOT NULL,
    captured_utc TEXT NOT NULL,
    quality_score REAL NOT NULL,
    sharpness REAL NOT NULL DEFAULT 0.0,
    has_face INTEGER NOT NULL DEFAULT 0,
    face_score REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('pending', 'approved', 'dismissed')),
    crop_path TEXT NOT NULL,
    encrypted_embedding BLOB,
    embedding_dim INTEGER
);

CREATE INDEX IF NOT EXISTS idx_verif_pending
    ON verification_candidates(status, candidate_type, group_key, captured_date);

CREATE TABLE IF NOT EXISTS audit_log (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_utc TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    details_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS trg_audit_no_update
BEFORE UPDATE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only');
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_no_delete
BEFORE DELETE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only');
END;
"""


@dataclass(frozen=True)
class EnrolledEmbedding:
    """Decrypted face embedding with person metadata."""

    embedding_id: str
    person_id: str
    display_name: str
    list_type: ListType
    model_name: str
    vector: np.ndarray
    created_at_utc: datetime


def _compute_audit_hash(
    prev_hash: str,
    event_utc: str,
    actor: str,
    action: str,
    resource_type: str,
    resource_id: str,
    details_json: str,
) -> str:
    payload = "|".join(
        [prev_hash, event_utc, actor, action, resource_type, resource_id, details_json]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SQLiteStore:
    """Thread-safe SQLite store for persons, encrypted embeddings, alerts, and audit log."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()
        self.permission_result: PermissionResult = restrict_file_permissions(self.db_path)

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode = WAL;")
            self._conn.execute("PRAGMA foreign_keys = ON;")
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_db_unlocked()
            self._conn.commit()

    def _migrate_db_unlocked(self) -> None:
        """Apply additive non-breaking column migrations on existing SQLite DBs."""
        fe_cols = {
            r["name"] for r in self._conn.execute("PRAGMA table_info(face_embeddings)").fetchall()
        }
        for col, ddl in [
            ("quality_score", "REAL NOT NULL DEFAULT 0.5"),
            ("captured_date", "TEXT"),
            ("crop_path", "TEXT"),
            ("source", "TEXT NOT NULL DEFAULT 'manual'"),
        ]:
            if col not in fe_cols:
                self._conn.execute(f"ALTER TABLE face_embeddings ADD COLUMN {col} {ddl}")

        de_cols = {
            r["name"] for r in self._conn.execute("PRAGMA table_info(detection_events)").fetchall()
        }
        for col, ddl in [
            ("scene_path", "TEXT"),
            ("recording_id", "TEXT"),
            ("recording_offset_s", "REAL NOT NULL DEFAULT 0.0"),
            ("duration_seconds", "REAL NOT NULL DEFAULT 0.0"),
        ]:
            if col not in de_cols:
                self._conn.execute(f"ALTER TABLE detection_events ADD COLUMN {col} {ddl}")

    def __enter__(self) -> SQLiteStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _append_audit_unlocked(
        self,
        actor: str,
        action: str,
        resource_type: str,
        resource_id: str,
        details: dict[str, Any] | None = None,
        event_utc: datetime | None = None,
    ) -> int:
        ts = (event_utc or utc_now()).isoformat()
        details_json = json.dumps(details or {}, sort_keys=True, separators=(",", ":"))
        row = self._conn.execute(
            "SELECT entry_hash FROM audit_log ORDER BY seq DESC LIMIT 1"
        ).fetchone()
        prev_hash = str(row["entry_hash"]) if row is not None else _GENESIS_HASH
        entry_hash = _compute_audit_hash(
            prev_hash=prev_hash,
            event_utc=ts,
            actor=actor,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            details_json=details_json,
        )
        cur = self._conn.execute(
            """
            INSERT INTO audit_log (
                event_utc, actor, action, resource_type, resource_id,
                details_json, prev_hash, entry_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (ts, actor, action, resource_type, resource_id, details_json, prev_hash, entry_hash),
        )
        return int(cur.lastrowid)

    def append_audit(
        self,
        actor: str,
        action: str,
        resource_type: str,
        resource_id: str,
        details: dict[str, Any] | None = None,
    ) -> int:
        """Append a hash-chained entry to the append-only audit log."""
        with self._lock:
            with self._conn:
                return self._append_audit_unlocked(
                    actor=actor,
                    action=action,
                    resource_type=resource_type,
                    resource_id=resource_id,
                    details=details,
                )

    def verify_audit_chain(self) -> bool:
        """Verify every audit_log entry's prev_hash linkage and SHA-256 entry_hash."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT seq, event_utc, actor, action, resource_type, resource_id,
                       details_json, prev_hash, entry_hash
                FROM audit_log
                ORDER BY seq ASC
                """
            ).fetchall()

        expected_prev = _GENESIS_HASH
        for row in rows:
            if row["prev_hash"] != expected_prev:
                return False
            expected_hash = _compute_audit_hash(
                prev_hash=row["prev_hash"],
                event_utc=row["event_utc"],
                actor=row["actor"],
                action=row["action"],
                resource_type=row["resource_type"],
                resource_id=row["resource_id"],
                details_json=row["details_json"],
            )
            if row["entry_hash"] != expected_hash:
                return False
            expected_prev = row["entry_hash"]
        return True

    def enroll_person(
        self,
        person_id: str,
        display_name: str,
        list_type: ListType = "neutral",
        consent_note: str = "",
        expires_at_utc: datetime | None = None,
        actor: str = "system",
    ) -> None:
        """Insert a new authorized person record and log enrollment to audit_log."""
        now_iso = utc_now().isoformat()
        exp_iso = expires_at_utc.isoformat() if expires_at_utc is not None else None
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO persons (
                        person_id, display_name, list_type, consent_note,
                        enrolled_at_utc, expires_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (person_id, display_name, list_type, consent_note, now_iso, exp_iso),
                )
                self._append_audit_unlocked(
                    actor=actor,
                    action="enroll_person",
                    resource_type="person",
                    resource_id=person_id,
                    details={"list_type": list_type, "expires_at_utc": exp_iso},
                )

    def add_embedding(
        self,
        person_id: str,
        vector: np.ndarray,
        model_name: str,
        encryptor: EmbeddingEncryptor,
        actor: str = "system",
        *,
        quality_score: float = 0.5,
        captured_date: str | None = None,
        crop_path: str | None = None,
        source: str = "manual",
        max_templates_per_person: int | None = None,
    ) -> str:
        """Encrypt and store a face embedding, applying rolling replacement if full."""
        arr = np.ascontiguousarray(vector, dtype=np.float32)
        aad = f"{person_id}:{model_name}".encode()
        encrypted_blob = encryptor.encrypt_vector(arr, aad=aad)
        embedding_id = uuid.uuid4().hex
        now = utc_now()
        now_iso = now.isoformat()
        date_str = captured_date or now.strftime("%Y-%m-%d")
        removed_crop: str | None = None

        with self._lock:
            with self._conn:
                if max_templates_per_person is not None and max_templates_per_person > 0:
                    existing = self._conn.execute(
                        """
                        SELECT embedding_id, quality_score, crop_path
                        FROM face_embeddings
                        WHERE person_id = ?
                        ORDER BY quality_score ASC, created_at_utc ASC
                        """,
                        (person_id,),
                    ).fetchall()
                    if len(existing) >= max_templates_per_person:
                        victim = existing[0]
                        removed_crop = victim["crop_path"]
                        self._conn.execute(
                            "DELETE FROM face_embeddings WHERE embedding_id = ?",
                            (victim["embedding_id"],),
                        )

                self._conn.execute(
                    """
                    INSERT INTO face_embeddings (
                        embedding_id, person_id, model_name, dim, encrypted_blob,
                        created_at_utc, quality_score, captured_date, crop_path, source
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        embedding_id,
                        person_id,
                        model_name,
                        int(arr.size),
                        encrypted_blob,
                        now_iso,
                        float(quality_score),
                        date_str,
                        crop_path,
                        source,
                    ),
                )
                self._append_audit_unlocked(
                    actor=actor,
                    action="add_embedding",
                    resource_type="face_embedding",
                    resource_id=embedding_id,
                    details={
                        "person_id": person_id,
                        "model_name": model_name,
                        "dim": int(arr.size),
                        "quality_score": round(float(quality_score), 3),
                        "captured_date": date_str,
                        "source": source,
                    },
                )
        if removed_crop:
            try:
                Path(removed_crop).unlink(missing_ok=True)
            except OSError:
                pass
        return embedding_id

    def person_has_template_on_date(self, person_id: str, date_str: str) -> bool:
        """Return True if person_id already has an enrolled template for date_str (YYYY-MM-DD)."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT 1 FROM face_embeddings
                WHERE person_id = ? AND captured_date = ?
                LIMIT 1
                """,
                (person_id, date_str),
            ).fetchone()
        return row is not None

    def list_person_templates(self, person_id: str) -> list[dict[str, Any]]:
        """List stored face templates metadata (no raw vectors) for a person."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT embedding_id, model_name, quality_score, captured_date,
                       crop_path, source, created_at_utc
                FROM face_embeddings
                WHERE person_id = ?
                ORDER BY created_at_utc DESC
                """,
                (person_id,),
            ).fetchall()
        return [
            {
                "embedding_id": str(r["embedding_id"]),
                "model_name": str(r["model_name"]),
                "quality_score": round(float(r["quality_score"] or 0.5), 3),
                "captured_date": r["captured_date"],
                "has_crop": bool(r["crop_path"] and Path(r["crop_path"]).is_file()),
                "source": str(r["source"] or "manual"),
                "created_at_utc": str(r["created_at_utc"]),
            }
            for r in rows
        ]

    def get_embedding_crop_path(self, embedding_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT crop_path FROM face_embeddings WHERE embedding_id = ?",
                (embedding_id,),
            ).fetchone()
        return str(row["crop_path"]) if row and row["crop_path"] else None

    def load_embeddings(
        self,
        encryptor: EmbeddingEncryptor,
        model_name: str | None = None,
    ) -> list[EnrolledEmbedding]:
        """Load and decrypt stored face embeddings."""
        sql = """
            SELECT fe.embedding_id, fe.person_id, p.display_name, p.list_type,
                   fe.model_name, fe.dim, fe.encrypted_blob, fe.created_at_utc
            FROM face_embeddings fe
            JOIN persons p ON p.person_id = fe.person_id
        """
        params: tuple[Any, ...] = ()
        if model_name is not None:
            sql += " WHERE fe.model_name = ?"
            params = (model_name,)
        sql += " ORDER BY fe.created_at_utc ASC"

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        results: list[EnrolledEmbedding] = []
        for row in rows:
            aad = f"{row['person_id']}:{row['model_name']}".encode()
            vector = encryptor.decrypt_vector(
                bytes(row["encrypted_blob"]),
                expected_dim=int(row["dim"]),
                aad=aad,
            )
            results.append(
                EnrolledEmbedding(
                    embedding_id=row["embedding_id"],
                    person_id=row["person_id"],
                    display_name=row["display_name"],
                    list_type=row["list_type"],
                    model_name=row["model_name"],
                    vector=vector,
                    created_at_utc=datetime.fromisoformat(row["created_at_utc"]),
                )
            )
        return results

    def save_alert(self, alert: AlertEvent) -> None:
        """Persist an AlertEvent."""
        payload_json = alert.model_dump_json()
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO alerts (
                        alert_id, camera_id, zone_id, track_id, severity,
                        rule_name, message, payload_json, created_at_utc,
                        acknowledged_at_utc, acknowledged_by
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        alert.alert_id,
                        alert.camera_id,
                        alert.zone_id,
                        alert.track_id,
                        alert.severity,
                        alert.rule_name,
                        alert.message,
                        payload_json,
                        alert.created_utc.isoformat(),
                        None,
                        None,
                    ),
                )

    def list_alerts(self, camera_id: str | None = None, limit: int = 100) -> list[AlertEvent]:
        """List stored alerts ordered newest first."""
        sql = "SELECT payload_json FROM alerts"
        params: list[Any] = []
        if camera_id is not None:
            sql += " WHERE camera_id = ?"
            params.append(camera_id)
        sql += " ORDER BY created_at_utc DESC LIMIT ?"
        params.append(limit)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [AlertEvent.model_validate_json(row["payload_json"]) for row in rows]

    def replace_zones(
        self,
        camera_id: str,
        zones: list[Zone],
        actor: str = "system",
    ) -> list[Zone]:
        """Replace all zones for camera_id in one transaction and record an audit entry."""
        now_iso = utc_now().isoformat()
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM zones WHERE camera_id = ?", (camera_id,))
                for zone in zones:
                    self._conn.execute(
                        """
                        INSERT INTO zones (zone_id, camera_id, payload_json, updated_at_utc)
                        VALUES (?, ?, ?, ?)
                        """,
                        (zone.zone_id, camera_id, zone.model_dump_json(), now_iso),
                    )
                self._append_audit_unlocked(
                    actor=actor,
                    action="replace_zones",
                    resource_type="camera",
                    resource_id=camera_id,
                    details={"zone_ids": [z.zone_id for z in zones]},
                )
        return list(zones)

    def list_zones(self, camera_id: str | None = None) -> list[Zone]:
        """List stored zones, optionally filtered by camera_id."""
        sql = "SELECT payload_json FROM zones"
        params: tuple[Any, ...] = ()
        if camera_id is not None:
            sql += " WHERE camera_id = ?"
            params = (camera_id,)
        sql += " ORDER BY updated_at_utc ASC, zone_id ASC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [Zone.model_validate_json(row["payload_json"]) for row in rows]

    def acknowledge_alert(
        self,
        alert_id: str,
        actor: str = "local-operator",
    ) -> AlertEvent | None:
        """Mark an alert as acknowledged and record an audit entry."""
        now_iso = utc_now().isoformat()
        with self._lock:
            with self._conn:
                row = self._conn.execute(
                    "SELECT payload_json FROM alerts WHERE alert_id = ?",
                    (alert_id,),
                ).fetchone()
                if row is None:
                    return None
                alert = AlertEvent.model_validate_json(row["payload_json"])
                updated = alert.model_copy(update={"acknowledged": True})
                self._conn.execute(
                    """
                    UPDATE alerts
                    SET acknowledged_at_utc = ?, acknowledged_by = ?, payload_json = ?
                    WHERE alert_id = ?
                    """,
                    (now_iso, actor, updated.model_dump_json(), alert_id),
                )
                self._append_audit_unlocked(
                    actor=actor,
                    action="acknowledge_alert",
                    resource_type="alert",
                    resource_id=alert_id,
                    details={"camera_id": updated.camera_id, "severity": updated.severity},
                )
        return updated

    def save_camera(
        self,
        cam_cfg: CameraConfig,
        actor: str = "local-operator",
    ) -> CameraConfig:
        """Persist or update a camera configuration and record an audit entry."""
        now_iso = utc_now().isoformat()
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO cameras (camera_id, payload_json, updated_at_utc)
                    VALUES (?, ?, ?)
                    ON CONFLICT(camera_id) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        updated_at_utc = excluded.updated_at_utc
                    """,
                    (cam_cfg.camera_id, cam_cfg.model_dump_json(), now_iso),
                )
                self._append_audit_unlocked(
                    actor=actor,
                    action="save_camera",
                    resource_type="camera",
                    resource_id=cam_cfg.camera_id,
                    details={
                        "source_type": cam_cfg.source_type,
                        "enabled": cam_cfg.enabled,
                        "device_index": cam_cfg.device_index,
                    },
                )
        return cam_cfg

    def delete_camera(
        self,
        camera_id: str,
        actor: str = "local-operator",
    ) -> bool:
        """Delete a persisted camera configuration and record an audit entry."""
        with self._lock:
            with self._conn:
                cur = self._conn.execute(
                    "DELETE FROM cameras WHERE camera_id = ?",
                    (camera_id,),
                )
                deleted = cur.rowcount > 0
                if deleted:
                    self._append_audit_unlocked(
                        actor=actor,
                        action="delete_camera",
                        resource_type="camera",
                        resource_id=camera_id,
                        details={},
                    )
        return deleted

    def list_cameras(self) -> list[CameraConfig]:
        """List persisted camera configurations."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM cameras ORDER BY updated_at_utc ASC, camera_id ASC"
            ).fetchall()
        return [CameraConfig.model_validate_json(row["payload_json"]) for row in rows]

    # --- Persons CRUD ---

    def list_persons(self) -> list[PersonRecord]:
        """List all enrolled persons with their stored embedding counts."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT p.person_id, p.display_name, p.list_type, p.consent_note,
                       p.enrolled_at_utc, p.expires_at_utc,
                       COUNT(fe.embedding_id) AS embedding_count
                FROM persons p
                LEFT JOIN face_embeddings fe ON fe.person_id = p.person_id
                GROUP BY p.person_id
                ORDER BY p.enrolled_at_utc DESC
                """
            ).fetchall()
        return [
            PersonRecord(
                person_id=row["person_id"],
                display_name=row["display_name"],
                list_type=row["list_type"],
                consent_note=row["consent_note"],
                enrolled_at_utc=datetime.fromisoformat(row["enrolled_at_utc"]),
                expires_at_utc=(
                    datetime.fromisoformat(row["expires_at_utc"])
                    if row["expires_at_utc"]
                    else None
                ),
                embedding_count=int(row["embedding_count"]),
            )
            for row in rows
        ]

    def get_person(self, person_id: str) -> PersonRecord | None:
        for person in self.list_persons():
            if person.person_id == person_id:
                return person
        return None

    def update_person(
        self,
        person_id: str,
        *,
        display_name: str | None = None,
        list_type: ListType | None = None,
        consent_note: str | None = None,
        actor: str = "local-operator",
    ) -> PersonRecord | None:
        existing = self.get_person(person_id)
        if existing is None:
            return None
        new_name = display_name if display_name is not None else existing.display_name
        new_list = list_type if list_type is not None else existing.list_type
        new_note = consent_note if consent_note is not None else existing.consent_note
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE persons
                    SET display_name = ?, list_type = ?, consent_note = ?
                    WHERE person_id = ?
                    """,
                    (new_name, new_list, new_note, person_id),
                )
                self._append_audit_unlocked(
                    actor=actor,
                    action="update_person",
                    resource_type="person",
                    resource_id=person_id,
                    details={"display_name": new_name, "list_type": new_list},
                )
        return self.get_person(person_id)

    def delete_person(self, person_id: str, actor: str = "admin") -> bool:
        """Delete an enrolled person (cascading encrypted embeddings) and audit log it."""
        with self._lock:
            with self._conn:
                cur = self._conn.execute(
                    "DELETE FROM persons WHERE person_id = ?",
                    (person_id,),
                )
                deleted = cur.rowcount > 0
                if deleted:
                    self._conn.execute(
                        "DELETE FROM policy_rules WHERE entity_type = 'person' AND entity_id = ?",
                        (person_id,),
                    )
                    self._append_audit_unlocked(
                        actor=actor,
                        action="delete_person",
                        resource_type="person",
                        resource_id=person_id,
                        details={},
                    )
        return deleted

    # --- Settings ---

    def get_settings(self) -> RuntimeSettings | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value_json FROM app_settings WHERE key = 'runtime'"
            ).fetchone()
        if row is None:
            return None
        return RuntimeSettings.model_validate_json(row["value_json"])

    def save_settings(
        self,
        settings: RuntimeSettings,
        actor: str = "local-operator",
    ) -> RuntimeSettings:
        now_iso = utc_now().isoformat()
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO app_settings (key, value_json, updated_at_utc)
                    VALUES ('runtime', ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at_utc = excluded.updated_at_utc
                    """,
                    (settings.model_dump_json(), now_iso),
                )
                self._append_audit_unlocked(
                    actor=actor,
                    action="update_settings",
                    resource_type="settings",
                    resource_id="runtime",
                    details={
                        "detector_kind": settings.detector_kind,
                        "model_path": settings.model_path,
                        "confidence_threshold": settings.confidence_threshold,
                        "provider_preference": settings.provider_preference,
                    },
                )
        return settings

    # --- Policy Rules (Global & Per-Camera Allowlist / Watchlist) ---

    def save_policy(self, rule: PolicyRule, actor: str = "local-operator") -> PolicyRule:
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO policy_rules (
                        rule_id, scope, entity_type, entity_id, payload_json, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(rule_id) DO UPDATE SET
                        scope = excluded.scope,
                        entity_type = excluded.entity_type,
                        entity_id = excluded.entity_id,
                        payload_json = excluded.payload_json
                    """,
                    (
                        rule.rule_id,
                        rule.scope,
                        rule.entity_type,
                        rule.entity_id,
                        rule.model_dump_json(),
                        rule.created_utc.isoformat(),
                    ),
                )
                self._append_audit_unlocked(
                    actor=actor,
                    action="save_policy",
                    resource_type="policy_rule",
                    resource_id=rule.rule_id,
                    details={
                        "scope": rule.scope,
                        "entity_type": rule.entity_type,
                        "entity_id": rule.entity_id,
                        "list_type": rule.list_type,
                    },
                )
        return rule

    def delete_policy(self, rule_id: str, actor: str = "local-operator") -> bool:
        with self._lock:
            with self._conn:
                cur = self._conn.execute("DELETE FROM policy_rules WHERE rule_id = ?", (rule_id,))
                deleted = cur.rowcount > 0
                if deleted:
                    self._append_audit_unlocked(
                        actor=actor,
                        action="delete_policy",
                        resource_type="policy_rule",
                        resource_id=rule_id,
                        details={},
                    )
        return deleted

    def list_policies(
        self,
        scope: str | None = None,
        entity_type: str | None = None,
    ) -> list[PolicyRule]:
        sql = "SELECT payload_json FROM policy_rules WHERE 1=1"
        params: list[Any] = []
        if scope is not None:
            sql += " AND scope = ?"
            params.append(scope)
        if entity_type is not None:
            sql += " AND entity_type = ?"
            params.append(entity_type)
        sql += " ORDER BY created_at_utc DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [PolicyRule.model_validate_json(row["payload_json"]) for row in rows]

    # --- Persistent Detection Log & Unknown Person Appearance History ---

    def upsert_detection_event(
        self,
        record: DetectionLogRecord,
        *,
        crop_path: str | None = None,
        scene_path: str | None = None,
        encrypted_embedding: bytes | None = None,
        embedding_dim: int | None = None,
    ) -> None:
        """Insert or update a tracked object's appearance log entry."""
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO detection_events (
                        event_id, camera_id, track_id, class_name, confidence,
                        identity_status, matched_person_id, display_name,
                        payload_json, crop_path, scene_path, encrypted_embedding,
                        embedding_dim, first_seen_utc, last_seen_utc, frame_count,
                        recording_id, recording_offset_s, duration_seconds
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(event_id) DO UPDATE SET
                        confidence = MAX(detection_events.confidence, excluded.confidence),
                        identity_status = excluded.identity_status,
                        matched_person_id = COALESCE(
                            excluded.matched_person_id, detection_events.matched_person_id
                        ),
                        display_name = excluded.display_name,
                        payload_json = excluded.payload_json,
                        crop_path = COALESCE(excluded.crop_path, detection_events.crop_path),
                        scene_path = COALESCE(excluded.scene_path, detection_events.scene_path),
                        encrypted_embedding = COALESCE(
                            excluded.encrypted_embedding, detection_events.encrypted_embedding
                        ),
                        embedding_dim = COALESCE(
                            excluded.embedding_dim, detection_events.embedding_dim
                        ),
                        last_seen_utc = excluded.last_seen_utc,
                        frame_count = excluded.frame_count,
                        recording_id = COALESCE(
                            detection_events.recording_id, excluded.recording_id
                        ),
                        duration_seconds = excluded.duration_seconds
                    """,
                    (
                        record.event_id,
                        record.camera_id,
                        record.track_id,
                        record.class_name,
                        record.confidence,
                        record.identity_status,
                        record.matched_person_id,
                        record.display_name,
                        record.model_dump_json(),
                        crop_path,
                        scene_path,
                        encrypted_embedding,
                        embedding_dim,
                        record.first_seen_utc.isoformat(),
                        record.last_seen_utc.isoformat(),
                        record.frame_count,
                        record.recording_id,
                        float(record.recording_offset_s),
                        float(record.duration_seconds),
                    ),
                )

    def query_detections(
        self,
        *,
        camera_id: str | None = None,
        class_name: str | None = None,
        identity_status: str | None = None,
        person_id: str | None = None,
        search: str | None = None,
        min_confidence: float | None = None,
        since_utc: str | None = None,
        until_utc: str | None = None,
        sort_by: str = "last_seen_utc",
        sort_dir: str = "desc",
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[DetectionLogRecord], int]:
        """Filter, sort, and paginate persisted detection log records."""
        allowed_sorts = {
            "last_seen_utc": "last_seen_utc",
            "first_seen_utc": "first_seen_utc",
            "duration_seconds": "duration_seconds",
            "camera_id": "camera_id",
            "class_name": "class_name",
            "confidence": "confidence",
            "display_name": "display_name",
            "frame_count": "frame_count",
        }
        order_col = allowed_sorts.get(sort_by, "last_seen_utc")
        order_dir = "ASC" if sort_dir.lower() == "asc" else "DESC"

        where = ["1=1"]
        params: list[Any] = []
        if camera_id:
            where.append("camera_id = ?")
            params.append(camera_id)
        if class_name:
            where.append("class_name = ?")
            params.append(class_name)
        if identity_status:
            where.append("identity_status = ?")
            params.append(identity_status)
        if person_id:
            where.append("matched_person_id = ?")
            params.append(person_id)
        if min_confidence is not None:
            where.append("confidence >= ?")
            params.append(float(min_confidence))
        if since_utc:
            where.append("last_seen_utc >= ?")
            params.append(since_utc)
        if until_utc:
            where.append("first_seen_utc <= ?")
            params.append(until_utc)
        if search:
            like = f"%{search.strip()}%"
            where.append("(class_name LIKE ? OR display_name LIKE ? OR camera_id LIKE ?)")
            params.extend([like, like, like])

        where_sql = " AND ".join(where)
        with self._lock:
            total = int(
                self._conn.execute(
                    f"SELECT COUNT(*) AS cnt FROM detection_events WHERE {where_sql}",
                    params,
                ).fetchone()["cnt"]
            )
            rows = self._conn.execute(
                f"""
                SELECT payload_json, crop_path, scene_path FROM detection_events
                WHERE {where_sql}
                ORDER BY {order_col} {order_dir}
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()

        records: list[DetectionLogRecord] = []
        for row in rows:
            rec = DetectionLogRecord.model_validate_json(row["payload_json"])
            has_crop = bool(row["crop_path"] and Path(row["crop_path"]).is_file())
            has_scene = bool(row["scene_path"] and Path(row["scene_path"]).is_file())
            if rec.has_crop != has_crop or rec.has_scene != has_scene:
                rec = rec.model_copy(update={"has_crop": has_crop, "has_scene": has_scene})
            records.append(rec)
        return records, total

    def get_detection_scene_path(self, event_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT scene_path FROM detection_events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
        return str(row["scene_path"]) if row and row["scene_path"] else None

    def get_detection_event_raw(
        self,
        event_id: str,
    ) -> tuple[DetectionLogRecord, str | None, bytes | None, int | None] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT payload_json, crop_path, encrypted_embedding, embedding_dim
                FROM detection_events WHERE event_id = ?
                """,
                (event_id,),
            ).fetchone()
        if row is None:
            return None
        rec = DetectionLogRecord.model_validate_json(row["payload_json"])
        blob = bytes(row["encrypted_embedding"]) if row["encrypted_embedding"] is not None else None
        dim = int(row["embedding_dim"]) if row["embedding_dim"] is not None else None
        return (rec, row["crop_path"], blob, dim)

    def find_similar_detections(
        self,
        event_id: str,
        encryptor: EmbeddingEncryptor,
        *,
        min_similarity: float = 0.65,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        """Search past person embeddings for recurring appearances of an unknown person."""
        raw = self.get_detection_event_raw(event_id)
        if raw is None or raw[2] is None:
            return []
        _, _, q_blob, q_dim = raw
        q_vec = encryptor.decrypt_vector(
            q_blob, expected_dim=q_dim, aad=f"det:{event_id}".encode()
        )
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm <= 1e-12:
            return []

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT event_id, payload_json, encrypted_embedding, embedding_dim
                FROM detection_events
                WHERE encrypted_embedding IS NOT NULL AND event_id != ?
                ORDER BY last_seen_utc DESC
                LIMIT 500
                """,
                (event_id,),
            ).fetchall()

        matches: list[dict[str, Any]] = []
        for row in rows:
            other_id = str(row["event_id"])
            try:
                other_vec = encryptor.decrypt_vector(
                    bytes(row["encrypted_embedding"]),
                    expected_dim=int(row["embedding_dim"]) if row["embedding_dim"] else None,
                    aad=f"det:{other_id}".encode(),
                )
            except Exception:  # noqa: BLE001
                continue
            if other_vec.size != q_vec.size:
                continue
            denom = q_norm * float(np.linalg.norm(other_vec))
            if denom > 1e-12:
                sim = float(np.clip(float(np.dot(q_vec, other_vec)) / denom, -1.0, 1.0))
            else:
                sim = 0.0
            if sim >= min_similarity:
                rec = DetectionLogRecord.model_validate_json(row["payload_json"])
                matches.append(
                    {
                        "event": rec.model_dump(mode="json"),
                        "similarity": round(sim, 4),
                        "metric": "cosine_similarity",
                    }
                )
        matches.sort(key=lambda m: m["similarity"], reverse=True)
        return matches[:limit]

    def update_detection_identity(
        self,
        event_id: str,
        person_id: str,
        display_name: str,
        actor: str = "local-operator",
    ) -> DetectionLogRecord | None:
        raw = self.get_detection_event_raw(event_id)
        if raw is None:
            return None
        rec = raw[0].model_copy(
            update={
                "identity_status": "matched",
                "matched_person_id": person_id,
                "display_name": display_name,
            }
        )
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    UPDATE detection_events
                    SET identity_status = 'matched',
                        matched_person_id = ?,
                        display_name = ?,
                        payload_json = ?
                    WHERE event_id = ?
                    """,
                    (person_id, display_name, rec.model_dump_json(), event_id),
                )
                self._append_audit_unlocked(
                    actor=actor,
                    action="manual_identify_detection",
                    resource_type="detection_event",
                    resource_id=event_id,
                    details={"person_id": person_id, "display_name": display_name},
                )
        return rec

    def delete_detection_event(self, event_id: str, actor: str = "admin") -> bool:
        raw = self.get_detection_event_raw(event_id)
        if raw is None:
            return False
        crop_path = raw[1]
        scene_path = self.get_detection_scene_path(event_id)
        with self._lock:
            with self._conn:
                cur = self._conn.execute(
                    "DELETE FROM detection_events WHERE event_id = ?",
                    (event_id,),
                )
                deleted = cur.rowcount > 0
                if deleted:
                    self._append_audit_unlocked(
                        actor=actor,
                        action="delete_detection_event",
                        resource_type="detection_event",
                        resource_id=event_id,
                        details={},
                    )
        if deleted:
            for p in (crop_path, scene_path):
                if p:
                    try:
                        Path(p).unlink(missing_ok=True)
                    except OSError:
                        pass
        return deleted

    # --- Verification Queue (Daily Appearance Updates & Unknown Persons) ---

    def submit_verification_candidate(
        self,
        candidate: VerificationCandidate,
        *,
        crop_path: str,
        encrypted_embedding: bytes | None,
        embedding_dim: int | None,
        max_per_group: int = 3,
    ) -> bool:
        """Keep only the top max_per_group highest-quality pending shots per group & day."""
        evicted_crop: str | None = None
        with self._lock:
            with self._conn:
                existing = self._conn.execute(
                    """
                    SELECT candidate_id, quality_score, crop_path
                    FROM verification_candidates
                    WHERE status = 'pending'
                      AND candidate_type = ?
                      AND group_key = ?
                      AND captured_date = ?
                    ORDER BY quality_score ASC, captured_utc ASC
                    """,
                    (candidate.candidate_type, candidate.group_key, candidate.captured_date),
                ).fetchall()

                if len(existing) >= max_per_group:
                    worst = existing[0]
                    if candidate.quality_score <= float(worst["quality_score"]) + 0.01:
                        return False
                    evicted_crop = str(worst["crop_path"])
                    self._conn.execute(
                        "DELETE FROM verification_candidates WHERE candidate_id = ?",
                        (worst["candidate_id"],),
                    )

                self._conn.execute(
                    """
                    INSERT INTO verification_candidates (
                        candidate_id, candidate_type, group_key, person_id, display_name,
                        camera_id, event_id, captured_date, captured_utc, quality_score,
                        sharpness, has_face, face_score, status, crop_path,
                        encrypted_embedding, embedding_dim
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        candidate.candidate_id,
                        candidate.candidate_type,
                        candidate.group_key,
                        candidate.person_id,
                        candidate.display_name,
                        candidate.camera_id,
                        candidate.event_id,
                        candidate.captured_date,
                        candidate.captured_utc.isoformat(),
                        float(candidate.quality_score),
                        float(candidate.sharpness),
                        1 if candidate.has_face else 0,
                        float(candidate.face_score),
                        candidate.status,
                        crop_path,
                        encrypted_embedding,
                        embedding_dim,
                    ),
                )
        if evicted_crop:
            try:
                Path(evicted_crop).unlink(missing_ok=True)
            except OSError:
                pass
        return True

    def list_verification_candidates(
        self,
        *,
        status: str = "pending",
        candidate_type: str | None = None,
    ) -> list[VerificationCandidate]:
        sql = "SELECT * FROM verification_candidates WHERE status = ?"
        params: list[Any] = [status]
        if candidate_type:
            sql += " AND candidate_type = ?"
            params.append(candidate_type)
        sql += " ORDER BY captured_date DESC, quality_score DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [
            VerificationCandidate(
                candidate_id=str(r["candidate_id"]),
                candidate_type=r["candidate_type"],
                group_key=str(r["group_key"]),
                person_id=r["person_id"],
                display_name=str(r["display_name"]),
                camera_id=str(r["camera_id"]),
                event_id=r["event_id"],
                captured_date=str(r["captured_date"]),
                captured_utc=datetime.fromisoformat(str(r["captured_utc"])),
                quality_score=float(r["quality_score"]),
                sharpness=float(r["sharpness"]),
                has_face=bool(r["has_face"]),
                face_score=float(r["face_score"]),
                status=r["status"],
                has_crop=bool(r["crop_path"] and Path(r["crop_path"]).is_file()),
            )
            for r in rows
        ]

    def get_verification_candidate_raw(
        self,
        candidate_id: str,
    ) -> tuple[VerificationCandidate, str, bytes | None, int | None] | None:
        with self._lock:
            r = self._conn.execute(
                "SELECT * FROM verification_candidates WHERE candidate_id = ?",
                (candidate_id,),
            ).fetchone()
        if r is None:
            return None
        cand = VerificationCandidate(
            candidate_id=str(r["candidate_id"]),
            candidate_type=r["candidate_type"],
            group_key=str(r["group_key"]),
            person_id=r["person_id"],
            display_name=str(r["display_name"]),
            camera_id=str(r["camera_id"]),
            event_id=r["event_id"],
            captured_date=str(r["captured_date"]),
            captured_utc=datetime.fromisoformat(str(r["captured_utc"])),
            quality_score=float(r["quality_score"]),
            sharpness=float(r["sharpness"]),
            has_face=bool(r["has_face"]),
            face_score=float(r["face_score"]),
            status=r["status"],
            has_crop=bool(r["crop_path"] and Path(r["crop_path"]).is_file()),
        )
        blob = bytes(r["encrypted_embedding"]) if r["encrypted_embedding"] is not None else None
        dim = int(r["embedding_dim"]) if r["embedding_dim"] is not None else None
        return (cand, str(r["crop_path"]), blob, dim)

    def set_verification_candidate_status(
        self,
        candidate_id: str,
        status: Literal["pending", "approved", "dismissed"],
        actor: str = "local-operator",
    ) -> bool:
        with self._lock:
            with self._conn:
                cur = self._conn.execute(
                    "UPDATE verification_candidates SET status = ? WHERE candidate_id = ?",
                    (status, candidate_id),
                )
                updated = cur.rowcount > 0
                if updated:
                    self._append_audit_unlocked(
                        actor=actor,
                        action=f"verification_{status}",
                        resource_type="verification_candidate",
                        resource_id=candidate_id,
                        details={},
                    )
        return updated

    def dismiss_verification_group(
        self,
        candidate_type: str,
        group_key: str,
        captured_date: str | None = None,
        actor: str = "local-operator",
    ) -> int:
        sql = (
            "UPDATE verification_candidates SET status = 'dismissed' "
            "WHERE status = 'pending' AND candidate_type = ? AND group_key = ?"
        )
        params: list[Any] = [candidate_type, group_key]
        if captured_date:
            sql += " AND captured_date = ?"
            params.append(captured_date)
        with self._lock:
            with self._conn:
                cur = self._conn.execute(sql, params)
                cnt = int(cur.rowcount)
                if cnt > 0:
                    self._append_audit_unlocked(
                        actor=actor,
                        action="verification_dismiss_group",
                        resource_type="verification_group",
                        resource_id=group_key,
                        details={"candidate_type": candidate_type, "count": cnt},
                    )
        return cnt

    # --- Admin Password Credentials ---

    def get_admin_credentials(self) -> tuple[str, str, int] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT salt_hex, hash_hex, iterations FROM admin_auth WHERE id = 1"
            ).fetchone()
        if row is None:
            return None
        return (str(row["salt_hex"]), str(row["hash_hex"]), int(row["iterations"]))

    def set_admin_credentials(
        self,
        salt_hex: str,
        hash_hex: str,
        iterations: int,
        actor: str = "admin",
    ) -> None:
        now_iso = utc_now().isoformat()
        with self._lock:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO admin_auth (id, salt_hex, hash_hex, iterations, updated_at_utc)
                    VALUES (1, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        salt_hex = excluded.salt_hex,
                        hash_hex = excluded.hash_hex,
                        iterations = excluded.iterations,
                        updated_at_utc = excluded.updated_at_utc
                    """,
                    (salt_hex, hash_hex, iterations, now_iso),
                )
                self._append_audit_unlocked(
                    actor=actor,
                    action="set_admin_password",
                    resource_type="admin_auth",
                    resource_id="admin",
                    details={"iterations": iterations},
                )

    def prune_expired(
        self,
        now_utc: datetime | None = None,
        alert_retention_days: int = 30,
        actor: str = "retention_job",
    ) -> dict[str, int]:
        """Delete expired persons (cascading embeddings) and old alerts; never prune audit_log."""
        now = now_utc or utc_now()
        now_iso = now.isoformat()
        alert_cutoff_iso = (now - timedelta(days=alert_retention_days)).isoformat()

        with self._lock:
            with self._conn:
                emb_before = self._conn.execute(
                    """
                    SELECT COUNT(*) AS cnt FROM face_embeddings
                    WHERE person_id IN (
                        SELECT person_id FROM persons
                        WHERE expires_at_utc IS NOT NULL AND expires_at_utc <= ?
                    )
                    """,
                    (now_iso,),
                ).fetchone()["cnt"]

                person_cur = self._conn.execute(
                    """
                    DELETE FROM persons
                    WHERE expires_at_utc IS NOT NULL AND expires_at_utc <= ?
                    """,
                    (now_iso,),
                )
                alert_cur = self._conn.execute(
                    "DELETE FROM alerts WHERE created_at_utc <= ?",
                    (alert_cutoff_iso,),
                )
                counts = {
                    "persons_deleted": int(person_cur.rowcount),
                    "embeddings_deleted": int(emb_before),
                    "alerts_deleted": int(alert_cur.rowcount),
                }
                self._append_audit_unlocked(
                    actor=actor,
                    action="prune_expired",
                    resource_type="retention",
                    resource_id="ttl_cleanup",
                    details=counts,
                    event_utc=now,
                )
        return counts
