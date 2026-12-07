"""Tests for rolling templates, daily verification queue, WebM clip recorder, and API endpoints."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from multi_ai_sec.api.app import create_app
from multi_ai_sec.capture.recorder import RollingClipRecorder
from multi_ai_sec.core.config import AppConfig, CameraConfig, StorageConfig, TrackerConfig
from multi_ai_sec.core.schemas import VerificationCandidate
from multi_ai_sec.core.time import utc_now
from multi_ai_sec.identity.face import FaceAnalyzer
from multi_ai_sec.storage.crypto import EmbeddingEncryptor, generate_embedding_key
from multi_ai_sec.storage.database import SQLiteStore


def test_rolling_templates_and_verification_top_k_queue(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "verif.db")
    enc = EmbeddingEncryptor(generate_embedding_key())
    try:
        store.enroll_person("p-1", "John", list_type="allowlist")
        assert store.person_has_template_on_date("p-1", "2026-12-07") is False

        # Add 4 embeddings with max_templates_per_person=3 -> lowest quality evicted
        for idx, q in enumerate([0.40, 0.85, 0.70, 0.92]):
            vec = np.full(16, idx + 1.0, dtype=np.float32)
            store.add_embedding(
                "p-1",
                vec,
                "sface-2021dec",
                enc,
                quality_score=q,
                captured_date="2026-12-07",
                max_templates_per_person=3,
            )

        assert store.person_has_template_on_date("p-1", "2026-12-07") is True
        tpls = store.list_person_templates("p-1")
        assert len(tpls) == 3
        assert sorted(t["quality_score"] for t in tpls) == [0.7, 0.85, 0.92]

        # Verification queue keeps only top 2 best-quality candidates when max_per_group=2
        now = utc_now()
        for cid, q in [("vc-1", 0.50), ("vc-2", 0.80), ("vc-3", 0.30), ("vc-4", 0.95)]:
            crop = tmp_path / f"{cid}.jpg"
            crop.write_bytes(b"\xff\xd8\xff\xd9")
            vec = np.ones(16, dtype=np.float32)
            cand = VerificationCandidate(
                candidate_id=cid,
                candidate_type="unknown_person",
                group_key="ev-100",
                camera_id="cam-1",
                event_id="ev-100",
                captured_date="2026-12-07",
                captured_utc=now,
                quality_score=q,
                sharpness=100.0,
                has_face=True,
                face_score=0.9,
            )
            store.submit_verification_candidate(
                cand,
                crop_path=str(crop),
                encrypted_embedding=enc.encrypt_vector(vec, aad=f"vc:{cid}".encode()),
                embedding_dim=16,
                max_per_group=2,
            )

        pending = store.list_verification_candidates(status="pending")
        assert [c.candidate_id for c in pending] == ["vc-4", "vc-2"]
        assert store.verify_audit_chain() is True
    finally:
        store.close()


def test_rolling_clip_recorder_writes_and_finalizes_webm(tmp_path: Path) -> None:
    rec = RollingClipRecorder(tmp_path / "recs", segment_seconds=30.0, max_width=320)
    try:
        info = None
        for i in range(6):
            frame = np.full((240, 320, 3), i * 35, dtype=np.uint8)
            info = rec.write_frame("cam-1", frame, fps=10.0)
        assert info is not None
        rec_id, offset_s = info
        assert offset_s >= 0.4

        path = rec.get_recording_path(rec_id)
        assert path is not None
        assert path.is_file()
        assert path.stat().st_size > 0
    finally:
        rec.close_all()


def test_face_analyzer_and_api_verification_and_clip_playback(tmp_path: Path) -> None:
    analyzer = FaceAnalyzer()
    sample_crop = np.random.default_rng(1).integers(0, 255, size=(120, 80, 3), dtype=np.uint8)
    assessment = analyzer.analyze_person_crop(sample_crop)
    assert 0.0 <= assessment.quality_score <= 1.0

    cfg = AppConfig(
        profile="dev",
        cameras=[
            CameraConfig(
                camera_id="sim-rec",
                name="Recorded Sim",
                source_type="synthetic",
                target_fps=15.0,
                synthetic_targets=1,
            )
        ],
        tracker=TrackerConfig(iou_threshold=0.2, max_age_frames=5, min_hits=2),
        storage=StorageConfig(db_path=tmp_path / "verif_api.db"),
    )
    app = create_app(cfg)

    with TestClient(app) as client:
        # Wait for a logged detection with scene snapshot and WebM recording_id
        det = None
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            res = client.get("/api/detections")
            items = res.json()["items"]
            if items and items[0]["has_scene"] and items[0]["recording_id"]:
                det = items[0]
                break
            time.sleep(0.05)

        assert det is not None
        scene_res = client.get(f"/api/detections/{det['event_id']}/scene.jpg")
        assert scene_res.status_code == 200
        assert scene_res.content.startswith(b"\xff\xd8")

        clip_res = client.get(f"/api/recordings/{det['recording_id']}")
        assert clip_res.status_code == 200
        assert "video/webm" in clip_res.headers["content-type"]

        # Seed a pending verification candidate directly via app.state.store and approve via API
        store = app.state.store
        enc = app.state.encryptor
        crop_file = tmp_path / "vc_api.jpg"
        crop_file.write_bytes(b"\xff\xd8\xff\xd9")
        vec = np.ones(128, dtype=np.float32)
        vec /= np.linalg.norm(vec)
        cand = VerificationCandidate(
            candidate_id="vc-api-1",
            candidate_type="unknown_person",
            group_key="grp-api",
            camera_id="sim-rec",
            event_id=det["event_id"],
            captured_date="2026-12-07",
            captured_utc=utc_now(),
            quality_score=0.9,
            sharpness=120.0,
            has_face=True,
            face_score=0.95,
        )
        store.submit_verification_candidate(
            cand,
            crop_path=str(crop_file),
            encrypted_embedding=enc.encrypt_vector(vec, aad=b"vc:vc-api-1"),
            embedding_dim=128,
            max_per_group=3,
        )

        q_res = client.get("/api/verification/candidates")
        assert q_res.status_code == 200
        assert q_res.json()["total_candidates"] >= 1

        app_res = client.post(
            "/api/verification/approve",
            json={
                "candidate_ids": ["vc-api-1"],
                "candidate_type": "unknown_person",
                "group_key": "grp-api",
                "captured_date": "2026-12-07",
                "display_name": "Verified John",
                "list_type": "allowlist",
            },
        )
        assert app_res.status_code == 200
        assert app_res.json()["enrolled"] == 1
        pid = app_res.json()["person"]["person_id"]

        tpl_res = client.get(f"/api/persons/{pid}/templates")
        assert tpl_res.status_code == 200
        assert len(tpl_res.json()) == 1
