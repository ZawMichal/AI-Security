"""Integration tests for FastAPI REST, snapshot, zones, alerts, and WebSocket endpoints."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from multi_ai_sec.api.app import create_app
from multi_ai_sec.core.config import AppConfig, CameraConfig, StorageConfig, TrackerConfig


def test_api_rest_snapshot_zones_alerts_and_websocket(tmp_path: Path) -> None:
    cfg = AppConfig(
        profile="dev",
        cameras=[
            CameraConfig(
                camera_id="sim-1",
                name="Sim One",
                source_type="synthetic",
                target_fps=20.0,
                synthetic_targets=2,
            ),
            CameraConfig(
                camera_id="sim-2",
                name="Sim Two",
                source_type="synthetic",
                target_fps=20.0,
                synthetic_targets=1,
            ),
        ],
        tracker=TrackerConfig(iou_threshold=0.2, max_age_frames=5, min_hits=2),
        storage=StorageConfig(db_path=tmp_path / "api.db"),
    )
    app = create_app(cfg)

    with TestClient(app) as client:
        health_res = client.get("/api/health")
        assert health_res.status_code == 200
        assert health_res.json()["cameras"] == 2

        cams_res = client.get("/api/cameras")
        assert cams_res.status_code == 200
        assert len(cams_res.json()) == 2

        # Poll snapshot until JPEG arrives
        snap_res = None
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            res = client.get("/api/cameras/sim-1/snapshot.jpg")
            if res.status_code == 200:
                snap_res = res
                break
            time.sleep(0.05)
        assert snap_res is not None
        assert snap_res.headers["content-type"] == "image/jpeg"
        assert snap_res.content.startswith(b"\xff\xd8")

        # Save a full-frame critical zone on sim-1
        zone_payload = [
            {
                "zone_id": "z-full",
                "name": "Full View",
                "camera_id": "sim-1",
                "polygon": [
                    {"x": 0.0, "y": 0.0},
                    {"x": 1.0, "y": 0.0},
                    {"x": 1.0, "y": 1.0},
                    {"x": 0.0, "y": 1.0},
                ],
                "severity": "critical",
                "enabled": True,
                "target_classes": [],
            }
        ]
        put_res = client.put("/api/cameras/sim-1/zones", json=zone_payload)
        assert put_res.status_code == 200
        assert len(put_res.json()) == 1

        get_zones_res = client.get("/api/zones", params={"camera_id": "sim-1"})
        assert get_zones_res.status_code == 200
        assert len(get_zones_res.json()) == 1

        # Wait for zone_entry alert to trigger from synthetic targets
        alerts = []
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            res = client.get("/api/alerts")
            assert res.status_code == 200
            alerts = res.json()
            if alerts:
                break
            time.sleep(0.05)
        assert len(alerts) >= 1

        alert_id = alerts[0]["alert_id"]
        ack_res = client.post(f"/api/alerts/{alert_id}/ack")
        assert ack_res.status_code == 200
        assert ack_res.json()["acknowledged"] is True

        missing_ack = client.post("/api/alerts/does-not-exist/ack")
        assert missing_ack.status_code == 404

        with client.websocket_connect("/api/ws") as ws:
            hello = ws.receive_json()
            assert hello["type"] == "hello"
            assert len(hello["cameras"]) == 2

            saw_frame = False
            for _ in range(50):
                msg = ws.receive_json()
                if msg.get("type") == "frame":
                    saw_frame = True
                    break
            assert saw_frame is True


def test_api_zero_cameras_and_dynamic_camera_lifecycle(tmp_path: Path) -> None:
    db_path = tmp_path / "dynamic.db"
    cfg = AppConfig(
        profile="dev",
        cameras=[],
        storage=StorageConfig(db_path=db_path),
    )
    app = create_app(cfg)

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        h_json = health.json()
        assert h_json["cameras"] == 0
        assert h_json["detector_name"]

        assert client.get("/api/cameras").json() == []

        devices_res = client.get("/api/devices/cameras")
        assert devices_res.status_code == 200
        assert isinstance(devices_res.json(), list)

        # Dynamically add a synthetic demo camera
        add_res = client.post(
            "/api/cameras",
            json={
                "camera_id": "dyn-sim-1",
                "name": "Dynamic Demo",
                "source_type": "synthetic",
                "target_fps": 20.0,
                "synthetic_targets": 2,
                "enabled": True,
            },
        )
        assert add_res.status_code == 201
        assert add_res.json()["camera_id"] == "dyn-sim-1"

        # Wait for snapshot
        snap_ok = False
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            res = client.get("/api/cameras/dyn-sim-1/snapshot.jpg")
            if res.status_code == 200 and res.content.startswith(b"\xff\xd8"):
                snap_ok = True
                break
            time.sleep(0.05)
        assert snap_ok is True

        # Stop and restart camera without deleting
        stop_res = client.post("/api/cameras/dyn-sim-1/stop")
        assert stop_res.status_code == 200
        assert stop_res.json()["enabled"] is False

        start_res = client.post("/api/cameras/dyn-sim-1/start")
        assert start_res.status_code == 200
        assert start_res.json()["enabled"] is True

    # Verify camera persists across app restart
    app2 = create_app(cfg)
    with TestClient(app2) as client2:
        cams = client2.get("/api/cameras").json()
        assert [c["camera_id"] for c in cams] == ["dyn-sim-1"]

        del_res = client2.delete("/api/cameras/dyn-sim-1")
        assert del_res.status_code == 200
        assert client2.get("/api/cameras").json() == []


def test_api_settings_models_classes_people_policies_logs_and_admin_auth(tmp_path: Path) -> None:
    cfg = AppConfig(
        profile="dev",
        cameras=[
            CameraConfig(
                camera_id="sim-log",
                name="Log Cam",
                source_type="synthetic",
                target_fps=20.0,
                synthetic_targets=1,
            )
        ],
        tracker=TrackerConfig(iou_threshold=0.2, max_age_frames=5, min_hits=2),
        storage=StorageConfig(db_path=tmp_path / "full.db"),
    )
    app = create_app(cfg)

    with TestClient(app) as client:
        # Classes (80 COCO labels), models, hardware, and settings
        classes = client.get("/api/classes").json()
        assert len(classes) == 80
        assert "person" in classes and "car" in classes

        models = client.get("/api/models").json()
        assert any(m["kind"] == "mock" for m in models)

        hw = client.get("/api/hardware").json()
        assert "available_providers" in hw and "cuda_ready" in hw

        cur_settings = client.get("/api/settings").json()
        cur_settings["detector_kind"] = "mock"
        cur_settings["model_path"] = None
        cur_settings["confidence_threshold"] = 0.5
        cur_settings["top_k_labels"] = 2
        saved_settings = client.put("/api/settings", json=cur_settings)
        assert saved_settings.status_code == 200
        assert saved_settings.json()["top_k_labels"] == 2

        # Enroll a known person & add global object watchlist rule
        person_res = client.post(
            "/api/persons",
            json={"display_name": "Alice", "list_type": "allowlist", "consent_note": "staff"},
        )
        assert person_res.status_code == 201
        person_id = person_res.json()["person_id"]

        pol_res = client.post(
            "/api/policies",
            json={
                "scope": "global",
                "entity_type": "object",
                "entity_id": "knife",
                "entity_name": "knife",
                "list_type": "watchlist",
                "severity": "critical",
            },
        )
        assert pol_res.status_code == 201
        assert len(client.get("/api/policies").json()) >= 2

        # Wait for persistent detection log row from synthetic camera
        det_items = []
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            res = client.get("/api/detections")
            assert res.status_code == 200
            det_items = res.json()["items"]
            if det_items:
                break
            time.sleep(0.05)
        assert len(det_items) >= 1
        event_id = det_items[0]["event_id"]

        # CSV spreadsheet export
        csv_res = client.get("/api/detections/export.csv")
        assert csv_res.status_code == 200
        assert "text/csv" in csv_res.headers["content-type"]
        assert "event_id,first_seen_utc" in csv_res.text

        # Manual identification of logged detection
        id_res = client.post(
            f"/api/detections/{event_id}/identify",
            json={"person_id": person_id},
        )
        assert id_res.status_code == 200
        assert id_res.json()["event"]["matched_person_id"] == person_id

        # Enable admin password and verify destructive deletes require X-Admin-Token
        setup_res = client.post("/api/auth/setup", json={"new_password": "admin-pass"})
        assert setup_res.status_code == 200
        token = setup_res.json()["token"]

        assert client.delete(f"/api/persons/{person_id}").status_code == 403
        assert client.delete(f"/api/detections/{event_id}").status_code == 403

        headers = {"X-Admin-Token": token}
        assert client.delete(f"/api/detections/{event_id}", headers=headers).status_code == 200
        assert client.delete(f"/api/persons/{person_id}", headers=headers).status_code == 200
