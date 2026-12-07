"""FastAPI application serving REST, WebSocket live metadata, MJPEG preview, and UI."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from multi_ai_sec.alerts.engine import AlertEngine
from multi_ai_sec.api.auth import AdminAuthManager
from multi_ai_sec.api.hub import EventHub
from multi_ai_sec.api.preview import PreviewStore
from multi_ai_sec.api.routes_manage import build_management_router
from multi_ai_sec.capture.recorder import RollingClipRecorder
from multi_ai_sec.capture.sources import discover_local_cameras
from multi_ai_sec.core.config import AppConfig, CameraBackend, CameraConfig
from multi_ai_sec.core.protocols import CameraSource, ObjectDetector
from multi_ai_sec.core.schemas import (
    AlertEvent,
    DetectionLogRecord,
    RuntimeSettings,
    VerificationCandidate,
    Zone,
)
from multi_ai_sec.core.time import monotonic_s
from multi_ai_sec.identity.embedder import create_default_embedder
from multi_ai_sec.identity.matcher import IdentityMatcherEngine
from multi_ai_sec.pipeline.orchestrator import (
    CameraPipelineResult,
    MultiCameraOrchestrator,
    _encode_crop_jpeg,
)
from multi_ai_sec.storage.crypto import load_or_create_local_encryptor
from multi_ai_sec.storage.database import SQLiteStore
from multi_ai_sec.storage.permissions import restrict_file_permissions


def _build_camera_list(orchestrator: MultiCameraOrchestrator) -> list[dict[str, Any]]:
    cameras: list[dict[str, Any]] = []
    for cam_id, pipeline in orchestrator.pipelines.items():
        cfg = pipeline.camera_cfg
        latest = pipeline.latest_result
        width = latest.width if latest is not None and latest.width > 0 else cfg.width
        height = latest.height if latest is not None and latest.height > 0 else cfg.height
        cameras.append(
            {
                "camera_id": cam_id,
                "name": cfg.name,
                "source_type": cfg.source_type,
                "enabled": cfg.enabled,
                "device_index": cfg.device_index,
                "backend": cfg.backend,
                "uri": cfg.uri,
                "target_fps": cfg.target_fps,
                "width": width,
                "height": height,
                "health": pipeline.summary(),
            }
        )
    return cameras


def create_app(
    config: AppConfig,
    *,
    frontend_dist: Path | None = None,
    detector_factory: Callable[[CameraConfig], ObjectDetector] | None = None,
    source_factory: Callable[[CameraConfig], CameraSource] | None = None,
) -> FastAPI:
    """Create and configure the FastAPI operator backend."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store = SQLiteStore(config.storage.db_path)
        db_dir = Path(config.storage.db_path).parent
        crops_dir = db_dir / "crops"
        scenes_dir = db_dir / "scenes"
        verif_dir = db_dir / "verification"
        templates_dir = db_dir / "templates"
        for d in (crops_dir, scenes_dir, verif_dir, templates_dir):
            d.mkdir(parents=True, exist_ok=True)
        encryptor = load_or_create_local_encryptor(
            key_file=db_dir / ".embedding_key",
            env_var=config.storage.embedding_key_env,
        )
        auth = AdminAuthManager(store)
        hub = EventHub()
        preview_store = PreviewStore()
        embedder = create_default_embedder()
        identity_matcher = IdentityMatcherEngine(
            embedder=embedder,
            enrolled=store.load_embeddings(encryptor),
        )
        alert_engine = AlertEngine(
            zones=store.list_zones(),
            cooldown_s=config.alerts.zone_entry_cooldown_s,
            policies=store.list_policies(),
        )
        recorder = RollingClipRecorder(db_dir / "recordings", enabled=True)

        # Load persisted runtime settings or build defaults from AppConfig
        saved_settings = store.get_settings()
        if saved_settings is None:
            saved_settings = RuntimeSettings(
                detector_kind=config.detector.kind,
                model_path=(
                    str(config.detector.model_path).replace("\\", "/")
                    if config.detector.model_path
                    else None
                ),
                confidence_threshold=config.detector.confidence_threshold,
                min_label_confidence=config.detector.confidence_threshold,
            )
        recorder.enabled = saved_settings.recording_enabled

        # Track-to-event state + reappearance merging sessions
        track_events: dict[tuple[str, int], dict[str, Any]] = {}
        recent_sessions: dict[tuple[str, str], dict[str, Any]] = {}
        submitted_samples: set[tuple[str, int, int]] = set()

        def handle_result(result: CameraPipelineResult) -> None:
            if not app.state.runtime_settings.detached_preview and result.preview_jpeg is not None:
                preview_store.update(result.camera_id, result.frame_index, result.preview_jpeg)

            hub.publish(
                {
                    "type": "frame",
                    "camera_id": result.camera_id,
                    "frame_index": result.frame_index,
                    "captured_utc": result.captured_utc.isoformat(),
                    "width": result.width,
                    "height": result.height,
                    "latency_ms": round(result.latency_ms, 3),
                    "detections": [d.model_dump(mode="json") for d in result.detections],
                    "tracks": [t.model_dump(mode="json") for t in result.tracks],
                }
            )

            cur_settings: RuntimeSettings = app.state.runtime_settings
            grace_s = cur_settings.reappear_grace_seconds
            today_str = result.captured_utc.strftime("%Y-%m-%d")

            # Deduplicated persistent detection logging with re-appearance session merging
            for trk in result.tracks:
                key = (result.camera_id, trk.track_id)
                id_status = trk.identity.status if trk.identity is not None else "none"
                matched_pid = trk.identity.matched_person_id if trk.identity is not None else None
                display_name = (
                    trk.identity.display_name
                    if trk.identity is not None
                    else ("Unknown" if trk.class_name == "person" else trk.class_name)
                )
                top_ids = trk.identity.top_k if trk.identity is not None else []

                session = track_events.get(key)
                should_write = False
                if session is None:
                    # Check if same class recently disappeared within reappear_grace_seconds
                    recent_key = (result.camera_id, trk.class_name)
                    prev_recent = recent_sessions.get(recent_key)
                    can_merge = False
                    if prev_recent is not None:
                        gap_s = (result.captured_utc - prev_recent["last_seen_utc"]).total_seconds()
                        prev_pid = prev_recent["matched_person_id"]
                        same_or_unknown = (
                            prev_pid == matched_pid or prev_pid is None or matched_pid is None
                        )
                        if 0.0 <= gap_s <= grace_s and same_or_unknown:
                            can_merge = True

                    if can_merge and prev_recent is not None:
                        session = dict(prev_recent)
                        session["last_logged_frame"] = result.frame_index - 100
                    else:
                        session = {
                            "event_id": uuid.uuid4().hex[:16],
                            "first_seen_utc": result.captured_utc,
                            "last_seen_utc": result.captured_utc,
                            "last_logged_frame": -100,
                            "prev_id_status": id_status,
                            "matched_person_id": matched_pid,
                            "peak_conf": trk.confidence,
                            "total_frames": 0,
                            "recording_id": result.recording_id,
                            "recording_offset_s": result.recording_offset_s,
                            "scene_saved": False,
                            "crop_saved": False,
                        }
                    track_events[key] = session
                    should_write = True
                else:
                    if (
                        (result.frame_index - session["last_logged_frame"]) >= 12
                        or session["prev_id_status"] != id_status
                        or trk.confidence > session["peak_conf"] + 0.08
                    ):
                        should_write = True

                session["last_seen_utc"] = result.captured_utc
                session["total_frames"] = int(session["total_frames"]) + 1
                if matched_pid:
                    session["matched_person_id"] = matched_pid
                recent_sessions[(result.camera_id, trk.class_name)] = session
                event_id = str(session["event_id"])

                if should_write:
                    crop_path_str: str | None = None
                    crop_jpg = result.track_crops.get(trk.track_id)
                    if crop_jpg is not None:
                        cpath = crops_dir / f"{event_id}.jpg"
                        if not session["crop_saved"] or trk.confidence > session["peak_conf"]:
                            cpath.write_bytes(crop_jpg)
                            restrict_file_permissions(cpath)
                            session["crop_saved"] = True
                        crop_path_str = str(cpath)

                    # Save 1 full-frame scene snapshot + low-threshold raw detections (not 300!)
                    scene_path_str: str | None = None
                    if result.preview_jpeg is not None:
                        spath = scenes_dir / f"{event_id}.jpg"
                        if not session["scene_saved"] or trk.confidence > session["peak_conf"]:
                            spath.write_bytes(result.preview_jpeg)
                            restrict_file_permissions(spath)
                            session["scene_saved"] = True
                        scene_path_str = str(spath)

                    if trk.confidence > session["peak_conf"]:
                        session["peak_conf"] = trk.confidence

                    enc_blob: bytes | None = None
                    emb_dim: int | None = None
                    if trk.class_name == "person":
                        vec = identity_matcher.get_track_embedding(result.camera_id, trk.track_id)
                        if vec is not None:
                            enc_blob = encryptor.encrypt_vector(
                                vec, aad=f"det:{event_id}".encode()
                            )
                            emb_dim = int(vec.size)

                    duration_s = max(
                        0.0,
                        (result.captured_utc - session["first_seen_utc"]).total_seconds(),
                    )
                    log_rec = DetectionLogRecord(
                        event_id=event_id,
                        camera_id=result.camera_id,
                        track_id=trk.track_id,
                        class_name=trk.class_name,
                        confidence=float(session["peak_conf"]),
                        top_k_classes=trk.top_k_classes,
                        identity_status=id_status,
                        matched_person_id=session["matched_person_id"],
                        display_name=display_name,
                        top_k_identities=top_ids,
                        first_seen_utc=session["first_seen_utc"],
                        last_seen_utc=result.captured_utc,
                        duration_seconds=round(duration_s, 2),
                        frame_count=int(session["total_frames"]),
                        has_crop=bool(session["crop_saved"]),
                        has_scene=bool(session["scene_saved"]),
                        raw_detections=result.raw_detections,
                        recording_id=session["recording_id"],
                        recording_offset_s=float(session["recording_offset_s"]),
                    )
                    store.upsert_detection_event(
                        log_rec,
                        crop_path=crop_path_str,
                        scene_path=scene_path_str,
                        encrypted_embedding=enc_blob,
                        embedding_dim=emb_dim,
                    )
                    session["last_logged_frame"] = result.frame_index
                    session["prev_id_status"] = id_status

                # Feed best clear face shots into daily appearance / unknown verification queue
                if trk.class_name == "person" and cur_settings.identity_enabled:
                    samples = identity_matcher.get_best_track_samples(
                        result.camera_id, trk.track_id
                    )
                    for sample in samples:
                        s_key = (result.camera_id, trk.track_id, sample.frame_index)
                        if s_key in submitted_samples:
                            continue
                        if sample.quality_score < cur_settings.min_face_quality:
                            continue
                        submitted_samples.add(s_key)

                        if id_status == "matched" and matched_pid:
                            if store.person_has_template_on_date(matched_pid, today_str):
                                continue
                            cand_type = "daily_update"
                            group_key = matched_pid
                            cand_name = display_name
                        elif id_status == "unknown":
                            cand_type = "unknown_person"
                            group_key = event_id
                            cand_name = "Unknown"
                        else:
                            continue

                        jpg = _encode_crop_jpeg(sample.crop_bgr, max_dim=320)
                        if jpg is None:
                            continue
                        cand_id = f"vc-{uuid.uuid4().hex[:12]}"
                        vpath = verif_dir / f"{cand_id}.jpg"
                        vpath.write_bytes(jpg)
                        restrict_file_permissions(vpath)
                        v_blob = encryptor.encrypt_vector(
                            sample.embedding, aad=f"vc:{cand_id}".encode()
                        )
                        cand = VerificationCandidate(
                            candidate_id=cand_id,
                            candidate_type=cand_type,  # type: ignore[arg-type]
                            group_key=group_key,
                            person_id=matched_pid if cand_type == "daily_update" else None,
                            display_name=cand_name,
                            camera_id=result.camera_id,
                            event_id=event_id,
                            captured_date=today_str,
                            captured_utc=result.captured_utc,
                            quality_score=sample.quality_score,
                            sharpness=sample.sharpness,
                            has_face=sample.has_face,
                            face_score=sample.face_score,
                            status="pending",
                            has_crop=True,
                        )
                        kept = store.submit_verification_candidate(
                            cand,
                            crop_path=str(vpath),
                            encrypted_embedding=v_blob,
                            embedding_dim=int(sample.embedding.size),
                            max_per_group=cur_settings.daily_best_candidates_limit,
                        )
                        if not kept:
                            vpath.unlink(missing_ok=True)

            emitted = alert_engine.process(result.camera_id, result.tracks, monotonic_s())
            for alert in emitted:
                store.save_alert(alert)
                hub.publish({"type": "alert", "alert": alert.model_dump(mode="json")})

        orchestrator = MultiCameraOrchestrator(
            config,
            detector_factory=detector_factory,
            source_factory=source_factory,
            on_result=handle_result,
            on_preview=preview_store.update,
            identity_matcher=identity_matcher,
            recorder=recorder,
        )

        try:
            orchestrator.apply_runtime_settings(saved_settings)
        except Exception:  # noqa: BLE001
            pass

        # Restore cameras previously added through the UI
        for saved_cam in store.list_cameras():
            if saved_cam.camera_id in orchestrator.pipelines:
                continue
            if config.profile == "prod" and saved_cam.source_type in ("synthetic", "video_file"):
                continue
            orchestrator.add_camera(saved_cam, start=False)

        app.state.config = config
        app.state.store = store
        app.state.encryptor = encryptor
        app.state.auth = auth
        app.state.identity_matcher = identity_matcher
        app.state.recorder = recorder
        app.state.templates_dir = templates_dir
        app.state.runtime_settings = saved_settings
        app.state.hub = hub
        app.state.preview_store = preview_store
        app.state.alert_engine = alert_engine
        app.state.orchestrator = orchestrator

        await orchestrator.start()

        async def publish_health_loop() -> None:
            while True:
                await asyncio.sleep(1.0)
                hub.publish({"type": "health", "cameras": orchestrator.summary()})

        health_task = asyncio.create_task(publish_health_loop(), name="api-health-broadcast")
        try:
            yield
        finally:
            health_task.cancel()
            try:
                await health_task
            except asyncio.CancelledError:
                pass
            await orchestrator.stop()
            recorder.close_all()
            store.close()

    app = FastAPI(title="Multi_AI_Sec API", version="0.1.0", lifespan=lifespan)
    router = APIRouter(prefix="/api")

    @router.get("/health")
    def get_health(request: Request) -> dict[str, Any]:
        orchestrator: MultiCameraOrchestrator = request.app.state.orchestrator
        return {
            "status": "ok",
            "profile": config.profile,
            "cameras": len(orchestrator.pipelines),
            "detector_name": orchestrator.detector_name,
            "detector_providers": orchestrator.detector_providers,
        }

    @router.get("/devices/cameras")
    async def get_local_camera_devices(
        backend: Annotated[CameraBackend, Query()] = "auto",
        max_index: Annotated[int, Query(ge=1, le=20)] = 6,
    ) -> list[dict[str, Any]]:
        return await asyncio.to_thread(
            discover_local_cameras,
            max_index=max_index,
            backend=backend,
        )

    @router.get("/cameras")
    def get_cameras(request: Request) -> list[dict[str, Any]]:
        orchestrator: MultiCameraOrchestrator = request.app.state.orchestrator
        return _build_camera_list(orchestrator)

    @router.post("/cameras", status_code=201)
    async def post_camera(cam_cfg: CameraConfig, request: Request) -> dict[str, Any]:
        orchestrator: MultiCameraOrchestrator = request.app.state.orchestrator
        store: SQLiteStore = request.app.state.store
        hub: EventHub = request.app.state.hub

        try:
            orchestrator.add_camera(cam_cfg, start=cam_cfg.enabled)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        store.save_camera(cam_cfg, actor="local-operator")
        cameras_list = _build_camera_list(orchestrator)
        hub.publish({"type": "cameras", "cameras": cameras_list})
        for item in cameras_list:
            if item["camera_id"] == cam_cfg.camera_id:
                return item
        raise HTTPException(status_code=500, detail="Camera added but missing from list")

    @router.delete("/cameras/{camera_id}")
    async def delete_camera(camera_id: str, request: Request) -> dict[str, str]:
        orchestrator: MultiCameraOrchestrator = request.app.state.orchestrator
        store: SQLiteStore = request.app.state.store
        preview_store: PreviewStore = request.app.state.preview_store
        hub: EventHub = request.app.state.hub

        removed = await orchestrator.remove_camera(camera_id)
        if not removed:
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")

        preview_store.remove(camera_id)
        store.delete_camera(camera_id, actor="local-operator")
        hub.publish({"type": "cameras", "cameras": _build_camera_list(orchestrator)})
        return {"deleted": camera_id}

    @router.post("/cameras/{camera_id}/start")
    async def start_camera(camera_id: str, request: Request) -> dict[str, Any]:
        orchestrator: MultiCameraOrchestrator = request.app.state.orchestrator
        store: SQLiteStore = request.app.state.store
        hub: EventHub = request.app.state.hub

        if not orchestrator.start_camera(camera_id):
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")
        pipeline = orchestrator.pipelines[camera_id]
        store.save_camera(pipeline.camera_cfg, actor="local-operator")
        cameras_list = _build_camera_list(orchestrator)
        hub.publish({"type": "cameras", "cameras": cameras_list})
        return next(item for item in cameras_list if item["camera_id"] == camera_id)

    @router.post("/cameras/{camera_id}/stop")
    async def stop_camera(camera_id: str, request: Request) -> dict[str, Any]:
        orchestrator: MultiCameraOrchestrator = request.app.state.orchestrator
        store: SQLiteStore = request.app.state.store
        preview_store: PreviewStore = request.app.state.preview_store
        hub: EventHub = request.app.state.hub

        if not await orchestrator.stop_camera(camera_id):
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")
        preview_store.remove(camera_id)
        pipeline = orchestrator.pipelines[camera_id]
        store.save_camera(pipeline.camera_cfg, actor="local-operator")
        cameras_list = _build_camera_list(orchestrator)
        hub.publish({"type": "cameras", "cameras": cameras_list})
        return next(item for item in cameras_list if item["camera_id"] == camera_id)

    @router.get("/cameras/{camera_id}/snapshot.jpg")
    def get_snapshot(camera_id: str, request: Request) -> Response:
        orchestrator: MultiCameraOrchestrator = request.app.state.orchestrator
        if camera_id not in orchestrator.pipelines:
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")
        preview_store: PreviewStore = request.app.state.preview_store
        latest = preview_store.latest(camera_id)
        if latest is None:
            raise HTTPException(status_code=503, detail="No frame available yet")
        _, jpeg = latest
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @router.get("/cameras/{camera_id}/stream.mjpg")
    async def stream_mjpeg(camera_id: str, request: Request) -> StreamingResponse:
        orchestrator: MultiCameraOrchestrator = request.app.state.orchestrator
        if camera_id not in orchestrator.pipelines:
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")
        preview_store: PreviewStore = request.app.state.preview_store

        async def frame_generator() -> AsyncIterator[bytes]:
            last_idx = -1
            while True:
                if await request.is_disconnected():
                    break
                if camera_id not in orchestrator.pipelines:
                    break
                latest = preview_store.latest(camera_id)
                if latest is not None:
                    frame_idx, jpg = latest
                    if frame_idx != last_idx:
                        last_idx = frame_idx
                        header = (
                            f"--frame\r\nContent-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpg)}\r\n\r\n"
                        ).encode("ascii")
                        yield header + jpg + b"\r\n"
                await asyncio.sleep(0.01)

        return StreamingResponse(
            frame_generator(),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-store"},
        )

    @router.get("/zones", response_model=list[Zone])
    def get_zones(
        request: Request,
        camera_id: str | None = Query(default=None),
    ) -> list[Zone]:
        store: SQLiteStore = request.app.state.store
        return store.list_zones(camera_id=camera_id)

    @router.put("/cameras/{camera_id}/zones", response_model=list[Zone])
    async def put_zones(camera_id: str, zones: list[Zone], request: Request) -> list[Zone]:
        orchestrator: MultiCameraOrchestrator = request.app.state.orchestrator
        if camera_id not in orchestrator.pipelines:
            raise HTTPException(status_code=404, detail=f"Unknown camera: {camera_id}")
        normalized = [z.model_copy(update={"camera_id": camera_id}) for z in zones]
        store: SQLiteStore = request.app.state.store
        alert_engine: AlertEngine = request.app.state.alert_engine
        hub: EventHub = request.app.state.hub

        store.replace_zones(camera_id, normalized, actor="local-operator")
        alert_engine.set_zones(camera_id, normalized)
        hub.publish(
            {
                "type": "zones",
                "camera_id": camera_id,
                "zones": [z.model_dump(mode="json") for z in normalized],
            }
        )
        return normalized

    @router.get("/alerts", response_model=list[AlertEvent])
    def get_alerts(
        request: Request,
        camera_id: str | None = Query(default=None),
        limit: int = Query(default=50, ge=1, le=500),
    ) -> list[AlertEvent]:
        store: SQLiteStore = request.app.state.store
        return store.list_alerts(camera_id=camera_id, limit=limit)

    @router.post("/alerts/{alert_id}/ack", response_model=AlertEvent)
    async def post_ack_alert(alert_id: str, request: Request) -> AlertEvent:
        store: SQLiteStore = request.app.state.store
        hub: EventHub = request.app.state.hub
        updated = store.acknowledge_alert(alert_id, actor="local-operator")
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Alert not found: {alert_id}")
        hub.publish({"type": "alert_ack", "alert_id": alert_id})
        return updated

    @router.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        orchestrator: MultiCameraOrchestrator = websocket.app.state.orchestrator
        alert_engine: AlertEngine = websocket.app.state.alert_engine
        hub: EventHub = websocket.app.state.hub

        await websocket.send_json(
            {
                "type": "hello",
                "cameras": _build_camera_list(orchestrator),
                "zones": [z.model_dump(mode="json") for z in alert_engine.all_zones()],
            }
        )
        queue = hub.subscribe()
        try:
            while True:
                msg = await queue.get()
                await websocket.send_json(msg)
        except WebSocketDisconnect:
            pass
        finally:
            hub.unsubscribe(queue)

    app.include_router(router)
    app.include_router(build_management_router())

    if frontend_dist is not None and (frontend_dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app
