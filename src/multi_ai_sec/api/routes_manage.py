"""Management API routes: settings, models, hardware/benchmarks, persons, policies, logs, auth."""

from __future__ import annotations

import asyncio
import base64
import csv
import io
import shutil
import uuid
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import APIRouter, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from multi_ai_sec.alerts.engine import AlertEngine
from multi_ai_sec.api.auth import AdminAuthManager
from multi_ai_sec.api.hub import EventHub
from multi_ai_sec.capture.recorder import RollingClipRecorder
from multi_ai_sec.core.schemas import (
    AlertSeverity,
    PersonRecord,
    PolicyRule,
    RuntimeSettings,
)
from multi_ai_sec.detection.hardware import (
    benchmark_models_sync,
    list_available_models,
    probe_hardware,
)
from multi_ai_sec.detection.onnx_detector import ONNXDetectorError
from multi_ai_sec.identity.matcher import IdentityMatcherEngine
from multi_ai_sec.pipeline.orchestrator import MultiCameraOrchestrator, _encode_crop_jpeg
from multi_ai_sec.storage.crypto import EmbeddingEncryptor
from multi_ai_sec.storage.database import ListType, SQLiteStore
from multi_ai_sec.storage.permissions import restrict_file_permissions


class _PersonCreateReq(BaseModel):
    display_name: str = Field(min_length=1)
    list_type: ListType = "neutral"
    consent_note: str = ""
    image_base64: str | None = None


class _PersonUpdateReq(BaseModel):
    display_name: str | None = None
    list_type: ListType | None = None
    consent_note: str | None = None


class _PolicyCreateReq(BaseModel):
    scope: str = Field(default="global", min_length=1)
    entity_type: Literal["object", "person"]
    entity_id: str = Field(min_length=1)
    entity_name: str = Field(min_length=1)
    list_type: Literal["allowlist", "watchlist"]
    severity: AlertSeverity = "warning"
    enabled: bool = True


class _IdentifyDetectionReq(BaseModel):
    person_id: str | None = None
    display_name: str | None = None
    list_type: ListType = "neutral"
    consent_note: str = ""


class _BenchmarkReq(BaseModel):
    models: list[str] | None = None
    providers: list[str] | None = None
    iterations: int = Field(default=20, ge=5, le=100)


class _AuthSetupReq(BaseModel):
    new_password: str = Field(min_length=4)
    current_password: str | None = None


class _AuthLoginReq(BaseModel):
    password: str = Field(min_length=1)


class _PersonPhotoReq(BaseModel):
    image_base64: str = Field(min_length=10)


class _VerifyApproveReq(BaseModel):
    candidate_ids: list[str] = Field(default_factory=list)
    candidate_type: Literal["daily_update", "unknown_person"]
    group_key: str = Field(min_length=1)
    captured_date: str | None = None
    person_id: str | None = None
    display_name: str | None = None
    list_type: ListType = "neutral"
    consent_note: str = ""


class _VerifyDismissReq(BaseModel):
    candidate_type: Literal["daily_update", "unknown_person"]
    group_key: str = Field(min_length=1)
    captured_date: str | None = None


def _require_admin(request: Request, x_admin_token: str | None) -> str:
    auth: AdminAuthManager = request.app.state.auth
    if not auth.is_authorized(x_admin_token):
        raise HTTPException(
            status_code=403,
            detail="Admin password authentication required for this action.",
        )
    return "admin" if auth.is_configured() else "local-operator"


def _decode_image_b64(data: str) -> np.ndarray:
    raw = data.split(",", 1)[1] if "," in data else data
    try:
        img_bytes = base64.b64decode(raw)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Invalid base64 image data") from exc
    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise HTTPException(status_code=500, detail="OpenCV is required to decode images") from exc
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image")
    return img


def _sync_person_global_policy(
    store: SQLiteStore,
    alert_engine: AlertEngine,
    person_id: str,
    display_name: str,
    list_type: ListType,
    actor: str,
) -> None:
    rule_id = f"person-global-{person_id}"
    if list_type in ("allowlist", "watchlist"):
        rule = PolicyRule(
            rule_id=rule_id,
            scope="global",
            entity_type="person",
            entity_id=person_id,
            entity_name=display_name,
            list_type=list_type,
            severity="critical" if list_type == "watchlist" else "warning",
            enabled=True,
        )
        store.save_policy(rule, actor=actor)
    else:
        store.delete_policy(rule_id, actor=actor)
    alert_engine.set_policies(store.list_policies())


def build_management_router() -> APIRouter:
    router = APIRouter(prefix="/api")

    # --- Settings, Models, Classes, Hardware ---

    @router.get("/settings", response_model=RuntimeSettings)
    def get_settings(request: Request) -> RuntimeSettings:
        return request.app.state.runtime_settings

    @router.put("/settings", response_model=RuntimeSettings)
    async def put_settings(settings: RuntimeSettings, request: Request) -> RuntimeSettings:
        orchestrator: MultiCameraOrchestrator = request.app.state.orchestrator
        store: SQLiteStore = request.app.state.store
        hub: EventHub = request.app.state.hub
        try:
            await asyncio.to_thread(orchestrator.apply_runtime_settings, settings)
        except ONNXDetectorError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        store.save_settings(settings, actor="local-operator")
        request.app.state.runtime_settings = settings
        hub.publish({"type": "settings", "settings": settings.model_dump(mode="json")})
        return settings

    @router.get("/models")
    def get_models() -> list[dict[str, Any]]:
        return list_available_models("models")

    @router.get("/classes")
    def get_classes(request: Request) -> list[str]:
        orchestrator: MultiCameraOrchestrator = request.app.state.orchestrator
        return orchestrator.available_classes()

    @router.get("/hardware")
    def get_hardware() -> dict[str, Any]:
        return probe_hardware()

    @router.post("/hardware/benchmark")
    async def run_hardware_benchmark(body: _BenchmarkReq) -> dict[str, Any]:
        if body.models:
            paths = [Path(m) for m in body.models]
        else:
            paths = sorted(Path("models").glob("*.onnx"))
        if not paths:
            raise HTTPException(status_code=400, detail="No ONNX models found under models/")
        results = await asyncio.to_thread(
            benchmark_models_sync,
            paths,
            body.providers,
            body.iterations,
            5,
        )
        return {"hardware": probe_hardware(), "results": results}

    # --- Persons (Known People) ---

    @router.get("/persons", response_model=list[PersonRecord])
    def get_persons(request: Request) -> list[PersonRecord]:
        store: SQLiteStore = request.app.state.store
        return store.list_persons()

    @router.post("/persons", response_model=PersonRecord, status_code=201)
    async def post_person(body: _PersonCreateReq, request: Request) -> PersonRecord:
        store: SQLiteStore = request.app.state.store
        encryptor: EmbeddingEncryptor = request.app.state.encryptor
        matcher: IdentityMatcherEngine = request.app.state.identity_matcher
        alert_engine: AlertEngine = request.app.state.alert_engine

        person_id = f"person-{uuid.uuid4().hex[:8]}"
        store.enroll_person(
            person_id=person_id,
            display_name=body.display_name.strip(),
            list_type=body.list_type,
            consent_note=body.consent_note.strip(),
            actor="local-operator",
        )
        if body.image_base64:
            img = _decode_image_b64(body.image_base64)
            assessment = await asyncio.to_thread(matcher.face_analyzer.analyze_person_crop, img)
            vec = await asyncio.to_thread(
                matcher.embedder.embed,
                assessment.face_crop,
                source_image=assessment.source_image,
                yunet_row=assessment.yunet_row,
            )
            templates_dir: Path = request.app.state.templates_dir
            tpath = templates_dir / f"tpl-{uuid.uuid4().hex[:12]}.jpg"
            jpg = _encode_crop_jpeg(assessment.face_crop, max_dim=320)
            crop_str = None
            if jpg is not None:
                tpath.write_bytes(jpg)
                restrict_file_permissions(tpath)
                crop_str = str(tpath)
            cur_settings: RuntimeSettings = request.app.state.runtime_settings
            store.add_embedding(
                person_id=person_id,
                vector=vec,
                model_name=matcher.embedder.model_name,
                encryptor=encryptor,
                actor="local-operator",
                quality_score=assessment.quality_score,
                crop_path=crop_str,
                source="manual_upload",
                max_templates_per_person=cur_settings.max_templates_per_person,
            )
            matcher.set_enrolled(store.load_embeddings(encryptor))

        _sync_person_global_policy(
            store,
            alert_engine,
            person_id,
            body.display_name.strip(),
            body.list_type,
            "local-operator",
        )
        person = store.get_person(person_id)
        assert person is not None
        return person

    @router.put("/persons/{person_id}", response_model=PersonRecord)
    def put_person(person_id: str, body: _PersonUpdateReq, request: Request) -> PersonRecord:
        store: SQLiteStore = request.app.state.store
        encryptor: EmbeddingEncryptor = request.app.state.encryptor
        matcher: IdentityMatcherEngine = request.app.state.identity_matcher
        alert_engine: AlertEngine = request.app.state.alert_engine

        updated = store.update_person(
            person_id,
            display_name=body.display_name.strip() if body.display_name else None,
            list_type=body.list_type,
            consent_note=body.consent_note,
            actor="local-operator",
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Person not found: {person_id}")
        _sync_person_global_policy(
            store,
            alert_engine,
            updated.person_id,
            updated.display_name,
            updated.list_type,
            "local-operator",
        )
        matcher.set_enrolled(store.load_embeddings(encryptor))
        return updated

    @router.delete("/persons/{person_id}")
    def delete_person(
        person_id: str,
        request: Request,
        x_admin_token: Annotated[str | None, Header()] = None,
    ) -> dict[str, str]:
        actor = _require_admin(request, x_admin_token)
        store: SQLiteStore = request.app.state.store
        encryptor: EmbeddingEncryptor = request.app.state.encryptor
        matcher: IdentityMatcherEngine = request.app.state.identity_matcher
        alert_engine: AlertEngine = request.app.state.alert_engine

        if not store.delete_person(person_id, actor=actor):
            raise HTTPException(status_code=404, detail=f"Person not found: {person_id}")
        matcher.set_enrolled(store.load_embeddings(encryptor))
        alert_engine.set_policies(store.list_policies())
        return {"deleted": person_id}

    @router.get("/persons/{person_id}/templates")
    def get_person_templates(person_id: str, request: Request) -> list[dict[str, Any]]:
        store: SQLiteStore = request.app.state.store
        if store.get_person(person_id) is None:
            raise HTTPException(status_code=404, detail=f"Person not found: {person_id}")
        return store.list_person_templates(person_id)

    @router.post("/persons/{person_id}/photos", response_model=PersonRecord)
    async def post_person_photo(
        person_id: str,
        body: _PersonPhotoReq,
        request: Request,
    ) -> PersonRecord:
        store: SQLiteStore = request.app.state.store
        encryptor: EmbeddingEncryptor = request.app.state.encryptor
        matcher: IdentityMatcherEngine = request.app.state.identity_matcher
        cur_settings: RuntimeSettings = request.app.state.runtime_settings
        if store.get_person(person_id) is None:
            raise HTTPException(status_code=404, detail=f"Person not found: {person_id}")
        img = _decode_image_b64(body.image_base64)
        assessment = await asyncio.to_thread(matcher.face_analyzer.analyze_person_crop, img)
        vec = await asyncio.to_thread(
            matcher.embedder.embed,
            assessment.face_crop,
            source_image=assessment.source_image,
            yunet_row=assessment.yunet_row,
        )
        templates_dir: Path = request.app.state.templates_dir
        tpath = templates_dir / f"tpl-{uuid.uuid4().hex[:12]}.jpg"
        jpg = _encode_crop_jpeg(assessment.face_crop, max_dim=320)
        crop_str = None
        if jpg is not None:
            tpath.write_bytes(jpg)
            restrict_file_permissions(tpath)
            crop_str = str(tpath)
        store.add_embedding(
            person_id=person_id,
            vector=vec,
            model_name=matcher.embedder.model_name,
            encryptor=encryptor,
            actor="local-operator",
            quality_score=assessment.quality_score,
            crop_path=crop_str,
            source="manual_upload",
            max_templates_per_person=cur_settings.max_templates_per_person,
        )
        matcher.set_enrolled(store.load_embeddings(encryptor))
        updated = store.get_person(person_id)
        assert updated is not None
        return updated

    @router.get("/templates/{embedding_id}/crop.jpg")
    def get_template_crop(embedding_id: str, request: Request) -> Response:
        store: SQLiteStore = request.app.state.store
        path_str = store.get_embedding_crop_path(embedding_id)
        if not path_str or not Path(path_str).is_file():
            raise HTTPException(status_code=404, detail="Template image not available")
        return Response(content=Path(path_str).read_bytes(), media_type="image/jpeg")

    # --- Global & Per-Camera Allowlist / Watchlist Policies ---

    @router.get("/policies", response_model=list[PolicyRule])
    def get_policies(
        request: Request,
        scope: Annotated[str | None, Query()] = None,
        entity_type: Annotated[str | None, Query()] = None,
    ) -> list[PolicyRule]:
        store: SQLiteStore = request.app.state.store
        return store.list_policies(scope=scope, entity_type=entity_type)

    @router.post("/policies", response_model=PolicyRule, status_code=201)
    def post_policy(body: _PolicyCreateReq, request: Request) -> PolicyRule:
        store: SQLiteStore = request.app.state.store
        alert_engine: AlertEngine = request.app.state.alert_engine

        rule = PolicyRule(
            rule_id=f"pol-{uuid.uuid4().hex[:8]}",
            scope=body.scope,
            entity_type=body.entity_type,
            entity_id=body.entity_id,
            entity_name=body.entity_name,
            list_type=body.list_type,
            severity=body.severity,
            enabled=body.enabled,
        )
        store.save_policy(rule, actor="local-operator")
        alert_engine.set_policies(store.list_policies())
        return rule

    @router.delete("/policies/{rule_id}")
    def delete_policy(rule_id: str, request: Request) -> dict[str, str]:
        store: SQLiteStore = request.app.state.store
        alert_engine: AlertEngine = request.app.state.alert_engine
        if not store.delete_policy(rule_id, actor="local-operator"):
            raise HTTPException(status_code=404, detail=f"Policy rule not found: {rule_id}")
        alert_engine.set_policies(store.list_policies())
        return {"deleted": rule_id}

    # --- Detection Logs (Spreadsheet, CSV, Crops, Similar Unknown History, Manual Identify) ---

    @router.get("/detections")
    def get_detections(
        request: Request,
        camera_id: Annotated[str | None, Query()] = None,
        class_name: Annotated[str | None, Query()] = None,
        identity_status: Annotated[str | None, Query()] = None,
        person_id: Annotated[str | None, Query()] = None,
        search: Annotated[str | None, Query()] = None,
        min_confidence: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
        since_utc: Annotated[str | None, Query()] = None,
        until_utc: Annotated[str | None, Query()] = None,
        sort_by: Annotated[str, Query()] = "last_seen_utc",
        sort_dir: Annotated[str, Query()] = "desc",
        limit: Annotated[int, Query(ge=1, le=500)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        store: SQLiteStore = request.app.state.store
        items, total = store.query_detections(
            camera_id=camera_id,
            class_name=class_name,
            identity_status=identity_status,
            person_id=person_id,
            search=search,
            min_confidence=min_confidence,
            since_utc=since_utc,
            until_utc=until_utc,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=limit,
            offset=offset,
        )
        return {"items": [item.model_dump(mode="json") for item in items], "total": total}

    @router.get("/detections/export.csv")
    def export_detections_csv(
        request: Request,
        camera_id: Annotated[str | None, Query()] = None,
        class_name: Annotated[str | None, Query()] = None,
        identity_status: Annotated[str | None, Query()] = None,
        search: Annotated[str | None, Query()] = None,
        min_confidence: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
        sort_by: Annotated[str, Query()] = "last_seen_utc",
        sort_dir: Annotated[str, Query()] = "desc",
    ) -> Response:
        store: SQLiteStore = request.app.state.store
        items, _ = store.query_detections(
            camera_id=camera_id,
            class_name=class_name,
            identity_status=identity_status,
            search=search,
            min_confidence=min_confidence,
            sort_by=sort_by,
            sort_dir=sort_dir,
            limit=5000,
            offset=0,
        )
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            [
                "event_id",
                "first_seen_utc",
                "last_seen_utc",
                "camera_id",
                "track_id",
                "class_name",
                "confidence",
                "identity_status",
                "display_name",
                "matched_person_id",
                "frame_count",
            ]
        )
        for item in items:
            writer.writerow(
                [
                    item.event_id,
                    item.first_seen_utc.isoformat(),
                    item.last_seen_utc.isoformat(),
                    item.camera_id,
                    item.track_id,
                    item.class_name,
                    f"{item.confidence:.4f}",
                    item.identity_status,
                    item.display_name,
                    item.matched_person_id or "",
                    item.frame_count,
                ]
            )
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="detections.csv"'},
        )

    @router.get("/detections/{event_id}/crop.jpg")
    def get_detection_crop(event_id: str, request: Request) -> Response:
        store: SQLiteStore = request.app.state.store
        raw = store.get_detection_event_raw(event_id)
        if raw is None or not raw[1] or not Path(raw[1]).is_file():
            raise HTTPException(status_code=404, detail="Snapshot crop not available")
        return Response(content=Path(raw[1]).read_bytes(), media_type="image/jpeg")

    @router.get("/detections/{event_id}/scene.jpg")
    def get_detection_scene(event_id: str, request: Request) -> Response:
        store: SQLiteStore = request.app.state.store
        scene_path = store.get_detection_scene_path(event_id)
        if not scene_path or not Path(scene_path).is_file():
            raise HTTPException(status_code=404, detail="Scene snapshot not available")
        return Response(content=Path(scene_path).read_bytes(), media_type="image/jpeg")

    @router.get("/recordings/{recording_id}")
    def get_recording_clip(recording_id: str, request: Request) -> FileResponse:
        recorder: RollingClipRecorder = request.app.state.recorder
        path = recorder.get_recording_path(recording_id)
        if path is None:
            raise HTTPException(status_code=404, detail=f"Recording not found: {recording_id}")
        return FileResponse(str(path), media_type="video/webm", filename=path.name)

    # --- Verification Queue (Daily Appearance Updates & Unknown Persons) ---

    @router.get("/verification/candidates")
    def get_verification_candidates(
        request: Request,
        candidate_type: Annotated[str | None, Query()] = None,
    ) -> dict[str, Any]:
        store: SQLiteStore = request.app.state.store
        candidates = store.list_verification_candidates(
            status="pending",
            candidate_type=candidate_type,
        )
        groups: dict[tuple[str, str, str], dict[str, Any]] = {}
        for c in candidates:
            gkey = (c.candidate_type, c.group_key, c.captured_date)
            grp = groups.get(gkey)
            if grp is None:
                grp = {
                    "candidate_type": c.candidate_type,
                    "group_key": c.group_key,
                    "person_id": c.person_id,
                    "display_name": c.display_name,
                    "camera_id": c.camera_id,
                    "event_id": c.event_id,
                    "captured_date": c.captured_date,
                    "candidates": [],
                }
                groups[gkey] = grp
            grp["candidates"].append(c.model_dump(mode="json"))
        return {"groups": list(groups.values()), "total_candidates": len(candidates)}

    @router.get("/verification/candidates/{candidate_id}/crop.jpg")
    def get_verification_crop(candidate_id: str, request: Request) -> Response:
        store: SQLiteStore = request.app.state.store
        raw = store.get_verification_candidate_raw(candidate_id)
        if raw is None or not Path(raw[1]).is_file():
            raise HTTPException(status_code=404, detail="Candidate image not available")
        return Response(content=Path(raw[1]).read_bytes(), media_type="image/jpeg")

    @router.post("/verification/approve")
    def post_verification_approve(
        body: _VerifyApproveReq,
        request: Request,
    ) -> dict[str, Any]:
        store: SQLiteStore = request.app.state.store
        encryptor: EmbeddingEncryptor = request.app.state.encryptor
        matcher: IdentityMatcherEngine = request.app.state.identity_matcher
        alert_engine: AlertEngine = request.app.state.alert_engine
        cur_settings: RuntimeSettings = request.app.state.runtime_settings
        templates_dir: Path = request.app.state.templates_dir

        if not body.candidate_ids:
            dismissed = store.dismiss_verification_group(
                body.candidate_type,
                body.group_key,
                captured_date=body.captured_date,
                actor="local-operator",
            )
            return {"enrolled": 0, "dismissed": dismissed, "person": None}

        if body.person_id:
            person = store.get_person(body.person_id)
            if person is None:
                raise HTTPException(status_code=404, detail=f"Person not found: {body.person_id}")
        else:
            if not body.display_name or not body.display_name.strip():
                raise HTTPException(
                    status_code=400,
                    detail="Provide either person_id or display_name for a new person",
                )
            new_pid = f"person-{uuid.uuid4().hex[:8]}"
            store.enroll_person(
                person_id=new_pid,
                display_name=body.display_name.strip(),
                list_type=body.list_type,
                consent_note=body.consent_note.strip(),
                actor="local-operator",
            )
            _sync_person_global_policy(
                store,
                alert_engine,
                new_pid,
                body.display_name.strip(),
                body.list_type,
                "local-operator",
            )
            person = store.get_person(new_pid)
            assert person is not None

        enrolled_count = 0
        linked_event_ids: set[str] = set()
        for cid in body.candidate_ids:
            raw = store.get_verification_candidate_raw(cid)
            if raw is None:
                continue
            cand, crop_path, blob, dim = raw
            if blob is not None:
                vec = encryptor.decrypt_vector(
                    blob, expected_dim=dim, aad=f"vc:{cid}".encode()
                )
                saved_tpl_crop: str | None = None
                if crop_path and Path(crop_path).is_file():
                    dst = templates_dir / f"tpl-{uuid.uuid4().hex[:12]}.jpg"
                    shutil.copyfile(crop_path, dst)
                    restrict_file_permissions(dst)
                    saved_tpl_crop = str(dst)
                store.add_embedding(
                    person_id=person.person_id,
                    vector=vec,
                    model_name=matcher.embedder.model_name,
                    encryptor=encryptor,
                    actor="local-operator",
                    quality_score=cand.quality_score,
                    captured_date=cand.captured_date,
                    crop_path=saved_tpl_crop,
                    source=body.candidate_type,
                    max_templates_per_person=cur_settings.max_templates_per_person,
                )
                enrolled_count += 1
            store.set_verification_candidate_status(cid, "approved", actor="local-operator")
            if cand.event_id:
                linked_event_ids.add(cand.event_id)

        for eid in linked_event_ids:
            store.update_detection_identity(
                eid,
                person_id=person.person_id,
                display_name=person.display_name,
                actor="local-operator",
            )

        dismissed = store.dismiss_verification_group(
            body.candidate_type,
            body.group_key,
            captured_date=body.captured_date,
            actor="local-operator",
        )
        matcher.set_enrolled(store.load_embeddings(encryptor))
        updated_person = store.get_person(person.person_id)
        return {
            "enrolled": enrolled_count,
            "dismissed": dismissed,
            "person": updated_person.model_dump(mode="json") if updated_person else None,
        }

    @router.post("/verification/dismiss")
    def post_verification_dismiss(body: _VerifyDismissReq, request: Request) -> dict[str, int]:
        store: SQLiteStore = request.app.state.store
        cnt = store.dismiss_verification_group(
            body.candidate_type,
            body.group_key,
            captured_date=body.captured_date,
            actor="local-operator",
        )
        return {"dismissed": cnt}

    @router.get("/detections/{event_id}/similar")
    def get_similar_detections(
        event_id: str,
        request: Request,
        min_similarity: Annotated[float, Query(ge=0.0, le=1.0)] = 0.65,
    ) -> dict[str, Any]:
        store: SQLiteStore = request.app.state.store
        encryptor: EmbeddingEncryptor = request.app.state.encryptor
        raw = store.get_detection_event_raw(event_id)
        if raw is None:
            raise HTTPException(status_code=404, detail=f"Detection event not found: {event_id}")
        matches = store.find_similar_detections(
            event_id,
            encryptor,
            min_similarity=min_similarity,
        )
        return {
            "event_id": event_id,
            "total_matches": len(matches),
            "matches": matches,
        }

    @router.post("/detections/{event_id}/identify")
    async def identify_detection(
        event_id: str,
        body: _IdentifyDetectionReq,
        request: Request,
    ) -> dict[str, Any]:
        store: SQLiteStore = request.app.state.store
        encryptor: EmbeddingEncryptor = request.app.state.encryptor
        matcher: IdentityMatcherEngine = request.app.state.identity_matcher
        alert_engine: AlertEngine = request.app.state.alert_engine

        raw = store.get_detection_event_raw(event_id)
        if raw is None:
            raise HTTPException(status_code=404, detail=f"Detection event not found: {event_id}")
        _rec, crop_path, emb_blob, emb_dim = raw

        if body.person_id:
            person = store.get_person(body.person_id)
            if person is None:
                raise HTTPException(status_code=404, detail=f"Person not found: {body.person_id}")
        else:
            if not body.display_name or not body.display_name.strip():
                raise HTTPException(
                    status_code=400,
                    detail="Provide either person_id or display_name for a new person",
                )
            new_pid = f"person-{uuid.uuid4().hex[:8]}"
            store.enroll_person(
                person_id=new_pid,
                display_name=body.display_name.strip(),
                list_type=body.list_type,
                consent_note=body.consent_note.strip(),
                actor="local-operator",
            )
            _sync_person_global_policy(
                store,
                alert_engine,
                new_pid,
                body.display_name.strip(),
                body.list_type,
                "local-operator",
            )
            person = store.get_person(new_pid)
            assert person is not None

        # Enroll embedding from stored encrypted detection vector or saved crop
        vec: np.ndarray | None = None
        if emb_blob is not None:
            vec = encryptor.decrypt_vector(
                emb_blob, expected_dim=emb_dim, aad=f"det:{event_id}".encode()
            )
        elif crop_path and Path(crop_path).is_file():
            import cv2  # type: ignore[import-not-found]

            crop_img = cv2.imread(crop_path)
            if crop_img is not None:
                vec = await asyncio.to_thread(matcher.embedder.embed, crop_img)

        if vec is not None:
            store.add_embedding(
                person_id=person.person_id,
                vector=vec,
                model_name=matcher.embedder.model_name,
                encryptor=encryptor,
                actor="local-operator",
            )
            matcher.set_enrolled(store.load_embeddings(encryptor))

        updated_event = store.update_detection_identity(
            event_id,
            person_id=person.person_id,
            display_name=person.display_name,
            actor="local-operator",
        )
        return {
            "person": person.model_dump(mode="json"),
            "event": updated_event.model_dump(mode="json") if updated_event else None,
        }

    @router.delete("/detections/{event_id}")
    def delete_detection(
        event_id: str,
        request: Request,
        x_admin_token: Annotated[str | None, Header()] = None,
    ) -> dict[str, str]:
        actor = _require_admin(request, x_admin_token)
        store: SQLiteStore = request.app.state.store
        if not store.delete_detection_event(event_id, actor=actor):
            raise HTTPException(status_code=404, detail=f"Detection event not found: {event_id}")
        return {"deleted": event_id}

    # --- Admin Password Authentication ---

    @router.get("/auth/status")
    def get_auth_status(
        request: Request,
        x_admin_token: Annotated[str | None, Header()] = None,
    ) -> dict[str, bool]:
        auth: AdminAuthManager = request.app.state.auth
        return {
            "password_configured": auth.is_configured(),
            "is_admin": auth.is_authorized(x_admin_token),
        }

    @router.post("/auth/setup")
    def post_auth_setup(body: _AuthSetupReq, request: Request) -> dict[str, Any]:
        auth: AdminAuthManager = request.app.state.auth
        try:
            token = auth.set_password(
                body.new_password,
                current_password=body.current_password,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {"token": token, "password_configured": True, "is_admin": True}

    @router.post("/auth/login")
    def post_auth_login(body: _AuthLoginReq, request: Request) -> dict[str, Any]:
        auth: AdminAuthManager = request.app.state.auth
        token = auth.login(body.password)
        if token is None:
            raise HTTPException(status_code=401, detail="Invalid admin password")
        return {"token": token, "password_configured": True, "is_admin": True}

    @router.post("/auth/logout")
    def post_auth_logout(
        request: Request,
        x_admin_token: Annotated[str | None, Header()] = None,
    ) -> dict[str, bool]:
        auth: AdminAuthManager = request.app.state.auth
        auth.logout(x_admin_token)
        return {"ok": True}

    return router
