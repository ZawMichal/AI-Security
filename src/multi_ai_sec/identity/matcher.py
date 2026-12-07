"""Multi-frame face-detected similarity + margin identity matcher (never probability)."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from multi_ai_sec.core.schemas import IdentityCandidate, IdentityMatch, Track
from multi_ai_sec.core.time import utc_now
from multi_ai_sec.identity.embedder import CropEmbedder, crop_bbox
from multi_ai_sec.identity.face import FaceAnalyzer
from multi_ai_sec.identity.quality import QualityGateConfig, assess_crop_quality
from multi_ai_sec.storage.database import EnrolledEmbedding


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute bounded cosine similarity in [-1.0, 1.0]."""
    va = np.asarray(a, dtype=np.float32).reshape(-1)
    vb = np.asarray(b, dtype=np.float32).reshape(-1)
    if va.size != vb.size or va.size == 0:
        return 0.0
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(float(np.dot(va, vb)) / denom, -1.0, 1.0))


@dataclass(frozen=True)
class TrackFaceSample:
    """High-quality face crop & embedding captured from an active person track."""

    crop_bgr: np.ndarray
    embedding: np.ndarray
    quality_score: float
    sharpness: float
    has_face: bool
    face_score: float
    frame_index: int


@dataclass
class _TrackIdentityBuffer:
    embeddings: deque[np.ndarray]
    last_match: IdentityMatch
    last_eval_frame: int = -1
    best_samples: list[TrackFaceSample] = field(default_factory=list)


class IdentityMatcherEngine:
    """Quality-gated, face-detected multi-frame similarity + margin identity matcher."""

    def __init__(
        self,
        embedder: CropEmbedder,
        enrolled: list[EnrolledEmbedding] | None = None,
        *,
        similarity_threshold: float = 0.55,
        margin_threshold: float = 0.05,
        top_k: int = 3,
        refresh_interval_frames: int = 6,
        max_track_samples: int = 8,
        min_face_quality: float = 0.35,
        best_samples_limit: int = 3,
        quality_cfg: QualityGateConfig | None = None,
        face_analyzer: FaceAnalyzer | None = None,
    ) -> None:
        self.embedder = embedder
        self.face_analyzer = face_analyzer or FaceAnalyzer()
        self.similarity_threshold = similarity_threshold
        self.margin_threshold = margin_threshold
        self.top_k = top_k
        self.refresh_interval_frames = refresh_interval_frames
        self.max_track_samples = max_track_samples
        self.min_face_quality = min_face_quality
        self.best_samples_limit = best_samples_limit
        self.quality_cfg = quality_cfg or QualityGateConfig()

        self._lock = threading.Lock()
        self._enrolled: list[EnrolledEmbedding] = list(enrolled or [])
        self._buffers: dict[tuple[str, int], _TrackIdentityBuffer] = {}

    def set_enrolled(self, enrolled: list[EnrolledEmbedding]) -> None:
        """Replace in-memory enrolled gallery (e.g. after enrollment/deletion)."""
        with self._lock:
            self._enrolled = list(enrolled)

    def update_thresholds(
        self,
        *,
        similarity_threshold: float | None = None,
        margin_threshold: float | None = None,
        top_k: int | None = None,
        refresh_interval_frames: int | None = None,
        min_face_quality: float | None = None,
        best_samples_limit: int | None = None,
    ) -> None:
        with self._lock:
            if similarity_threshold is not None:
                self.similarity_threshold = float(similarity_threshold)
            if margin_threshold is not None:
                self.margin_threshold = float(margin_threshold)
            if top_k is not None:
                self.top_k = max(1, min(int(top_k), 5))
            if refresh_interval_frames is not None:
                self.refresh_interval_frames = max(1, min(int(refresh_interval_frames), 60))
            if min_face_quality is not None:
                self.min_face_quality = min(max(float(min_face_quality), 0.0), 0.95)
            if best_samples_limit is not None:
                self.best_samples_limit = max(1, min(int(best_samples_limit), 10))

    def match_vector(self, query_vec: np.ndarray, frames_aggregated: int = 1) -> IdentityMatch:
        """Compare an embedding against enrolled persons using cosine similarity + margin."""
        with self._lock:
            gallery = list(self._enrolled)
            sim_thresh = self.similarity_threshold
            margin_thresh = self.margin_threshold
            top_k = self.top_k

        if not gallery:
            return IdentityMatch(
                status="unknown",
                matched_person_id=None,
                display_name="Unknown",
                top_k=[],
                margin=None,
                frames_aggregated=frames_aggregated,
                updated_utc=utc_now(),
            )

        best_by_person: dict[str, tuple[str, float]] = {}
        for item in gallery:
            if item.vector.size != query_vec.size:
                continue
            sim = cosine_similarity(query_vec, item.vector)
            prev = best_by_person.get(item.person_id)
            if prev is None or sim > prev[1]:
                best_by_person[item.person_id] = (item.display_name, sim)

        ranked = sorted(best_by_person.items(), key=lambda kv: kv[1][1], reverse=True)
        candidates = [
            IdentityCandidate(
                person_id=pid,
                display_name=name,
                similarity=round(sim, 4),
            )
            for pid, (name, sim) in ranked[:top_k]
        ]

        if not candidates:
            return IdentityMatch(
                status="unknown",
                matched_person_id=None,
                display_name="Unknown",
                top_k=[],
                margin=None,
                frames_aggregated=frames_aggregated,
                updated_utc=utc_now(),
            )

        top1 = candidates[0]
        margin = (
            round(top1.similarity - candidates[1].similarity, 4)
            if len(candidates) >= 2
            else 1.0
        )
        if top1.similarity >= sim_thresh and margin >= margin_thresh:
            return IdentityMatch(
                status="matched",
                matched_person_id=top1.person_id,
                display_name=top1.display_name,
                top_k=candidates,
                margin=max(0.0, margin),
                frames_aggregated=frames_aggregated,
                updated_utc=utc_now(),
            )

        return IdentityMatch(
            status="unknown",
            matched_person_id=None,
            display_name="Unknown",
            top_k=candidates,
            margin=max(0.0, margin),
            frames_aggregated=frames_aggregated,
            updated_utc=utc_now(),
        )

    def evaluate_tracks(
        self,
        camera_id: str,
        image: np.ndarray | None,
        tracks: list[Track],
        frame_index: int,
    ) -> list[Track]:
        """Run quality-gated face detection + identity matching on eligible person tracks."""
        active_keys = {(camera_id, t.track_id) for t in tracks}
        updated: list[Track] = []

        for trk in tracks:
            if trk.class_name != "person":
                updated.append(trk)
                continue

            key = (camera_id, trk.track_id)
            with self._lock:
                buf = self._buffers.get(key)
                refresh_every = self.refresh_interval_frames
                min_q = self.min_face_quality
                keep_n = self.best_samples_limit

            # Slow down refresh once we already have full samples
            effective_interval = (
                refresh_every * 2
                if buf is not None and len(buf.embeddings) >= self.max_track_samples
                else refresh_every
            )
            if (
                buf is not None
                and buf.last_eval_frame >= 0
                and (frame_index - buf.last_eval_frame) < effective_interval
            ):
                updated.append(trk.model_copy(update={"identity": buf.last_match}))
                continue

            crop = crop_bbox(image, trk.bbox) if image is not None else None
            ok, _reason = assess_crop_quality(crop, trk.age_frames, self.quality_cfg)
            if not ok or crop is None:
                match = (
                    buf.last_match
                    if buf is not None
                    else IdentityMatch(
                        status="low_quality",
                        matched_person_id=None,
                        display_name="Unknown",
                        top_k=[],
                        margin=None,
                        frames_aggregated=0,
                        updated_utc=utc_now(),
                    )
                )
                updated.append(trk.model_copy(update={"identity": match}))
                continue

            assessment = self.face_analyzer.analyze_person_crop(crop)
            # If real face detector is active and no face was found, treat as low_quality
            if self.face_analyzer.has_face_detector and not assessment.has_face:
                match = (
                    buf.last_match
                    if buf is not None
                    else IdentityMatch(
                        status="low_quality",
                        matched_person_id=None,
                        display_name="Unknown",
                        top_k=[],
                        margin=None,
                        frames_aggregated=0,
                        updated_utc=utc_now(),
                    )
                )
                updated.append(trk.model_copy(update={"identity": match}))
                continue

            vec = self.embedder.embed(
                assessment.face_crop,
                source_image=assessment.source_image,
                yunet_row=assessment.yunet_row,
            )
            sample = TrackFaceSample(
                crop_bgr=assessment.face_crop,
                embedding=vec,
                quality_score=assessment.quality_score,
                sharpness=assessment.sharpness,
                has_face=assessment.has_face,
                face_score=assessment.face_score,
                frame_index=frame_index,
            )

            with self._lock:
                if buf is None:
                    buf = _TrackIdentityBuffer(
                        embeddings=deque(maxlen=self.max_track_samples),
                        last_match=IdentityMatch(status="pending"),
                        last_eval_frame=frame_index,
                    )
                    self._buffers[key] = buf
                buf.embeddings.append(vec)
                if sample.quality_score >= min_q or not buf.best_samples:
                    buf.best_samples.append(sample)
                    buf.best_samples.sort(key=lambda s: s.quality_score, reverse=True)
                    buf.best_samples = buf.best_samples[:keep_n]

                mean_vec = np.mean(np.stack(list(buf.embeddings), axis=0), axis=0)
                norm = float(np.linalg.norm(mean_vec))
                if norm > 1e-12:
                    mean_vec = mean_vec / norm
                sample_count = len(buf.embeddings)

            match = self.match_vector(mean_vec, frames_aggregated=sample_count)
            with self._lock:
                buf.last_match = match
                buf.last_eval_frame = frame_index
            updated.append(trk.model_copy(update={"identity": match}))

        with self._lock:
            stale = [k for k in self._buffers if k[0] == camera_id and k not in active_keys]
            for k in stale:
                self._buffers.pop(k, None)

        return updated

    def get_track_embedding(self, camera_id: str, track_id: int) -> np.ndarray | None:
        """Return averaged normalized embedding for an active person track, if available."""
        with self._lock:
            buf = self._buffers.get((camera_id, track_id))
            if buf is None or not buf.embeddings:
                return None
            mean_vec = np.mean(np.stack(list(buf.embeddings), axis=0), axis=0)
            norm = float(np.linalg.norm(mean_vec))
            if norm > 1e-12:
                return (mean_vec / norm).astype(np.float32)
            return mean_vec.astype(np.float32)

    def get_best_track_samples(self, camera_id: str, track_id: int) -> list[TrackFaceSample]:
        """Return top-quality face samples collected for an active person track."""
        with self._lock:
            buf = self._buffers.get((camera_id, track_id))
            if buf is None:
                return []
            return list(buf.best_samples)
