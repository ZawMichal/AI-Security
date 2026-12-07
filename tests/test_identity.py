"""Tests for identity quality gating, embedder, and similarity + margin matcher."""

from __future__ import annotations

import numpy as np

from multi_ai_sec.core.time import utc_now
from multi_ai_sec.identity.embedder import AppearanceEmbedder
from multi_ai_sec.identity.matcher import IdentityMatcherEngine, cosine_similarity
from multi_ai_sec.identity.quality import QualityGateConfig, assess_crop_quality
from multi_ai_sec.storage.database import EnrolledEmbedding


def test_quality_gate_rejects_small_young_and_blurry_crops() -> None:
    cfg = QualityGateConfig(
        min_box_width_px=40,
        min_box_height_px=60,
        min_laplacian_var=15.0,
        min_track_age_frames=2,
    )
    rng = np.random.default_rng(7)
    sharp = rng.integers(0, 255, size=(100, 60, 3), dtype=np.uint8)
    flat_blurry = np.full((100, 60, 3), 120, dtype=np.uint8)
    tiny = rng.integers(0, 255, size=(30, 20, 3), dtype=np.uint8)

    assert assess_crop_quality(sharp, track_age_frames=1, cfg=cfg)[0] is False
    assert assess_crop_quality(tiny, track_age_frames=5, cfg=cfg)[0] is False
    assert assess_crop_quality(flat_blurry, track_age_frames=5, cfg=cfg)[0] is False
    assert assess_crop_quality(sharp, track_age_frames=3, cfg=cfg) == (True, "ok")


def test_appearance_embedder_and_similarity_margin_matching() -> None:
    embedder = AppearanceEmbedder()
    rng = np.random.default_rng(42)
    crop_a = rng.integers(0, 255, size=(120, 80, 3), dtype=np.uint8)
    vec_a = embedder.embed(crop_a)
    assert vec_a.shape == (128,)
    assert np.isclose(np.linalg.norm(vec_a), 1.0, atol=1e-4)

    # Create two gallery embeddings: John (vec_a) and Mike (orthogonal)
    vec_mike = np.zeros(128, dtype=np.float32)
    vec_mike[0] = 1.0
    vec_john = np.zeros(128, dtype=np.float32)
    vec_john[1] = 1.0
    now = utc_now()
    enrolled = [
        EnrolledEmbedding("e1", "p-john", "John", "allowlist", "appearance-v1", vec_john, now),
        EnrolledEmbedding("e2", "p-mike", "Mike", "watchlist", "appearance-v1", vec_mike, now),
    ]
    matcher = IdentityMatcherEngine(
        embedder=embedder,
        enrolled=enrolled,
        similarity_threshold=0.75,
        margin_threshold=0.10,
        top_k=3,
    )

    # Strong clear match -> John
    q_john = np.zeros(128, dtype=np.float32)
    q_john[1] = 0.98
    q_john[0] = 0.20
    match = matcher.match_vector(q_john, frames_aggregated=3)
    assert match.status == "matched"
    assert match.matched_person_id == "p-john"
    assert match.metric == "cosine_similarity"
    assert len(match.top_k) == 2

    # Ambiguous query (close to both John and Mike -> fails margin) -> Unknown
    q_ambig = np.zeros(128, dtype=np.float32)
    q_ambig[0] = 0.70
    q_ambig[1] = 0.72
    q_ambig /= np.linalg.norm(q_ambig)
    ambig_match = matcher.match_vector(q_ambig, frames_aggregated=2)
    assert ambig_match.status == "unknown"
    assert ambig_match.matched_person_id is None
    assert ambig_match.display_name == "Unknown"
    assert cosine_similarity(vec_john, vec_mike) == 0.0
