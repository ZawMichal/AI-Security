"""Quality-gated person/face embedding and multi-frame similarity matching."""

from multi_ai_sec.identity.embedder import (
    AppearanceEmbedder,
    CropEmbedder,
    ONNXFaceEmbedder,
    SFaceEmbedder,
    create_default_embedder,
    crop_bbox,
)
from multi_ai_sec.identity.face import FaceAnalyzer, FaceAssessment
from multi_ai_sec.identity.matcher import IdentityMatcherEngine, TrackFaceSample, cosine_similarity
from multi_ai_sec.identity.quality import QualityGateConfig, assess_crop_quality, compute_sharpness

__all__ = [
    "AppearanceEmbedder",
    "CropEmbedder",
    "FaceAnalyzer",
    "FaceAssessment",
    "IdentityMatcherEngine",
    "ONNXFaceEmbedder",
    "QualityGateConfig",
    "SFaceEmbedder",
    "TrackFaceSample",
    "assess_crop_quality",
    "compute_sharpness",
    "cosine_similarity",
    "create_default_embedder",
    "crop_bbox",
]
