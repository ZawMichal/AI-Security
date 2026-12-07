"""Quality gate for person/face crops before running embedding extraction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class QualityGateConfig:
    """Minimum pixel size, sharpness, and track age before identity matching."""

    min_box_width_px: int = 36
    min_box_height_px: int = 48
    min_laplacian_var: float = 15.0
    min_track_age_frames: int = 2


def compute_sharpness(crop: np.ndarray) -> float:
    """Compute Laplacian variance sharpness metric on a BGR/RGB/grayscale crop."""
    if crop.size == 0:
        return 0.0
    try:
        import cv2  # type: ignore[import-not-found]

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except ImportError:
        gray = crop.mean(axis=2) if crop.ndim == 3 else crop.astype(np.float64)
        if gray.shape[0] < 3 or gray.shape[1] < 3:
            return 0.0
        gy = np.diff(gray, axis=0)
        gx = np.diff(gray, axis=1)
        return float(np.var(gx) + np.var(gy))


def assess_crop_quality(
    crop: np.ndarray | None,
    track_age_frames: int,
    cfg: QualityGateConfig | None = None,
) -> tuple[bool, str]:
    """Return (eligible, reason) indicating whether a crop passes quality gating."""
    gate = cfg or QualityGateConfig()
    if track_age_frames < gate.min_track_age_frames:
        return (False, f"track_age<{gate.min_track_age_frames}")
    if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0 or crop.ndim < 2:
        return (False, "empty_crop")

    h, w = int(crop.shape[0]), int(crop.shape[1])
    if w < gate.min_box_width_px or h < gate.min_box_height_px:
        return (False, f"too_small:{w}x{h}")

    sharpness = compute_sharpness(crop)
    if sharpness < gate.min_laplacian_var:
        return (False, f"blurry:{sharpness:.1f}")
    return (True, "ok")
