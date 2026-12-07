"""Per-camera constant-velocity IOU tracker handling dropped frames and brief occlusions."""

from __future__ import annotations

from dataclasses import dataclass, field

from multi_ai_sec.core.schemas import BBox, ClassCandidate, Detection, Track


@dataclass
class _TrackState:
    track_id: int
    camera_id: str
    bbox: BBox
    class_id: int
    class_name: str
    confidence: float
    age_frames: int
    hits: int
    time_since_update: int
    first_seen_monotonic_s: float
    last_seen_monotonic_s: float
    vx: float = 0.0
    vy: float = 0.0
    vx_per_s: float = 0.0
    vy_per_s: float = 0.0
    top_k_classes: list[ClassCandidate] = field(default_factory=list)

    def predict_bbox(self) -> BBox:
        """Predict next normalized bbox by shifting center by velocity and clamping."""
        w = self.bbox.width
        h = self.bbox.height
        nx1 = min(max(self.bbox.x1 + self.vx, 0.0), max(0.0, 1.0 - w))
        ny1 = min(max(self.bbox.y1 + self.vy, 0.0), max(0.0, 1.0 - h))
        nx2 = min(1.0, nx1 + w)
        ny2 = min(1.0, ny1 + h)
        if nx2 <= nx1 or ny2 <= ny1:
            return self.bbox
        return BBox(x1=nx1, y1=ny1, x2=nx2, y2=ny2)

    def to_schema(self) -> Track:
        return Track(
            track_id=self.track_id,
            camera_id=self.camera_id,
            bbox=self.bbox,
            class_id=self.class_id,
            class_name=self.class_name,
            confidence=self.confidence,
            age_frames=self.age_frames,
            hits=self.hits,
            time_since_update=self.time_since_update,
            first_seen_monotonic_s=self.first_seen_monotonic_s,
            last_seen_monotonic_s=self.last_seen_monotonic_s,
            vx_per_s=round(self.vx_per_s, 4),
            vy_per_s=round(self.vy_per_s, 4),
            top_k_classes=list(self.top_k_classes),
        )


class SimpleIOUTracker:
    """Per-camera greedy-IOU tracker with constant-velocity center prediction."""

    def __init__(
        self,
        camera_id: str,
        iou_threshold: float = 0.3,
        max_age_frames: int = 10,
        min_hits: int = 2,
        include_tentative: bool = False,
        velocity_ema: float = 0.4,
    ) -> None:
        self.camera_id = camera_id
        self.iou_threshold = iou_threshold
        self.max_age_frames = max_age_frames
        self.min_hits = min_hits
        self.include_tentative = include_tentative
        self.velocity_ema = velocity_ema
        self._next_track_id = 1
        self._tracks: list[_TrackState] = []

    def reset(self) -> None:
        """Clear active tracks and reset ID counter."""
        self._tracks.clear()
        self._next_track_id = 1

    def update(self, detections: list[Detection], timestamp_s: float) -> list[Track]:
        """Associate detections to predicted tracks and return active confirmed tracks."""
        predicted_boxes = [trk.predict_bbox() for trk in self._tracks]

        # Build candidate (iou, trk_idx, det_idx) pairs sorted descending by IoU
        candidates: list[tuple[float, int, int]] = []
        for t_idx, trk in enumerate(self._tracks):
            pred_box = predicted_boxes[t_idx]
            for d_idx, det in enumerate(detections):
                if det.class_id != trk.class_id:
                    continue
                score = pred_box.iou(det.bbox)
                if score >= self.iou_threshold:
                    candidates.append((score, t_idx, d_idx))
        candidates.sort(key=lambda item: item[0], reverse=True)

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()
        for _, t_idx, d_idx in candidates:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)

            trk = self._tracks[t_idx]
            det = detections[d_idx]
            old_cx, old_cy = trk.bbox.center
            new_cx, new_cy = det.bbox.center
            steps = max(1, trk.time_since_update + 1)
            inst_vx = (new_cx - old_cx) / steps
            inst_vy = (new_cy - old_cy) / steps
            dt_s = max(0.01, timestamp_s - trk.last_seen_monotonic_s)
            inst_vx_s = (new_cx - old_cx) / dt_s
            inst_vy_s = (new_cy - old_cy) / dt_s

            trk.vx = (1.0 - self.velocity_ema) * trk.vx + self.velocity_ema * inst_vx
            trk.vy = (1.0 - self.velocity_ema) * trk.vy + self.velocity_ema * inst_vy
            trk.vx_per_s = (1.0 - self.velocity_ema) * trk.vx_per_s + self.velocity_ema * inst_vx_s
            trk.vy_per_s = (1.0 - self.velocity_ema) * trk.vy_per_s + self.velocity_ema * inst_vy_s
            trk.bbox = det.bbox
            trk.confidence = det.confidence
            trk.top_k_classes = list(det.top_k_classes)
            trk.age_frames += 1
            trk.hits += 1
            trk.time_since_update = 0
            trk.last_seen_monotonic_s = timestamp_s

        # Advance unmatched tracks using predicted boxes and drop expired ones
        surviving: list[_TrackState] = []
        for t_idx, trk in enumerate(self._tracks):
            if t_idx not in matched_tracks:
                trk.age_frames += 1
                trk.time_since_update += 1
                trk.bbox = predicted_boxes[t_idx]
                trk.vx_per_s *= 0.7
                trk.vy_per_s *= 0.7
            if trk.time_since_update <= self.max_age_frames:
                surviving.append(trk)

        # Spawn new tracks for unmatched detections
        for d_idx, det in enumerate(detections):
            if d_idx in matched_dets:
                continue
            new_trk = _TrackState(
                track_id=self._next_track_id,
                camera_id=self.camera_id,
                bbox=det.bbox,
                class_id=det.class_id,
                class_name=det.class_name,
                confidence=det.confidence,
                age_frames=1,
                hits=1,
                time_since_update=0,
                first_seen_monotonic_s=timestamp_s,
                last_seen_monotonic_s=timestamp_s,
                top_k_classes=list(det.top_k_classes),
            )
            self._next_track_id += 1
            surviving.append(new_trk)

        self._tracks = surviving
        return [
            trk.to_schema()
            for trk in self._tracks
            if self.include_tentative or trk.hits >= self.min_hits
        ]
