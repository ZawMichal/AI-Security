"""Mock and synthetic object detectors for offline development and testing."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from multi_ai_sec.core.schemas import BBox, Detection, FramePacket


def _extract_mask_boxes(
    mask: np.ndarray,
    min_area_px: int = 100,
) -> list[tuple[int, int, int, int]]:
    """Find bounding boxes (x1, y1, x2, y2) of connected True regions in a 2D boolean mask."""
    height, width = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return []

    # Fast pure-NumPy/Python run-length union-find over rows
    parent: list[int] = []
    boxes: list[list[int]] = []  # [x1, y1, x2, y2, area]
    prev_runs: list[tuple[int, int, int]] = []  # (x1, x2, component_id)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: int, b: int) -> int:
        ra, rb = find(a), find(b)
        if ra == rb:
            return ra
        parent[rb] = ra
        ba, bb = boxes[ra], boxes[rb]
        ba[0] = min(ba[0], bb[0])
        ba[1] = min(ba[1], bb[1])
        ba[2] = max(ba[2], bb[2])
        ba[3] = max(ba[3], bb[3])
        ba[4] += bb[4]
        return ra

    active_rows = np.unique(ys)
    last_y = -2
    for y in active_rows.tolist():
        if y != last_y + 1:
            prev_runs = []
        row = mask[y]
        padded = np.concatenate(([False], row, [False]))
        diffs = np.diff(padded.astype(np.int8))
        starts = np.nonzero(diffs == 1)[0].tolist()
        ends = np.nonzero(diffs == -1)[0].tolist()

        curr_runs: list[tuple[int, int, int]] = []
        p_idx = 0
        for x1, x2 in zip(starts, ends, strict=True):
            area = x2 - x1
            comp_id: int | None = None
            while p_idx < len(prev_runs) and prev_runs[p_idx][1] <= x1:
                p_idx += 1
            scan = p_idx
            while scan < len(prev_runs) and prev_runs[scan][0] < x2:
                prev_comp = prev_runs[scan][2]
                if comp_id is None:
                    comp_id = find(prev_comp)
                else:
                    comp_id = union(comp_id, prev_comp)
                scan += 1

            if comp_id is None:
                comp_id = len(parent)
                parent.append(comp_id)
                boxes.append([x1, y, x2, y + 1, area])
            else:
                box = boxes[comp_id]
                box[0] = min(box[0], x1)
                box[1] = min(box[1], y)
                box[2] = max(box[2], x2)
                box[3] = max(box[3], y + 1)
                box[4] += area
            curr_runs.append((x1, x2, comp_id))
        prev_runs = curr_runs
        last_y = y

    results: list[tuple[int, int, int, int]] = []
    for idx in range(len(parent)):
        if find(idx) == idx:
            x1, y1, x2, y2, area = boxes[idx]
            if area >= min_area_px and x2 > x1 and y2 > y1:
                results.append((max(0, x1), max(0, y1), min(width, x2), min(height, y2)))
    return results


class SyntheticBlobDetector:
    """Zero-dependency detector finding high-contrast green targets in synthetic BGR frames."""

    def __init__(self, min_area_px: int = 120) -> None:
        self._min_area_px = min_area_px

    @property
    def name(self) -> str:
        return "synthetic-blob-v1"

    def detect(self, frame: FramePacket) -> list[Detection]:
        img = frame.image
        if img is None or not isinstance(img, np.ndarray) or img.ndim != 3:
            return [
                Detection(
                    bbox=BBox(x1=0.25, y1=0.25, x2=0.45, y2=0.65),
                    class_id=0,
                    class_name="person",
                    confidence=0.95,
                    detector_name=self.name,
                )
            ]

        if frame.pixel_format == "BGR":
            b_ch, g_ch, r_ch = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        else:
            r_ch, g_ch, b_ch = img[:, :, 0], img[:, :, 1], img[:, :, 2]

        mask = (g_ch > 180) & (b_ch < 120) & (r_ch < 120)
        pixel_boxes = _extract_mask_boxes(mask, min_area_px=self._min_area_px)

        detections: list[Detection] = []
        for x1, y1, x2, y2 in pixel_boxes:
            bbox = BBox.from_pixels(x1, y1, x2, y2, frame.width, frame.height, clamp=True)
            detections.append(
                Detection(
                    bbox=bbox,
                    class_id=0,
                    class_name="person",
                    confidence=0.95,
                    detector_name=self.name,
                )
            )
        return detections


class ScriptedDetector:
    """Deterministic detector returning pre-configured detection lists per call."""

    def __init__(self, script: Sequence[Sequence[Detection]]) -> None:
        self._script = [list(items) for items in script]
        self._index = 0

    @property
    def name(self) -> str:
        return "scripted-detector"

    def detect(self, frame: FramePacket) -> list[Detection]:
        if not self._script:
            return []
        idx = min(self._index, len(self._script) - 1)
        self._index += 1
        return list(self._script[idx])
