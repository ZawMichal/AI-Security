import type { BBox, Point2D, Track } from '../api/types';

export function normToPx(nx: number, ny: number, width: number, height: number): [number, number] {
  return [nx * width, ny * height];
}

export function pxToNorm(px: number, py: number, width: number, height: number): Point2D {
  const safeW = width > 0 ? width : 1;
  const safeH = height > 0 ? height : 1;
  return {
    x: Math.min(1, Math.max(0, px / safeW)),
    y: Math.min(1, Math.max(0, py / safeH)),
  };
}

export function pointInPolygon(x: number, y: number, polygon: Point2D[]): boolean {
  if (polygon.length < 3) return false;
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x;
    const yi = polygon[i].y;
    const xj = polygon[j].x;
    const yj = polygon[j].y;
    const intersects =
      (yi > y) !== (yj > y) &&
      x < ((xj - xi) * (y - yi)) / (yj !== yi ? yj - yi : 1e-12) + xi;
    if (intersects) inside = !inside;
  }
  return inside;
}

export function hitTestTracks(tracks: Track[], nx: number, ny: number): Track | null {
  let best: Track | null = null;
  let bestArea = Number.POSITIVE_INFINITY;
  for (const track of tracks) {
    const { x1, y1, x2, y2 } = track.bbox;
    if (nx >= x1 && nx <= x2 && ny >= y1 && ny <= y2) {
      const area = (x2 - x1) * (y2 - y1);
      if (area < bestArea) {
        bestArea = area;
        best = track;
      }
    }
  }
  return best;
}

export function extrapolateBBox(
  bbox: BBox,
  vxPerS: number,
  vyPerS: number,
  dtSec: number,
  maxDtSec = 0.22,
  damping = 0.85
): BBox {
  const clampedDt = Math.max(0, Math.min(maxDtSec, dtSec)) * damping;
  if (clampedDt === 0 || (vxPerS === 0 && vyPerS === 0)) {
    return bbox;
  }
  const w = Math.max(0, bbox.x2 - bbox.x1);
  const h = Math.max(0, bbox.y2 - bbox.y1);
  const dx = vxPerS * clampedDt;
  const dy = vyPerS * clampedDt;
  const x1 = Math.max(0, Math.min(1 - w, bbox.x1 + dx));
  const y1 = Math.max(0, Math.min(1 - h, bbox.y1 + dy));
  return {
    x1,
    y1,
    x2: Math.min(1, x1 + w),
    y2: Math.min(1, y1 + h),
  };
}

export function lerpBBox(from: BBox, to: BBox, alpha: number): BBox {
  const t = Math.max(0, Math.min(1, alpha));
  return {
    x1: from.x1 + (to.x1 - from.x1) * t,
    y1: from.y1 + (to.y1 - from.y1) * t,
    x2: from.x2 + (to.x2 - from.x2) * t,
    y2: from.y2 + (to.y2 - from.y2) * t,
  };
}

export function classColor(name: string): string {
  if (name === 'person') return '#38bdf8';
  let hash = 0;
  for (let i = 0; i < name.length; i += 1) {
    hash = (hash * 31 + name.charCodeAt(i)) >>> 0;
  }
  const hue = hash % 360;
  return `hsl(${hue}, 78%, 60%)`;
}
