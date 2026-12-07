import { describe, expect, it } from 'vitest';
import {
  classColor,
  extrapolateBBox,
  hitTestTracks,
  lerpBBox,
  normToPx,
  pointInPolygon,
  pxToNorm,
} from './geometry';
import type { Track } from '../api/types';

function makeTrack(id: number, x1: number, y1: number, x2: number, y2: number): Track {
  return {
    track_id: id,
    camera_id: 'cam-1',
    bbox: { x1, y1, x2, y2 },
    class_id: 0,
    class_name: 'person',
    confidence: 0.9,
    age_frames: 5,
    hits: 5,
    time_since_update: 0,
    first_seen_monotonic_s: 1,
    last_seen_monotonic_s: 2,
    identity: null,
  };
}

describe('geometry helpers', () => {
  it('converts normalized <-> pixel coordinates and clamps', () => {
    expect(normToPx(0.25, 0.5, 800, 600)).toEqual([200, 300]);
    expect(pxToNorm(200, 300, 800, 600)).toEqual({ x: 0.25, y: 0.5 });
    expect(pxToNorm(-20, 999, 800, 600)).toEqual({ x: 0, y: 1 });
  });

  it('checks pointInPolygon accurately including concave shapes', () => {
    const poly = [
      { x: 0.1, y: 0.1 },
      { x: 0.9, y: 0.1 },
      { x: 0.9, y: 0.9 },
      { x: 0.5, y: 0.4 },
      { x: 0.1, y: 0.9 },
    ];
    expect(pointInPolygon(0.2, 0.2, poly)).toBe(true);
    expect(pointInPolygon(0.5, 0.75, poly)).toBe(false);
    expect(pointInPolygon(0.05, 0.5, poly)).toBe(false);
  });

  it('picks smallest-area box in hitTestTracks', () => {
    const outer = makeTrack(1, 0.1, 0.1, 0.8, 0.8);
    const inner = makeTrack(2, 0.3, 0.3, 0.5, 0.5);
    expect(hitTestTracks([outer, inner], 0.4, 0.4)?.track_id).toBe(2);
    expect(hitTestTracks([outer, inner], 0.15, 0.15)?.track_id).toBe(1);
    expect(hitTestTracks([outer, inner], 0.95, 0.95)).toBeNull();
  });

  it('returns deterministic colors per class', () => {
    expect(classColor('person')).toBe('#38bdf8');
    expect(classColor('car')).toBe(classColor('car'));
  });

  it('extrapolates bounding boxes with damping, maxDt cap, and [0, 1] clamping', () => {
    const box = { x1: 0.2, y1: 0.2, x2: 0.4, y2: 0.5 };
    const moved = extrapolateBBox(box, 0.5, -0.2, 0.1, 0.22, 1.0);
    expect(moved.x1).toBeCloseTo(0.25, 5);
    expect(moved.x2).toBeCloseTo(0.45, 5);
    expect(moved.y1).toBeCloseTo(0.18, 5);
    expect(moved.y2).toBeCloseTo(0.48, 5);

    // Clamps inside [0, 1] while preserving box dimensions
    const clamped = extrapolateBBox({ x1: 0.85, y1: 0.05, x2: 0.95, y2: 0.25 }, 2.0, -2.0, 0.2, 0.22, 1.0);
    expect(clamped.x2).toBeCloseTo(1.0, 5);
    expect(clamped.x1).toBeCloseTo(0.9, 5);
    expect(clamped.y1).toBeCloseTo(0.0, 5);
    expect(clamped.y2).toBeCloseTo(0.2, 5);

    // Caps dtSec at maxDtSec so stale frames do not drift forever
    const capped = extrapolateBBox(box, 0.5, 0, 10.0, 0.2, 1.0);
    expect(capped.x1).toBeCloseTo(0.3, 5);
  });

  it('interpolates bounding boxes smoothly with lerpBBox', () => {
    const a = { x1: 0.1, y1: 0.2, x2: 0.3, y2: 0.4 };
    const b = { x1: 0.3, y1: 0.4, x2: 0.5, y2: 0.6 };
    const mid = lerpBBox(a, b, 0.5);
    expect(mid.x1).toBeCloseTo(0.2, 5);
    expect(mid.y1).toBeCloseTo(0.3, 5);
    expect(mid.x2).toBeCloseTo(0.4, 5);
    expect(mid.y2).toBeCloseTo(0.5, 5);
  });
});
