import { describe, expect, it } from 'vitest';
import type { CameraInfo } from '../api/types';
import { buildLayoutSlots, layoutSlotCount, selectVisibleCameras } from './layouts';

function cam(id: string): CameraInfo {
  return {
    camera_id: id,
    name: id,
    source_type: 'synthetic',
    enabled: true,
    target_fps: 10,
    width: 640,
    height: 480,
    health: {
      camera_id: id,
      source_kind: 'synthetic',
      status: 'running',
      frames_captured: 10,
      frames_dropped: 0,
      reconnect_attempts: 0,
      actual_fps: 10,
      processed_frames: 10,
      error_count: 0,
      p50_latency_ms: 5,
      p95_latency_ms: 8,
      active_tracks: 0,
      latest_detections: 0,
      last_error: null,
    },
  };
}

describe('layout helpers and activity-focus slot selection', () => {
  it('returns exact slot counts for all layouts including 1+5', () => {
    expect(layoutSlotCount('1x1')).toBe(1);
    expect(layoutSlotCount('2x2')).toBe(4);
    expect(layoutSlotCount('3x3')).toBe(9);
    expect(layoutSlotCount('4x4')).toBe(16);
    expect(layoutSlotCount('1+5')).toBe(6);
  });

  it('prioritizes cameras with movement and holds them for holdMs before swapping', () => {
    const cams = Array.from({ length: 10 }, (_, i) => cam(`cam-${i + 1}`));
    const now = 10_000;
    const activity: Record<string, number> = {
      'cam-2': 7_000, // 3s ago -> within 4s hold
      'cam-7': 9_500, // 0.5s ago -> active
      'cam-9': 9_800, // 0.2s ago -> active
    };
    const visible = selectVisibleCameras(
      cams,
      activity,
      '2x2',
      true,
      4_000,
      now,
      ['cam-1', 'cam-2', 'cam-3', 'cam-4']
    );
    const ids = visible.map((c) => c.camera_id);
    expect(ids).toHaveLength(4);
    expect(ids[0]).toBe('cam-2'); // pinned because still inside 4s hold window
    expect(ids).toContain('cam-9');
    expect(ids).toContain('cam-7');

    // After hold expires for cam-2 (now = 12_000, 5s since last activity), cam-8 can replace it
    const laterVisible = selectVisibleCameras(
      cams,
      { ...activity, 'cam-8': 11_900, 'cam-10': 11_800 },
      '2x2',
      true,
      4_000,
      12_000,
      ids
    );
    const laterIds = laterVisible.map((c) => c.camera_id);
    expect(laterIds).toContain('cam-8');
    expect(laterIds).toContain('cam-10');
    expect(laterIds).not.toContain('cam-2');
  });

  it('builds fixed layout slots with null placeholders and respects custom slot placement', () => {
    const c1 = cam('usb-1');
    const slots = buildLayoutSlots([c1], '1+5', { 3: 'usb-1' });
    expect(slots).toHaveLength(6);
    expect(slots[0]).toBeNull();
    expect(slots[3]?.camera_id).toBe('usb-1');
    expect(slots.filter((s) => s === null)).toHaveLength(5);
  });
});
