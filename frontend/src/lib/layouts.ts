import type { CameraInfo } from '../api/types';

export type LayoutMode = 'auto' | '1x1' | '2x2' | '3x3' | '4x4' | '1+5';

export function layoutSlotCount(mode: LayoutMode): number {
  switch (mode) {
    case '1x1':
      return 1;
    case '2x2':
      return 4;
    case '3x3':
      return 9;
    case '4x4':
      return 16;
    case '1+5':
      return 6;
    case 'auto':
    default:
      return Number.POSITIVE_INFINITY;
  }
}

/**
 * Choose which cameras occupy the visible layout slots.
 * When activityFocus is enabled and cameras exceed available slots, cameras with
 * current detections or activity within holdMs are prioritized while keeping
 * recently active visible cameras pinned until their hold window expires.
 */
export function selectVisibleCameras(
  cameras: CameraInfo[],
  lastActivityAtMs: Record<string, number>,
  mode: LayoutMode,
  activityFocus: boolean,
  holdMs: number,
  nowMs: number,
  prevVisibleIds: string[]
): CameraInfo[] {
  const maxSlots = layoutSlotCount(mode);
  if (!Number.isFinite(maxSlots) || cameras.length <= maxSlots) {
    return cameras;
  }
  if (!activityFocus) {
    return cameras.slice(0, maxSlots);
  }

  const byId = new Map(cameras.map((c) => [c.camera_id, c]));
  const isActive = (id: string) => {
    const ts = lastActivityAtMs[id];
    return ts !== undefined && nowMs - ts <= holdMs;
  };

  // 1. Keep currently visible cameras that are still within their motion hold window
  const chosen: string[] = [];
  for (const id of prevVisibleIds) {
    if (chosen.length >= maxSlots) break;
    if (byId.has(id) && isActive(id) && !chosen.includes(id)) {
      chosen.push(id);
    }
  }

  // 2. Add newly active cameras sorted by most recent activity
  const otherActive = cameras
    .map((c) => c.camera_id)
    .filter((id) => !chosen.includes(id) && isActive(id))
    .sort((a, b) => (lastActivityAtMs[b] ?? 0) - (lastActivityAtMs[a] ?? 0));

  for (const id of otherActive) {
    if (chosen.length >= maxSlots) break;
    chosen.push(id);
  }

  // 3. Fill any remaining idle slots keeping previous order first, then config order
  for (const id of prevVisibleIds) {
    if (chosen.length >= maxSlots) break;
    if (byId.has(id) && !chosen.includes(id)) {
      chosen.push(id);
    }
  }
  for (const cam of cameras) {
    if (chosen.length >= maxSlots) break;
    if (!chosen.includes(cam.camera_id)) {
      chosen.push(cam.camera_id);
    }
  }

  return chosen.map((id) => byId.get(id)!).filter(Boolean);
}

/**
 * Build fixed-length layout slots (with null placeholders for empty slots) respecting
 * custom user slot assignments so cameras can be dragged/moved into any slot even when
 * other slots are empty.
 */
export function buildLayoutSlots(
  visibleCameras: CameraInfo[],
  mode: LayoutMode,
  slotAssignments: Record<number, string>
): Array<CameraInfo | null> {
  const maxSlots = layoutSlotCount(mode);
  if (!Number.isFinite(maxSlots)) {
    return visibleCameras;
  }

  const byId = new Map(visibleCameras.map((c) => [c.camera_id, c]));
  const slots: Array<CameraInfo | null> = Array.from({ length: maxSlots }, () => null);
  const placed = new Set<string>();

  // 1. Place explicitly assigned cameras into their chosen slot indices
  for (let i = 0; i < maxSlots; i += 1) {
    const assignedId = slotAssignments[i];
    if (assignedId && byId.has(assignedId) && !placed.has(assignedId)) {
      slots[i] = byId.get(assignedId)!;
      placed.add(assignedId);
    }
  }

  // 2. Place remaining unassigned visible cameras into earliest free slots
  let nextFree = 0;
  for (const cam of visibleCameras) {
    if (placed.has(cam.camera_id)) continue;
    while (nextFree < maxSlots && slots[nextFree] !== null) nextFree += 1;
    if (nextFree >= maxSlots) break;
    slots[nextFree] = cam;
    placed.add(cam.camera_id);
  }

  return slots;
}
