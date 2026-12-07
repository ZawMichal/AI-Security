import { useEffect, useRef, useState } from 'react';
import type {
  BBox,
  CameraHealthSummary,
  CameraInfo,
  FrameMessage,
  LayerVisibility,
  Point2D,
  RuntimeSettings,
  SelectedTrackRef,
  Zone,
} from '../api/types';
import {
  classColor,
  extrapolateBBox,
  hitTestTracks,
  lerpBBox,
  normToPx,
  pxToNorm,
} from '../lib/geometry';

interface CameraTileProps {
  camera: CameraInfo;
  frame?: FrameMessage;
  lastFrameAt?: number;
  lastActivityAt?: number;
  health?: CameraHealthSummary;
  zones: Zone[];
  visibility: LayerVisibility;
  settings: RuntimeSettings;
  selectedTrack: SelectedTrackRef | null;
  focused?: boolean;
  activityFocus?: boolean;
  drawingMode?: boolean;
  draftPolygon?: Point2D[];
  onSelectTrack: (ref: SelectedTrackRef | null) => void;
  onAddDraftPoint?: (pt: Point2D) => void;
  onToggleFocus: () => void;
  onToggleRun: () => void;
  onRemove: () => void;
}

export function CameraTile({
  camera,
  frame,
  lastFrameAt,
  lastActivityAt,
  health,
  zones,
  visibility,
  settings,
  selectedTrack,
  focused = false,
  activityFocus = false,
  drawingMode = false,
  draftPolygon = [],
  onSelectTrack,
  onAddDraftPoint,
  onToggleFocus,
  onToggleRun,
  onRemove,
}: CameraTileProps) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameReceivedPerfRef = useRef<number>(performance.now());
  const displayBoxesRef = useRef<Map<number, BBox>>(new Map());
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    frameReceivedPerfRef.current = performance.now();
    if (!frame) {
      displayBoxesRef.current.clear();
      return;
    }
    const activeIds = new Set(frame.tracks.map((t) => t.track_id));
    for (const key of displayBoxesRef.current.keys()) {
      if (!activeIds.has(key)) displayBoxesRef.current.delete(key);
    }
  }, [frame]);

  useEffect(() => {
    const id = window.setInterval(() => setNowMs(Date.now()), 500);
    return () => window.clearInterval(id);
  }, []);

  useEffect(() => {
    const el = wrapRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const { width, height } = entry.contentRect;
        setSize({ width, height });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || size.width <= 0 || size.height <= 0) return;

    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.round(size.width * dpr);
    const targetH = Math.round(size.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const drawOverlay = (nowPerf: number) => {
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, size.width, size.height);

      // 1. Zones
      if (visibility.zones) {
        for (const zone of zones) {
          if (zone.polygon.length < 3) continue;
          ctx.save();
          ctx.beginPath();
          zone.polygon.forEach((pt, idx) => {
            const [px, py] = normToPx(pt.x, pt.y, size.width, size.height);
            if (idx === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.closePath();
          const isCrit = zone.severity === 'critical';
          ctx.fillStyle = isCrit ? 'rgba(239, 68, 68, 0.25)' : 'rgba(245, 158, 11, 0.25)';
          ctx.strokeStyle = isCrit ? '#ef4444' : '#f59e0b';
          ctx.lineWidth = 2;
          ctx.fill();
          ctx.stroke();

          const [lx, ly] = normToPx(zone.polygon[0].x, zone.polygon[0].y, size.width, size.height);
          ctx.font = '600 12px Inter, sans-serif';
          ctx.fillStyle = isCrit ? '#fecaca' : '#fde68a';
          ctx.fillText(zone.name, lx + 4, Math.max(14, ly + 14));
          ctx.restore();
        }
      }

      // 2. Draft polygon while drawing
      if (drawingMode && draftPolygon.length > 0) {
        ctx.save();
        ctx.beginPath();
        draftPolygon.forEach((pt, idx) => {
          const [px, py] = normToPx(pt.x, pt.y, size.width, size.height);
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.stroke();
        for (const pt of draftPolygon) {
          const [px, py] = normToPx(pt.x, pt.y, size.width, size.height);
          ctx.fillStyle = '#38bdf8';
          ctx.beginPath();
          ctx.arc(px, py, 4, 0, Math.PI * 2);
          ctx.fill();
        }
        ctx.restore();
      }

      // 3. Tracks with optional 60Hz smooth velocity extrapolation + Top-K object & identity similarity labels
      if (camera.enabled && frame && visibility.boxes) {
        const dtSec = Math.max(0, (nowPerf - frameReceivedPerfRef.current) / 1000);
        const smooth = settings.smooth_overlay_boxes;
        for (const trk of frame.tracks) {
          if (visibility.hiddenClasses.includes(trk.class_name)) continue;

          let drawBox = trk.bbox;
          if (smooth) {
            const predicted = extrapolateBBox(
              trk.bbox,
              trk.vx_per_s ?? 0,
              trk.vy_per_s ?? 0,
              dtSec
            );
            const prev = displayBoxesRef.current.get(trk.track_id);
            drawBox = prev ? lerpBBox(prev, predicted, 0.35) : predicted;
            displayBoxesRef.current.set(trk.track_id, drawBox);
          } else {
            displayBoxesRef.current.set(trk.track_id, trk.bbox);
          }

          const [x1, y1] = normToPx(drawBox.x1, drawBox.y1, size.width, size.height);
          const [x2, y2] = normToPx(drawBox.x2, drawBox.y2, size.width, size.height);
          const isSelected =
            selectedTrack?.cameraId === camera.camera_id &&
            selectedTrack?.trackId === trk.track_id;
          const color = classColor(trk.class_name);

          ctx.save();
          ctx.strokeStyle = isSelected ? '#ffffff' : color;
          ctx.lineWidth = isSelected ? 3.5 : 2;
          ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

          if (visibility.labels && trk.confidence >= settings.min_label_confidence) {
            const lines: string[] = [];
            const idPart = visibility.trackIds ? ` #${trk.track_id}` : '';
            const topClasses =
              trk.top_k_classes && trk.top_k_classes.length > 0
                ? trk.top_k_classes.slice(0, settings.top_k_labels)
                : [{ class_id: trk.class_id, class_name: trk.class_name, confidence: trk.confidence }];

            lines.push(
              `${topClasses[0].class_name}${idPart} ${Math.round(topClasses[0].confidence * 100)}%`
            );
            for (let i = 1; i < topClasses.length; i += 1) {
              lines.push(
                `  alt: ${topClasses[i].class_name} ${Math.round(topClasses[i].confidence * 100)}%`
              );
            }

            // Honest similarity display for person tracks (never probability)
            if (trk.class_name === 'person' && trk.identity) {
              const topIds = trk.identity.top_k.slice(0, settings.top_k_identities);
              if (topIds.length > 0) {
                const parts = topIds.map((c) => `${c.display_name} ${c.similarity.toFixed(2)} sim`);
                if (trk.identity.status !== 'matched') parts.push('Unknown');
                lines.push(parts.join(' | '));
              } else if (trk.identity.status === 'unknown') {
                lines.push('Identity: Unknown');
              }
            }

            ctx.font = '600 11px Inter, sans-serif';
            const padX = 5;
            const lineH = 15;
            const boxW = Math.max(...lines.map((l) => ctx.measureText(l).width)) + padX * 2;
            const boxH = lines.length * lineH + 4;
            const labelY = Math.max(0, y1 - boxH);
            ctx.fillStyle = 'rgba(11, 15, 23, 0.86)';
            ctx.fillRect(x1, labelY, boxW, boxH);
            ctx.fillStyle = isSelected ? '#ffffff' : color;
            lines.forEach((line, idx) => {
              ctx.fillText(line, x1 + padX, labelY + (idx + 1) * lineH - 2);
            });
          }
          ctx.restore();
        }
      }
    };

    const shouldAnimate =
      settings.smooth_overlay_boxes &&
      camera.enabled &&
      visibility.boxes &&
      !!frame &&
      frame.tracks.length > 0;

    if (!shouldAnimate) {
      drawOverlay(performance.now());
      return;
    }

    let rafId = 0;
    const tick = (ts: number) => {
      drawOverlay(ts);
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, [
    size,
    frame,
    zones,
    visibility,
    settings,
    selectedTrack,
    drawingMode,
    draftPolygon,
    camera.camera_id,
    camera.enabled,
  ]);

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const pt = pxToNorm(e.clientX - rect.left, e.clientY - rect.top, rect.width, rect.height);

    if (drawingMode && onAddDraftPoint) {
      onAddDraftPoint(pt);
      return;
    }
    if (!frame || !camera.enabled) return;
    const visibleTracks = frame.tracks
      .filter((t) => !visibility.hiddenClasses.includes(t.class_name))
      .map((t) => ({
        ...t,
        bbox: displayBoxesRef.current.get(t.track_id) ?? t.bbox,
      }));
    const hit = hitTestTracks(visibleTracks, pt.x, pt.y);
    onSelectTrack(hit ? { cameraId: camera.camera_id, trackId: hit.track_id } : null);
  };

  const w = frame?.width || camera.width || 16;
  const h = frame?.height || camera.height || 9;
  const status = health?.status ?? camera.health.status;
  const isPaused = !camera.enabled || status === 'stopped';
  const noSignal = !isPaused && (lastFrameAt === undefined || nowMs - lastFrameAt > 3000);
  const fps = health?.actual_fps ?? camera.health.actual_fps;
  const aiFps = health?.ai_fps ?? camera.health.ai_fps ?? 0;
  const p50 = health?.p50_latency_ms ?? camera.health.p50_latency_ms;
  const lastError = health?.last_error ?? camera.health.last_error;

  const holdMs = settings.motion_hold_seconds * 1000;
  const sinceActivity = lastActivityAt !== undefined ? nowMs - lastActivityAt : Number.POSITIVE_INFINITY;
  const inMotionHold = activityFocus && sinceActivity <= holdMs;

  return (
    <div className={`camera-tile ${inMotionHold ? 'motion-active' : ''}`}>
      <div className="tile-header">
        <div className="tile-title">
          <span>{camera.name}</span>
          {inMotionHold && (
            <span className="badge">
              Motion · {Math.max(0, (holdMs - sinceActivity) / 1000).toFixed(1)}s
            </span>
          )}
        </div>
        <div className="tile-meta">
          <span>{isPaused ? 'paused' : status}</span>
          <span title="Live video preview FPS / AI detection FPS">
            {settings.detached_preview && aiFps > 0
              ? `${fps.toFixed(0)}v / ${aiFps.toFixed(0)}ai fps`
              : `${fps.toFixed(1)} fps`}
          </span>
          <span>{p50.toFixed(0)} ms</span>
          <button type="button" className="btn" onClick={onToggleRun}>
            {isPaused ? 'Start' : 'Stop'}
          </button>
          <button type="button" className="btn" onClick={onToggleFocus}>
            {focused ? 'Grid' : 'Expand'}
          </button>
          <button type="button" className="btn btn-danger" onClick={onRemove}>
            Remove
          </button>
        </div>
      </div>
      <div ref={wrapRef} className="viewport-wrap" style={{ aspectRatio: `${w} / ${h}` }}>
        {!isPaused && (
          <img
            src={`/api/cameras/${encodeURIComponent(camera.camera_id)}/stream.mjpg`}
            alt={camera.name}
          />
        )}
        <canvas ref={canvasRef} onClick={handleCanvasClick} />
        {isPaused && <div className="no-signal-banner paused">Feed paused — click Start</div>}
        {noSignal && (
          <div className="no-signal-banner">
            <div>No signal{status === 'reconnecting' ? ' (reconnecting...)' : ''}</div>
            {lastError && <div className="muted" style={{ marginTop: 4 }}>{lastError}</div>}
          </div>
        )}
      </div>
    </div>
  );
}
