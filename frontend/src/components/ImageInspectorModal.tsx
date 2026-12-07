import { useEffect, useRef, useState } from 'react';
import type { Detection } from '../api/types';
import { classColor } from '../lib/geometry';

interface ImageInspectorModalProps {
  open: boolean;
  title: string;
  imageUrl: string;
  secondaryImageUrl?: string;
  secondaryLabel?: string;
  primaryLabel?: string;
  rawDetections?: Detection[];
  initialThreshold?: number;
  onClose: () => void;
}

export function ImageInspectorModal({
  open,
  title,
  imageUrl,
  secondaryImageUrl,
  primaryLabel = 'Full Scene',
  secondaryLabel = 'Face / Object Crop',
  rawDetections = [],
  initialThreshold = 0.35,
  onClose,
}: ImageInspectorModalProps) {
  const [viewMode, setViewMode] = useState<'primary' | 'secondary'>('primary');
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const dragStartRef = useRef({ x: 0, y: 0, panX: 0, panY: 0 });

  const [threshold, setThreshold] = useState(initialThreshold);
  const [naturalSize, setNaturalSize] = useState({ w: 0, h: 0 });
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    if (open) {
      setViewMode('primary');
      setZoom(1);
      setPan({ x: 0, y: 0 });
      setThreshold(initialThreshold);
    }
  }, [open, imageUrl, initialThreshold]);

  const showOverlay = viewMode === 'primary' && rawDetections.length > 0;
  const visibleDetections = rawDetections.filter((d) => d.confidence >= threshold);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !showOverlay || naturalSize.w <= 0 || naturalSize.h <= 0) return;

    canvas.width = naturalSize.w;
    canvas.height = naturalSize.h;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, naturalSize.w, naturalSize.h);
    for (const det of visibleDetections) {
      const x1 = det.bbox.x1 * naturalSize.w;
      const y1 = det.bbox.y1 * naturalSize.h;
      const x2 = det.bbox.x2 * naturalSize.w;
      const y2 = det.bbox.y2 * naturalSize.h;
      const color = classColor(det.class_name);

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(2, naturalSize.w / 320);
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      const label = `${det.class_name} ${Math.round(det.confidence * 100)}%`;
      const fontSize = Math.max(12, Math.round(naturalSize.w / 55));
      ctx.font = `600 ${fontSize}px Inter, sans-serif`;
      const textW = ctx.measureText(label).width;
      const pad = 5;
      const boxH = fontSize + 8;
      const ly = Math.max(0, y1 - boxH);
      ctx.fillStyle = 'rgba(11, 15, 23, 0.86)';
      ctx.fillRect(x1, ly, textW + pad * 2, boxH);
      ctx.fillStyle = color;
      ctx.fillText(label, x1 + pad, ly + fontSize + 2);
      ctx.restore();
    }
  }, [showOverlay, naturalSize, visibleDetections]);

  if (!open) return null;

  const activeUrl = viewMode === 'secondary' && secondaryImageUrl ? secondaryImageUrl : imageUrl;

  const handleWheel = (ev: React.WheelEvent) => {
    ev.preventDefault();
    const delta = ev.deltaY < 0 ? 0.25 : -0.25;
    setZoom((z) => Math.min(4, Math.max(0.5, Number((z + delta).toFixed(2)))));
  };

  const handleMouseDown = (ev: React.MouseEvent) => {
    setDragging(true);
    dragStartRef.current = { x: ev.clientX, y: ev.clientY, panX: pan.x, panY: pan.y };
  };

  const handleMouseMove = (ev: React.MouseEvent) => {
    if (!dragging) return;
    setPan({
      x: dragStartRef.current.panX + (ev.clientX - dragStartRef.current.x),
      y: dragStartRef.current.panY + (ev.clientY - dragStartRef.current.y),
    });
  };

  const handleMouseUp = () => setDragging(false);

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-card inspector-modal"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <h2>{title}</h2>
          <button type="button" className="btn" onClick={onClose}>
            Close
          </button>
        </div>

        <div className="modal-toolbar">
          {secondaryImageUrl && (
            <div className="preset-group">
              <button
                type="button"
                className={`btn ${viewMode === 'primary' ? 'btn-primary' : ''}`}
                onClick={() => {
                  setViewMode('primary');
                  setZoom(1);
                  setPan({ x: 0, y: 0 });
                }}
              >
                {primaryLabel}
              </button>
              <button
                type="button"
                className={`btn ${viewMode === 'secondary' ? 'btn-primary' : ''}`}
                onClick={() => {
                  setViewMode('secondary');
                  setZoom(1);
                  setPan({ x: 0, y: 0 });
                }}
              >
                {secondaryLabel}
              </button>
            </div>
          )}

          <div className="preset-group">
            <button
              type="button"
              className="btn"
              onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
            >
              Zoom -
            </button>
            <span className="muted">{Math.round(zoom * 100)}%</span>
            <button
              type="button"
              className="btn"
              onClick={() => setZoom((z) => Math.min(4, Number((z + 0.25).toFixed(2))))}
            >
              Zoom +
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => {
                setZoom(1);
                setPan({ x: 0, y: 0 });
              }}
            >
              Reset
            </button>
          </div>

          {showOverlay && (
            <div className="preset-group" style={{ flex: 1, minWidth: 260 }}>
              <span className="muted">
                Saved-Image Threshold: <strong>{Math.round(threshold * 100)}%</strong> (
                {visibleDetections.length}/{rawDetections.length} boxes)
              </span>
              <input
                type="range"
                min={0.05}
                max={0.95}
                step={0.05}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
              />
            </div>
          )}
        </div>

        <div
          className="inspector-stage"
          onWheel={handleWheel}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
        >
          <div
            className="inspector-transform"
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
              cursor: dragging ? 'grabbing' : 'grab',
            }}
          >
            <div className="inspector-img-wrap">
              <img
                src={activeUrl}
                alt={title}
                draggable={false}
                onLoad={(e) => {
                  const img = e.currentTarget;
                  setNaturalSize({ w: img.naturalWidth, h: img.naturalHeight });
                }}
              />
              {showOverlay && <canvas ref={canvasRef} className="inspector-canvas" />}
            </div>
          </div>
        </div>
        <div className="muted">
          Scroll to zoom (50%–400%), drag to pan. Lower the confidence slider on saved scene
          snapshots to reveal lower-confidence YOLO detections without re-running the camera.
        </div>
      </div>
    </div>
  );
}
