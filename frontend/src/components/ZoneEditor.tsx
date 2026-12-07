import { useEffect, useState } from 'react';
import { putZones } from '../api/client';
import type { AlertSeverity, Point2D, Zone } from '../api/types';

interface ZoneEditorProps {
  cameraId: string;
  zones: Zone[];
  drawingMode: boolean;
  draftPolygon: Point2D[];
  onStartDraw: () => void;
  onCancelDraw: () => void;
  onZonesUpdated: (zones: Zone[]) => void;
}

export function ZoneEditor({
  cameraId,
  zones,
  drawingMode,
  draftPolygon,
  onStartDraw,
  onCancelDraw,
  onZonesUpdated,
}: ZoneEditorProps) {
  const [showForm, setShowForm] = useState(false);
  const [name, setName] = useState('');
  const [severity, setSeverity] = useState<AlertSeverity>('warning');
  const [targetClassesText, setTargetClassesText] = useState('');
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!drawingMode) return;
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === 'Escape') {
        setShowForm(false);
        onCancelDraw();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [drawingMode, onCancelDraw]);

  const handleSave = async (ev: React.FormEvent) => {
    ev.preventDefault();
    if (draftPolygon.length < 3 || !name.trim()) return;
    setSaving(true);
    setError(null);
    try {
      const targetClasses = targetClassesText
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      const newZone: Zone = {
        zone_id: `zone-${Date.now().toString(36)}`,
        name: name.trim(),
        camera_id: cameraId,
        polygon: draftPolygon,
        severity,
        enabled: true,
        target_classes: targetClasses,
      };
      const saved = await putZones(cameraId, [...zones, newZone]);
      onZonesUpdated(saved);
      setName('');
      setTargetClassesText('');
      setShowForm(false);
      onCancelDraw();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save zone');
    } finally {
      setSaving(false);
    }
  };

  const handleDelete = async (zoneId: string) => {
    setSaving(true);
    setError(null);
    try {
      const remaining = zones.filter((z) => z.zone_id !== zoneId);
      const saved = await putZones(cameraId, remaining);
      onZonesUpdated(saved);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete zone');
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="panel-card zone-editor">
      <h2>Polygon Zones ({zones.length})</h2>
      <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
        {!drawingMode ? (
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => {
              setShowForm(false);
              onStartDraw();
            }}
          >
            Draw zone
          </button>
        ) : (
          <>
            <span className="muted">
              Click on video to add points ({draftPolygon.length} pts). Esc cancels.
            </span>
            <button
              type="button"
              className="btn btn-primary"
              disabled={draftPolygon.length < 3}
              onClick={() => setShowForm(true)}
            >
              Finish
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => {
                setShowForm(false);
                onCancelDraw();
              }}
            >
              Cancel
            </button>
          </>
        )}
      </div>

      {showForm && (
        <form className="zone-form" onSubmit={handleSave}>
          <input
            type="text"
            placeholder="Zone name (e.g. Entrance)"
            value={name}
            onChange={(e) => setName(e.target.value)}
            required
          />
          <select
            value={severity}
            onChange={(e) => setSeverity(e.target.value as AlertSeverity)}
          >
            <option value="warning">warning</option>
            <option value="critical">critical</option>
          </select>
          <input
            type="text"
            placeholder="Target classes (comma list, optional)"
            value={targetClassesText}
            onChange={(e) => setTargetClassesText(e.target.value)}
          />
          <button type="submit" className="btn btn-primary" disabled={saving}>
            {saving ? 'Saving...' : 'Save'}
          </button>
        </form>
      )}

      {error && <div style={{ color: '#ef4444', fontSize: 12 }}>{error}</div>}

      <div className="zone-list">
        {zones.length === 0 && <span className="muted">No zones configured for this camera.</span>}
        {zones.map((z) => (
          <div key={z.zone_id} className="zone-item">
            <div>
              <strong>{z.name}</strong>{' '}
              <span className="muted">
                [{z.severity}] · {z.polygon.length} pts
                {z.target_classes.length > 0 ? ` · ${z.target_classes.join(', ')}` : ''}
              </span>
            </div>
            <button
              type="button"
              className="btn btn-danger"
              disabled={saving}
              onClick={() => handleDelete(z.zone_id)}
            >
              Delete
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
