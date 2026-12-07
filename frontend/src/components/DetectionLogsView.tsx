import { useCallback, useEffect, useRef, useState } from 'react';
import {
  deleteDetection,
  detectionCsvUrl,
  getClasses,
  getSimilarDetections,
  queryDetections,
} from '../api/client';
import type {
  CameraInfo,
  DetectionLogRecord,
  SimilarDetectionMatch,
} from '../api/types';
import { ImageInspectorModal } from './ImageInspectorModal';

interface DetectionLogsViewProps {
  cameras: CameraInfo[];
  defaultThreshold: number;
  onRequireAdmin: () => void;
}

function formatDuration(sec: number): string {
  if (sec < 1) return '< 1s';
  if (sec < 60) return `${sec.toFixed(1)}s`;
  const m = Math.floor(sec / 60);
  const s = Math.round(sec % 60);
  return `${m}m ${s}s`;
}

export function DetectionLogsView({
  cameras,
  defaultThreshold,
  onRequireAdmin,
}: DetectionLogsViewProps) {
  const [items, setItems] = useState<DetectionLogRecord[]>([]);
  const [total, setTotal] = useState(0);
  const [classes, setClasses] = useState<string[]>([]);

  const [cameraFilter, setCameraFilter] = useState('');
  const [classFilter, setClassFilter] = useState('');
  const [identityFilter, setIdentityFilter] = useState('');
  const [minConf, setMinConf] = useState<number>(0);
  const [search, setSearch] = useState('');
  const [sortBy, setSortBy] = useState('last_seen_utc');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Enlarge/Zoom + Re-threshold Inspector state
  const [inspectRec, setInspectRec] = useState<DetectionLogRecord | null>(null);

  // Video clip playback state (jump to detection timestamp)
  const [clipRec, setClipRec] = useState<DetectionLogRecord | null>(null);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  // Similar-appearances modal state
  const [similarTarget, setSimilarTarget] = useState<DetectionLogRecord | null>(null);
  const [similarMatches, setSimilarMatches] = useState<SimilarDetectionMatch[]>([]);
  const [loadingSimilar, setLoadingSimilar] = useState(false);

  const loadLogs = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await queryDetections({
        camera_id: cameraFilter || undefined,
        class_name: classFilter || undefined,
        identity_status: identityFilter || undefined,
        min_confidence: minConf > 0 ? minConf : undefined,
        search: search.trim() || undefined,
        sort_by: sortBy,
        sort_dir: sortDir,
        limit: 150,
      });
      setItems(res.items);
      setTotal(res.total);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load detection logs');
    } finally {
      setLoading(false);
    }
  }, [cameraFilter, classFilter, identityFilter, minConf, search, sortBy, sortDir]);

  useEffect(() => {
    void loadLogs();
  }, [loadLogs]);

  useEffect(() => {
    getClasses().then(setClasses).catch(() => {});
  }, []);

  const toggleSort = (col: string) => {
    if (sortBy === col) {
      setSortDir((prev) => (prev === 'desc' ? 'asc' : 'desc'));
    } else {
      setSortBy(col);
      setSortDir('desc');
    }
  };

  const handleFindSimilar = async (rec: DetectionLogRecord) => {
    setSimilarTarget(rec);
    setSimilarMatches([]);
    setLoadingSimilar(true);
    try {
      const res = await getSimilarDetections(rec.event_id, 0.55);
      setSimilarMatches(res.matches);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to search prior appearances');
    } finally {
      setLoadingSimilar(false);
    }
  };

  const handleDeleteRow = async (eventId: string) => {
    setError(null);
    try {
      await deleteDetection(eventId);
      await loadLogs();
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Delete failed';
      if (msg.includes('403')) onRequireAdmin();
      setError(msg);
    }
  };

  const csvHref = detectionCsvUrl({
    camera_id: cameraFilter || undefined,
    class_name: classFilter || undefined,
    identity_status: identityFilter || undefined,
    min_confidence: minConf > 0 ? minConf : undefined,
    search: search.trim() || undefined,
    sort_by: sortBy,
    sort_dir: sortDir,
  });

  return (
    <div className="panel-card">
      <div className="row-between">
        <div>
          <h2 style={{ border: 'none', paddingBottom: 0 }}>
            Detection Logs ({total} sessions)
          </h2>
          <span className="muted">
            Click any snapshot to zoom & adjust confidence threshold on the saved frame. Re-appearances
            within the grace window are merged into one session with duration. Only 1 scene + 1 crop
            are stored per session (never 300 images).
          </span>
        </div>
        <div className="preset-group">
          <button type="button" className="btn" onClick={() => void loadLogs()}>
            {loading ? 'Refreshing...' : 'Refresh'}
          </button>
          <a className="btn btn-primary" href={csvHref} download="detections.csv">
            Export CSV
          </a>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      <div className="modal-toolbar">
        <select value={cameraFilter} onChange={(e) => setCameraFilter(e.target.value)}>
          <option value="">All Cameras</option>
          {cameras.map((c) => (
            <option key={c.camera_id} value={c.camera_id}>
              {c.name} ({c.camera_id})
            </option>
          ))}
        </select>

        <select value={classFilter} onChange={(e) => setClassFilter(e.target.value)}>
          <option value="">All Classes</option>
          {classes.map((cls) => (
            <option key={cls} value={cls}>
              {cls}
            </option>
          ))}
        </select>

        <select value={identityFilter} onChange={(e) => setIdentityFilter(e.target.value)}>
          <option value="">All Identities</option>
          <option value="matched">Matched Person</option>
          <option value="unknown">Unknown Person</option>
          <option value="low_quality">Low Quality</option>
        </select>

        <select value={String(minConf)} onChange={(e) => setMinConf(Number(e.target.value))}>
          <option value="0">Any Confidence</option>
          <option value="0.3">≥ 30%</option>
          <option value="0.5">≥ 50%</option>
          <option value="0.75">≥ 75%</option>
        </select>

        <input
          type="text"
          placeholder="Search class, person, camera..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />
      </div>

      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Snapshot</th>
              <th className="sortable" onClick={() => toggleSort('first_seen_utc')}>
                Detected At {sortBy === 'first_seen_utc' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
              </th>
              <th className="sortable" onClick={() => toggleSort('duration_seconds')}>
                Duration {sortBy === 'duration_seconds' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
              </th>
              <th className="sortable" onClick={() => toggleSort('camera_id')}>
                Camera {sortBy === 'camera_id' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
              </th>
              <th className="sortable" onClick={() => toggleSort('class_name')}>
                Class {sortBy === 'class_name' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
              </th>
              <th className="sortable" onClick={() => toggleSort('confidence')}>
                Peak Conf {sortBy === 'confidence' ? (sortDir === 'desc' ? '↓' : '↑') : ''}
              </th>
              <th className="sortable" onClick={() => toggleSort('display_name')}>
                Identity / Similarity
              </th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            {items.length === 0 && (
              <tr>
                <td colSpan={8} className="muted">
                  No detections logged yet matching your filters.
                </td>
              </tr>
            )}
            {items.map((rec) => (
              <tr key={rec.event_id}>
                <td>
                  {rec.has_crop || rec.has_scene ? (
                    <img
                      src={
                        rec.has_crop
                          ? `/api/detections/${encodeURIComponent(rec.event_id)}/crop.jpg`
                          : `/api/detections/${encodeURIComponent(rec.event_id)}/scene.jpg`
                      }
                      alt={rec.class_name}
                      className="log-thumb clickable"
                      title="Click to enlarge, zoom, and re-threshold"
                      onClick={() => setInspectRec(rec)}
                    />
                  ) : (
                    <span className="muted">-</span>
                  )}
                </td>
                <td>
                  <div>{new Date(rec.first_seen_utc).toLocaleString()}</div>
                  <div className="muted">
                    Until: {new Date(rec.last_seen_utc).toLocaleTimeString()}
                  </div>
                </td>
                <td>
                  <strong>{formatDuration(rec.duration_seconds)}</strong>
                  <div className="muted">{rec.frame_count} frames seen</div>
                </td>
                <td>{rec.camera_id}</td>
                <td>
                  <strong>{rec.class_name}</strong> #{rec.track_id}
                </td>
                <td>{(rec.confidence * 100).toFixed(1)}%</td>
                <td>
                  <div>
                    <strong>{rec.display_name}</strong>{' '}
                    <span className="muted">({rec.identity_status})</span>
                  </div>
                  {rec.top_k_identities.length > 0 && (
                    <div className="muted">
                      {rec.top_k_identities
                        .map((c) => `${c.display_name}: ${c.similarity.toFixed(2)} sim`)
                        .join(' · ')}
                    </div>
                  )}
                </td>
                <td>
                  <div className="preset-group">
                    {(rec.has_scene || rec.has_crop) && (
                      <button
                        type="button"
                        className="btn btn-primary"
                        onClick={() => setInspectRec(rec)}
                      >
                        Inspect / Zoom
                      </button>
                    )}
                    {rec.recording_id && (
                      <button
                        type="button"
                        className="btn"
                        onClick={() => setClipRec(rec)}
                      >
                        Play Clip
                      </button>
                    )}
                    {rec.class_name === 'person' && (
                      <button
                        type="button"
                        className="btn"
                        onClick={() => void handleFindSimilar(rec)}
                      >
                        History
                      </button>
                    )}
                    <button
                      type="button"
                      className="btn btn-danger"
                      onClick={() => void handleDeleteRow(rec.event_id)}
                    >
                      Delete
                    </button>
                  </div>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {/* Enlarge / Zoom / Re-threshold Saved Image Inspector */}
      <ImageInspectorModal
        open={inspectRec !== null}
        title={
          inspectRec
            ? `${inspectRec.class_name} #${inspectRec.track_id} (${inspectRec.camera_id}) — ${new Date(inspectRec.first_seen_utc).toLocaleString()}`
            : ''
        }
        imageUrl={
          inspectRec
            ? inspectRec.has_scene
              ? `/api/detections/${encodeURIComponent(inspectRec.event_id)}/scene.jpg`
              : `/api/detections/${encodeURIComponent(inspectRec.event_id)}/crop.jpg`
            : ''
        }
        secondaryImageUrl={
          inspectRec && inspectRec.has_scene && inspectRec.has_crop
            ? `/api/detections/${encodeURIComponent(inspectRec.event_id)}/crop.jpg`
            : undefined
        }
        rawDetections={inspectRec?.raw_detections ?? []}
        initialThreshold={defaultThreshold}
        onClose={() => setInspectRec(null)}
      />

      {/* Video Clip Player Modal (Jumps directly to detection timestamp) */}
      {clipRec && clipRec.recording_id && (
        <div className="modal-backdrop" onClick={() => setClipRec(null)}>
          <div className="modal-card inspector-modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h2>
                Recording Clip — {clipRec.camera_id} (Jumped to{' '}
                {Math.max(0, clipRec.recording_offset_s - 1).toFixed(1)}s)
              </h2>
              <button type="button" className="btn" onClick={() => setClipRec(null)}>
                Close
              </button>
            </div>
            <video
              ref={videoRef}
              controls
              autoPlay
              style={{ width: '100%', maxHeight: '70vh', background: '#000', borderRadius: 8 }}
              src={`/api/recordings/${encodeURIComponent(clipRec.recording_id)}`}
              onLoadedMetadata={() => {
                if (videoRef.current) {
                  videoRef.current.currentTime = Math.max(0, clipRec.recording_offset_s - 1.0);
                }
              }}
            />
            <div className="row-between">
              <span className="muted">
                Detection: {clipRec.class_name} #{clipRec.track_id} · Duration:{' '}
                {formatDuration(clipRec.duration_seconds)}
              </span>
              <button
                type="button"
                className="btn"
                onClick={() => {
                  if (videoRef.current) {
                    videoRef.current.currentTime = Math.max(0, clipRec.recording_offset_s - 1.0);
                    void videoRef.current.play();
                  }
                }}
              >
                Jump to Detection ({clipRec.recording_offset_s.toFixed(1)}s)
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Prior Appearances Modal */}
      {similarTarget && (
        <div className="modal-backdrop" onClick={() => setSimilarTarget(null)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h2>
                Prior Appearances — {similarTarget.display_name} (#{similarTarget.track_id})
              </h2>
              <button type="button" className="btn" onClick={() => setSimilarTarget(null)}>
                Close
              </button>
            </div>
            {loadingSimilar && <span className="muted">Searching encrypted appearance history...</span>}
            {!loadingSimilar && similarMatches.length === 0 && (
              <span className="muted">
                No prior similar appearances found above 0.55 cosine similarity.
              </span>
            )}
            {!loadingSimilar && similarMatches.length > 0 && (
              <div className="device-list">
                {similarMatches.map((m) => (
                  <div key={m.event.event_id} className="device-row">
                    <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                      {m.event.has_crop && (
                        <img
                          src={`/api/detections/${encodeURIComponent(m.event.event_id)}/crop.jpg`}
                          alt="match"
                          className="log-thumb"
                        />
                      )}
                      <div>
                        <strong>
                          {m.event.camera_id} · {m.event.display_name}
                        </strong>
                        <div className="muted">
                          {new Date(m.event.first_seen_utc).toLocaleString()} ·{' '}
                          {formatDuration(m.event.duration_seconds)}
                        </div>
                      </div>
                    </div>
                    <span className="badge">{m.similarity.toFixed(2)} sim</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
