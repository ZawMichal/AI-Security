import type { FrameMessage, SelectedTrackRef } from '../api/types';

interface DetailsPanelProps {
  selectedTrack: SelectedTrackRef | null;
  frames: Record<string, FrameMessage>;
}

export function DetailsPanel({ selectedTrack, frames }: DetailsPanelProps) {
  const frame = selectedTrack ? frames[selectedTrack.cameraId] : undefined;
  const track =
    selectedTrack && frame
      ? frame.tracks.find((t) => t.track_id === selectedTrack.trackId)
      : undefined;

  return (
    <div className="panel-card">
      <h2>Track Details</h2>
      {!selectedTrack && (
        <span className="muted">Click any bounding box in a camera feed to inspect it.</span>
      )}
      {selectedTrack && !track && (
        <span className="muted">
          Track #{selectedTrack.trackId} on {selectedTrack.cameraId}: Track lost
        </span>
      )}
      {selectedTrack && track && (
        <>
          <div className="kv-grid">
            <span className="kv-label">Camera</span>
            <span>{track.camera_id}</span>
            <span className="kv-label">Track ID</span>
            <span>#{track.track_id}</span>
            <span className="kv-label">Primary Class</span>
            <span>
              {track.class_name} ({(track.confidence * 100).toFixed(1)}%)
            </span>
            <span className="kv-label">Age</span>
            <span>{track.age_frames} frames</span>
            <span className="kv-label">Since update</span>
            <span>{track.time_since_update} frames</span>
            <span className="kv-label">BBox (norm)</span>
            <span>
              [{track.bbox.x1.toFixed(2)}, {track.bbox.y1.toFixed(2)},{' '}
              {track.bbox.x2.toFixed(2)}, {track.bbox.y2.toFixed(2)}]
            </span>
          </div>

          {track.top_k_classes && track.top_k_classes.length > 1 && (
            <div className="identity-note">
              <strong>Top-K Object Classes:</strong>
              {track.top_k_classes.map((c) => (
                <div key={c.class_id}>
                  {c.class_name}: {(c.confidence * 100).toFixed(1)}%
                </div>
              ))}
            </div>
          )}

          {track.class_name === 'person' && (
            <div className="identity-note">
              <strong>
                Identity: {track.identity?.display_name ?? 'Unknown'} (
                {track.identity?.status ?? 'pending'})
              </strong>
              {track.identity && track.identity.top_k.length > 0 ? (
                <>
                  <div className="muted" style={{ marginTop: 4 }}>
                    Metric: cosine similarity (never probability) · {track.identity.frames_aggregated}{' '}
                    frame(s)
                    {track.identity.margin !== null
                      ? ` · margin ${track.identity.margin.toFixed(3)}`
                      : ''}
                  </div>
                  {track.identity.top_k.map((cand) => (
                    <div key={cand.person_id}>
                      {cand.display_name}: <strong>{cand.similarity.toFixed(3)} sim</strong>
                    </div>
                  ))}
                  {track.identity.status !== 'matched' && <div>Fallback: Unknown</div>}
                </>
              ) : (
                <div className="muted" style={{ marginTop: 4 }}>
                  No enrolled match yet (Unknown). Enroll people in People & Lists or identify
                  tracks in Detection Logs.
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}
