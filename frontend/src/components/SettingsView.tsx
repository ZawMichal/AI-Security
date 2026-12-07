import { useEffect, useState } from 'react';
import {
  getHardware,
  getModels,
  putSettings,
  runHardwareBenchmark,
} from '../api/client';
import type {
  AuthStatus,
  BenchmarkResultRow,
  HardwareInfo,
  ModelInfo,
  ProviderPref,
  RuntimeSettings,
} from '../api/types';

interface SettingsViewProps {
  settings: RuntimeSettings;
  authStatus: AuthStatus;
  onSettingsSaved: (next: RuntimeSettings) => void;
  onOpenAdminModal: () => void;
}

export function SettingsView({
  settings,
  authStatus,
  onSettingsSaved,
  onOpenAdminModal,
}: SettingsViewProps) {
  const [draft, setDraft] = useState<RuntimeSettings>(settings);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [hardware, setHardware] = useState<HardwareInfo | null>(null);
  const [benchRows, setBenchRows] = useState<BenchmarkResultRow[]>([]);
  const [saving, setSaving] = useState(false);
  const [benchmarking, setBenchmarking] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setDraft(settings);
  }, [settings]);

  useEffect(() => {
    Promise.all([getModels(), getHardware()])
      .then(([m, hw]) => {
        setModels(m);
        setHardware(hw);
      })
      .catch(() => {});
  }, []);

  const handleModelSelect = (val: string) => {
    if (val === 'mock') {
      setDraft((prev) => ({ ...prev, detector_kind: 'mock', model_path: null }));
    } else {
      setDraft((prev) => ({ ...prev, detector_kind: 'onnx', model_path: val }));
    }
  };

  const handleSave = async (ev: React.FormEvent) => {
    ev.preventDefault();
    setSaving(true);
    setError(null);
    setMessage(null);
    try {
      const saved = await putSettings(draft);
      onSettingsSaved(saved);
      setMessage('Settings saved and applied live to all active cameras.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save settings');
    } finally {
      setSaving(false);
    }
  };

  const handleBenchmark = async () => {
    setBenchmarking(true);
    setError(null);
    try {
      const res = await runHardwareBenchmark({ iterations: 20 });
      setHardware(res.hardware);
      setBenchRows(res.results);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Benchmark failed');
    } finally {
      setBenchmarking(false);
    }
  };

  const selectedModelVal =
    draft.detector_kind === 'mock' ? 'mock' : draft.model_path || 'models/yolo26m.onnx';

  return (
    <div className="page-grid">
      <form className="panel-card" onSubmit={handleSave}>
        <h2>AI Model, Thresholds & Overlay Settings</h2>
        {error && <div className="error-banner">{error}</div>}
        {message && <div className="success-banner">{message}</div>}

        <label className="form-field">
          <span className="muted">Active YOLO / Object Detector Model (hot-swaps live)</span>
          <select
            value={selectedModelVal}
            onChange={(e) => handleModelSelect(e.target.value)}
          >
            {models.map((m) => (
              <option key={m.id} value={m.kind === 'mock' ? 'mock' : m.model_path || m.id}>
                {m.name} {m.size_mb > 0 ? `(${m.size_mb} MB)` : ''}
              </option>
            ))}
          </select>
        </label>

        <div className="form-field">
          <div className="row-between">
            <span className="muted">
              Detector Confidence Threshold: <strong>{Math.round(draft.confidence_threshold * 100)}%</strong>
            </span>
            <div className="preset-group">
              {[0.3, 0.5, 0.75].map((p) => (
                <button
                  key={p}
                  type="button"
                  className={`btn ${Math.abs(draft.confidence_threshold - p) < 0.01 ? 'btn-primary' : ''}`}
                  onClick={() => setDraft((prev) => ({ ...prev, confidence_threshold: p }))}
                >
                  {Math.round(p * 100)}%
                </button>
              ))}
            </div>
          </div>
          <input
            type="range"
            min={0.05}
            max={0.95}
            step={0.05}
            value={draft.confidence_threshold}
            onChange={(e) =>
              setDraft((prev) => ({ ...prev, confidence_threshold: Number(e.target.value) }))
            }
          />
        </div>

        <div className="form-field">
          <div className="row-between">
            <span className="muted">
              Label Objects Above Confidence: <strong>{Math.round(draft.min_label_confidence * 100)}%</strong>
            </span>
            <div className="preset-group">
              {[0.3, 0.5, 0.75].map((p) => (
                <button
                  key={p}
                  type="button"
                  className={`btn ${Math.abs(draft.min_label_confidence - p) < 0.01 ? 'btn-primary' : ''}`}
                  onClick={() => setDraft((prev) => ({ ...prev, min_label_confidence: p }))}
                >
                  {Math.round(p * 100)}%
                </button>
              ))}
            </div>
          </div>
          <input
            type="range"
            min={0.05}
            max={0.95}
            step={0.05}
            value={draft.min_label_confidence}
            onChange={(e) =>
              setDraft((prev) => ({ ...prev, min_label_confidence: Number(e.target.value) }))
            }
          />
        </div>

        <div className="two-col">
          <label className="form-field">
            <span className="muted">Top-K Object Labels per Box</span>
            <select
              value={draft.top_k_labels}
              onChange={(e) => setDraft((prev) => ({ ...prev, top_k_labels: Number(e.target.value) }))}
            >
              <option value={1}>Top 1 label</option>
              <option value={2}>Top 2 labels</option>
              <option value={3}>Top 3 labels</option>
            </select>
          </label>
          <label className="form-field">
            <span className="muted">Top-K Person Identity Candidates</span>
            <select
              value={draft.top_k_identities}
              onChange={(e) =>
                setDraft((prev) => ({ ...prev, top_k_identities: Number(e.target.value) }))
              }
            >
              <option value={1}>Top 1 candidate + Unknown</option>
              <option value={2}>Top 2 candidates + Unknown</option>
              <option value={3}>Top 3 candidates + Unknown</option>
            </select>
          </label>
        </div>

        <div className="two-col">
          <label className="form-field">
            <span className="muted">
              Identity Similarity Threshold ({draft.identity_similarity_threshold.toFixed(2)} sim)
            </span>
            <input
              type="range"
              min={0.3}
              max={0.95}
              step={0.02}
              value={draft.identity_similarity_threshold}
              onChange={(e) =>
                setDraft((prev) => ({
                  ...prev,
                  identity_similarity_threshold: Number(e.target.value),
                }))
              }
            />
          </label>
          <label className="form-field">
            <span className="muted">
              Rank1-Rank2 Margin ({draft.identity_margin_threshold.toFixed(2)})
            </span>
            <input
              type="range"
              min={0.0}
              max={0.3}
              step={0.01}
              value={draft.identity_margin_threshold}
              onChange={(e) =>
                setDraft((prev) => ({
                  ...prev,
                  identity_margin_threshold: Number(e.target.value),
                }))
              }
            />
          </label>
        </div>

        <div className="two-col">
          <label className="form-field">
            <span className="muted">
              Best-of-Day Candidates Limit (1–10, recommended 3–5):{' '}
              <strong>{draft.daily_best_candidates_limit}</strong>
            </span>
            <input
              type="number"
              min={1}
              max={10}
              value={draft.daily_best_candidates_limit}
              onChange={(e) =>
                setDraft((prev) => ({
                  ...prev,
                  daily_best_candidates_limit: Math.max(1, Math.min(10, Number(e.target.value) || 3)),
                }))
              }
            />
          </label>
          <label className="form-field">
            <span className="muted">
              Rolling Face Templates per Person (3–30):{' '}
              <strong>{draft.max_templates_per_person}</strong>
            </span>
            <input
              type="number"
              min={3}
              max={30}
              value={draft.max_templates_per_person}
              onChange={(e) =>
                setDraft((prev) => ({
                  ...prev,
                  max_templates_per_person: Math.max(3, Math.min(30, Number(e.target.value) || 12)),
                }))
              }
            />
          </label>
        </div>

        <div className="two-col">
          <label className="form-field">
            <span className="muted">
              Min Face Quality Filter: <strong>{Math.round(draft.min_face_quality * 100)}%</strong>
            </span>
            <input
              type="range"
              min={0.05}
              max={0.9}
              step={0.05}
              value={draft.min_face_quality}
              onChange={(e) =>
                setDraft((prev) => ({ ...prev, min_face_quality: Number(e.target.value) }))
              }
            />
          </label>
          <label className="form-field">
            <span className="muted">
              Identity AI Refresh (every N frames):{' '}
              <strong>{draft.identity_refresh_interval_frames}</strong>
            </span>
            <input
              type="number"
              min={1}
              max={60}
              value={draft.identity_refresh_interval_frames}
              onChange={(e) =>
                setDraft((prev) => ({
                  ...prev,
                  identity_refresh_interval_frames: Math.max(
                    1,
                    Math.min(60, Number(e.target.value) || 6)
                  ),
                }))
              }
            />
          </label>
        </div>

        <div className="two-col">
          <label className="form-field">
            <span className="muted">
              Re-appearance Merge Grace Window: <strong>{draft.reappear_grace_seconds.toFixed(0)}s</strong>
            </span>
            <input
              type="range"
              min={0}
              max={30}
              step={1}
              value={draft.reappear_grace_seconds}
              onChange={(e) =>
                setDraft((prev) => ({ ...prev, reappear_grace_seconds: Number(e.target.value) }))
              }
            />
          </label>
          <label className="toggle-label">
            <input
              type="checkbox"
              checked={draft.recording_enabled}
              onChange={(e) =>
                setDraft((prev) => ({ ...prev, recording_enabled: e.target.checked }))
              }
            />
            Record rolling WebM video clips for timestamp playback
          </label>
        </div>

        <div className="two-col">
          <label className="toggle-label">
            <input
              type="checkbox"
              checked={draft.identity_enabled}
              onChange={(e) => setDraft((prev) => ({ ...prev, identity_enabled: e.target.checked }))}
            />
            Enable quality-gated person identity matching
          </label>
          <label className="form-field">
            <span className="muted">
              Activity Focus Hold Time: <strong>{draft.motion_hold_seconds.toFixed(1)}s</strong>
            </span>
            <input
              type="range"
              min={1}
              max={15}
              step={0.5}
              value={draft.motion_hold_seconds}
              onChange={(e) =>
                setDraft((prev) => ({ ...prev, motion_hold_seconds: Number(e.target.value) }))
              }
            />
          </label>
        </div>

        <div className="two-col">
          <label className="toggle-label">
            <input
              type="checkbox"
              checked={draft.detached_preview}
              onChange={(e) =>
                setDraft((prev) => ({ ...prev, detached_preview: e.target.checked }))
              }
            />
            Detach live video preview from AI speed (full-FPS camera video + independent AI)
          </label>
          <label className="toggle-label">
            <input
              type="checkbox"
              checked={draft.smooth_overlay_boxes}
              onChange={(e) =>
                setDraft((prev) => ({ ...prev, smooth_overlay_boxes: e.target.checked }))
              }
            />
            Smooth overlay box tracking between AI updates (60Hz interpolation)
          </label>
        </div>

        <div className="form-field">
          <div className="row-between">
            <span className="muted">
              AI Detection Max FPS:{' '}
              <strong>
                {draft.detection_max_fps <= 0 ? 'Unlimited (max hardware)' : `${draft.detection_max_fps.toFixed(0)} fps`}
              </strong>
            </span>
            <div className="preset-group">
              {[
                { label: '8 fps', val: 8 },
                { label: '12 fps', val: 12 },
                { label: '15 fps', val: 15 },
                { label: 'Unlimited', val: 0 },
              ].map((p) => (
                <button
                  key={p.label}
                  type="button"
                  className={`btn ${Math.abs(draft.detection_max_fps - p.val) < 0.1 ? 'btn-primary' : ''}`}
                  onClick={() => setDraft((prev) => ({ ...prev, detection_max_fps: p.val }))}
                >
                  {p.label}
                </button>
              ))}
            </div>
          </div>
          <input
            type="range"
            min={0}
            max={30}
            step={1}
            value={draft.detection_max_fps}
            onChange={(e) =>
              setDraft((prev) => ({ ...prev, detection_max_fps: Number(e.target.value) }))
            }
          />
        </div>

        <label className="form-field">
          <span className="muted">Compute Execution Provider (CPU / CUDA / DirectML / OpenVINO)</span>
          <select
            value={draft.provider_preference}
            onChange={(e) =>
              setDraft((prev) => ({ ...prev, provider_preference: e.target.value as ProviderPref }))
            }
          >
            <option value="auto">Auto (best available GPU, fallback CPU)</option>
            <option value="cpu">CPU only (CPUExecutionProvider)</option>
            <option value="cuda">
              CUDA GPU {hardware?.cuda_ready ? '(Ready)' : '(Not available in current onnxruntime)'}
            </option>
            <option value="directml">
              DirectML Windows GPU {hardware?.directml_ready ? '(Ready)' : '(Not installed)'}
            </option>
            <option value="openvino">
              OpenVINO {hardware?.openvino_ready ? '(Ready)' : '(Not installed)'}
            </option>
          </select>
        </label>

        <div>
          <button type="submit" className="btn btn-primary" disabled={saving}>
            {saving ? 'Applying...' : 'Save & Apply Live'}
          </button>
        </div>
      </form>

      <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
        <div className="panel-card">
          <h2>Hardware & CPU / GPU Benchmark</h2>
          {hardware ? (
            <div className="kv-grid">
              <span className="kv-label">CPU</span>
              <span>{hardware.cpu}</span>
              <span className="kv-label">ONNX Runtime</span>
              <span>{hardware.onnxruntime_version ?? 'Not installed'}</span>
              <span className="kv-label">Providers</span>
              <span>{hardware.available_providers.join(', ') || 'None'}</span>
              <span className="kv-label">CUDA Status</span>
              <span>{hardware.cuda_note}</span>
            </div>
          ) : (
            <span className="muted">Probing hardware...</span>
          )}

          <div>
            <button
              type="button"
              className="btn btn-primary"
              disabled={benchmarking}
              onClick={() => void handleBenchmark()}
            >
              {benchmarking ? 'Running Benchmark (~5-15s)...' : 'Run CPU / GPU Benchmark'}
            </button>
          </div>

          {benchRows.length > 0 && (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Size</th>
                    <th>Provider</th>
                    <th>p50 (ms)</th>
                    <th>p95 (ms)</th>
                    <th>FPS</th>
                  </tr>
                </thead>
                <tbody>
                  {benchRows.map((row) => (
                    <tr key={`${row.model}-${row.provider}`}>
                      <td>{row.model}</td>
                      <td>{row.size_mb} MB</td>
                      <td>{row.provider}</td>
                      <td>{row.error ? row.error : row.p50_ms}</td>
                      <td>{row.error ? '-' : row.p95_ms}</td>
                      <td>{row.error ? '-' : row.fps}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="panel-card">
          <h2>Admin Permissions</h2>
          <p className="muted" style={{ margin: 0 }}>
            Status:{' '}
            <strong>
              {!authStatus.password_configured
                ? 'No admin password set (local full access)'
                : authStatus.is_admin
                  ? 'Unlocked (Admin)'
                  : 'Locked (Password required for deletions)'}
            </strong>
          </p>
          <div>
            <button type="button" className="btn" onClick={onOpenAdminModal}>
              {!authStatus.password_configured
                ? 'Set Admin Password'
                : authStatus.is_admin
                  ? 'Manage / Lock Admin'
                  : 'Unlock Admin'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
