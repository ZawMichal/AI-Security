import { useCallback, useEffect, useState } from 'react';
import { createCamera, discoverCameras } from '../api/client';
import type { CameraBackend, DiscoveredCamera } from '../api/types';

export type CameraModalTab = 'local' | 'rtsp' | 'demo';

interface CameraManagerModalProps {
  open: boolean;
  initialTab?: CameraModalTab;
  onClose: () => void;
  onCameraAdded: () => void;
}

export function CameraManagerModal({
  open,
  initialTab = 'local',
  onClose,
  onCameraAdded,
}: CameraManagerModalProps) {
  const [tab, setTab] = useState<CameraModalTab>(initialTab);
  const [devices, setDevices] = useState<DiscoveredCamera[]>([]);
  const [scanning, setScanning] = useState(false);
  const [scanBackend, setScanBackend] = useState<CameraBackend>('auto');
  const [usbResolution, setUsbResolution] = useState<'640x480' | '1280x720'>('1280x720');
  const [usbFps, setUsbFps] = useState(30);

  const [manualIdx, setManualIdx] = useState(0);
  const [manualBackend, setManualBackend] = useState<CameraBackend>('dshow');
  const [manualName, setManualName] = useState('');

  const [rtspName, setRtspName] = useState('IP Camera');
  const [rtspUri, setRtspUri] = useState('');
  const [rtspFps, setRtspFps] = useState(25);

  const [demoName, setDemoName] = useState('Synthetic Demo');
  const [demoTargets, setDemoTargets] = useState(2);
  const [demoFps, setDemoFps] = useState(30);
  const [videoPath, setVideoPath] = useState('');

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (open) {
      setTab(initialTab);
      setError(null);
    }
  }, [open, initialTab]);

  const runScan = useCallback(async (backend: CameraBackend) => {
    setScanning(true);
    setError(null);
    try {
      const found = await discoverCameras(backend);
      setDevices(found);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Camera scan failed');
    } finally {
      setScanning(false);
    }
  }, []);

  useEffect(() => {
    if (open && tab === 'local') {
      void runScan(scanBackend);
    }
  }, [open, tab, scanBackend, runScan]);

  if (!open) return null;

  const [resW, resH] = usbResolution === '1280x720' ? [1280, 720] : [640, 480];

  const handleConnectUsb = async (deviceIndex: number, name: string, backend: CameraBackend) => {
    setBusy(true);
    setError(null);
    try {
      const cameraId = `usb-${deviceIndex}-${Date.now().toString(36).slice(-4)}`;
      await createCamera({
        camera_id: cameraId,
        name: name.trim() || `USB Camera #${deviceIndex}`,
        source_type: 'usb',
        device_index: deviceIndex,
        backend,
        width: resW,
        height: resH,
        target_fps: usbFps,
        enabled: true,
      });
      onCameraAdded();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to connect camera');
    } finally {
      setBusy(false);
    }
  };

  const handleConnectRtsp = async (ev: React.FormEvent) => {
    ev.preventDefault();
    if (!rtspUri.trim()) return;
    setBusy(true);
    setError(null);
    try {
      await createCamera({
        camera_id: `rtsp-${Date.now().toString(36).slice(-5)}`,
        name: rtspName.trim() || 'RTSP Camera',
        source_type: 'rtsp',
        uri: rtspUri.trim(),
        target_fps: rtspFps,
        enabled: true,
      });
      setRtspUri('');
      onCameraAdded();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to connect RTSP stream');
    } finally {
      setBusy(false);
    }
  };

  const handleAddSynthetic = async () => {
    setBusy(true);
    setError(null);
    try {
      await createCamera({
        camera_id: `sim-${Date.now().toString(36).slice(-5)}`,
        name: demoName.trim() || 'Synthetic Demo',
        source_type: 'synthetic',
        width: 640,
        height: 480,
        target_fps: demoFps,
        synthetic_targets: demoTargets,
        seed: Math.floor(Math.random() * 10000),
        enabled: true,
      });
      onCameraAdded();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to add synthetic camera');
    } finally {
      setBusy(false);
    }
  };

  const handleAddVideoFile = async (ev: React.FormEvent) => {
    ev.preventDefault();
    if (!videoPath.trim()) return;
    setBusy(true);
    setError(null);
    try {
      await createCamera({
        camera_id: `vid-${Date.now().toString(36).slice(-5)}`,
        name: `Video (${videoPath.split(/[\\/]/).pop() || 'file'})`,
        source_type: 'video_file',
        uri: videoPath.trim(),
        target_fps: 15,
        loop_video: true,
        enabled: true,
      });
      setVideoPath('');
      onCameraAdded();
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to open video file');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2>Add Camera</h2>
          <button type="button" className="btn" onClick={onClose}>
            Close
          </button>
        </div>

        <div className="modal-tabs">
          <button
            type="button"
            className={`btn ${tab === 'local' ? 'btn-primary' : ''}`}
            onClick={() => setTab('local')}
          >
            Local USB / Phone
          </button>
          <button
            type="button"
            className={`btn ${tab === 'rtsp' ? 'btn-primary' : ''}`}
            onClick={() => setTab('rtsp')}
          >
            RTSP / IP Stream
          </button>
          <button
            type="button"
            className={`btn ${tab === 'demo' ? 'btn-primary' : ''}`}
            onClick={() => setTab('demo')}
          >
            Demo / Video File
          </button>
        </div>

        {error && <div className="error-banner">{error}</div>}

        {tab === 'local' && (
          <div className="modal-body">
            <div className="modal-toolbar">
              <label className="muted">
                Backend:{' '}
                <select
                  value={scanBackend}
                  onChange={(e) => setScanBackend(e.target.value as CameraBackend)}
                >
                  <option value="auto">Auto (DSHOW + MSMF)</option>
                  <option value="dshow">DirectShow (dshow)</option>
                  <option value="msmf">Media Foundation (msmf)</option>
                </select>
              </label>
              <label className="muted">
                Resolution:{' '}
                <select
                  value={usbResolution}
                  onChange={(e) => setUsbResolution(e.target.value as '640x480' | '1280x720')}
                >
                  <option value="1280x720">1280x720</option>
                  <option value="640x480">640x480</option>
                </select>
              </label>
              <label className="muted" title="Camera capture FPS (AI detection speed is set independently in Settings)">
                Video FPS:{' '}
                <input
                  type="number"
                  min={1}
                  max={60}
                  value={usbFps}
                  style={{ width: 58 }}
                  onChange={(e) => setUsbFps(Number(e.target.value) || 30)}
                />
              </label>
              <button
                type="button"
                className="btn"
                disabled={scanning}
                onClick={() => void runScan(scanBackend)}
              >
                {scanning ? 'Scanning...' : 'Rescan'}
              </button>
            </div>

            <div className="device-list">
              {scanning && <span className="muted">Scanning connected Windows/Linux cameras...</span>}
              {!scanning && devices.length === 0 && (
                <span className="muted">No local cameras detected. Try another backend or manual index below.</span>
              )}
              {devices.map((dev) => (
                <div key={`${dev.backend}-${dev.device_index}`} className="device-row">
                  <div>
                    <strong>{dev.name}</strong>
                    <div className="muted">
                      Index #{dev.device_index} · backend: {dev.backend}
                    </div>
                  </div>
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={busy}
                    onClick={() => void handleConnectUsb(dev.device_index, dev.name, dev.backend)}
                  >
                    Connect
                  </button>
                </div>
              ))}
            </div>

            <details className="manual-box">
              <summary className="muted">Manual device index</summary>
              <div className="zone-form" style={{ marginTop: 8 }}>
                <input
                  type="number"
                  min={0}
                  max={20}
                  value={manualIdx}
                  style={{ width: 70 }}
                  onChange={(e) => setManualIdx(Number(e.target.value) || 0)}
                />
                <select
                  value={manualBackend}
                  onChange={(e) => setManualBackend(e.target.value as CameraBackend)}
                >
                  <option value="dshow">dshow</option>
                  <option value="msmf">msmf</option>
                  <option value="v4l2">v4l2</option>
                  <option value="auto">auto</option>
                </select>
                <input
                  type="text"
                  placeholder="Camera name (optional)"
                  value={manualName}
                  onChange={(e) => setManualName(e.target.value)}
                />
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={busy}
                  onClick={() => void handleConnectUsb(manualIdx, manualName, manualBackend)}
                >
                  Add
                </button>
              </div>
            </details>
          </div>
        )}

        {tab === 'rtsp' && (
          <form className="modal-body" onSubmit={handleConnectRtsp}>
            <label className="form-field">
              <span className="muted">Display name</span>
              <input
                type="text"
                value={rtspName}
                onChange={(e) => setRtspName(e.target.value)}
                required
              />
            </label>
            <label className="form-field">
              <span className="muted">RTSP URL</span>
              <input
                type="text"
                placeholder="rtsp://user:pass@192.168.1.50:554/stream1"
                value={rtspUri}
                onChange={(e) => setRtspUri(e.target.value)}
                required
              />
            </label>
            <label className="form-field">
              <span className="muted">Target FPS</span>
              <input
                type="number"
                min={1}
                max={60}
                value={rtspFps}
                onChange={(e) => setRtspFps(Number(e.target.value) || 10)}
              />
            </label>
            <div>
              <button type="submit" className="btn btn-primary" disabled={busy}>
                {busy ? 'Connecting...' : 'Connect RTSP Stream'}
              </button>
            </div>
          </form>
        )}

        {tab === 'demo' && (
          <div className="modal-body">
            <div className="device-row">
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                <strong>Synthetic Moving Targets (Dev Test Feed)</strong>
                <div className="modal-toolbar">
                  <input
                    type="text"
                    value={demoName}
                    onChange={(e) => setDemoName(e.target.value)}
                    placeholder="Camera name"
                  />
                  <label className="muted">
                    Targets:{' '}
                    <input
                      type="number"
                      min={1}
                      max={8}
                      value={demoTargets}
                      style={{ width: 55 }}
                      onChange={(e) => setDemoTargets(Number(e.target.value) || 2)}
                    />
                  </label>
                  <label className="muted">
                    FPS:{' '}
                    <input
                      type="number"
                      min={1}
                      max={30}
                      value={demoFps}
                      style={{ width: 55 }}
                      onChange={(e) => setDemoFps(Number(e.target.value) || 12)}
                    />
                  </label>
                </div>
              </div>
              <button
                type="button"
                className="btn btn-primary"
                disabled={busy}
                onClick={() => void handleAddSynthetic()}
              >
                Add Demo
              </button>
            </div>

            <form className="zone-form" onSubmit={handleAddVideoFile}>
              <input
                type="text"
                style={{ flex: 1 }}
                placeholder="Local .mp4 file path (dev profile only)"
                value={videoPath}
                onChange={(e) => setVideoPath(e.target.value)}
              />
              <button type="submit" className="btn" disabled={busy || !videoPath.trim()}>
                Open Video
              </button>
            </form>
          </div>
        )}
      </div>
    </div>
  );
}
