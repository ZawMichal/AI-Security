import { useEffect, useMemo, useRef, useState } from 'react';
import {
  createCamera,
  deleteCamera,
  getVerificationCandidates,
  startCamera,
  stopCamera,
} from './api/client';
import { AdminAuthModal } from './components/AdminAuthModal';
import { AlertsPanel } from './components/AlertsPanel';
import { CameraManagerModal, type CameraModalTab } from './components/CameraManagerModal';
import { CameraTile } from './components/CameraTile';
import { DetailsPanel } from './components/DetailsPanel';
import { DetectionLogsView } from './components/DetectionLogsView';
import { FocusedCamera } from './components/FocusedCamera';
import { LayerToggles } from './components/LayerToggles';
import { PeopleListsView } from './components/PeopleListsView';
import { SettingsView } from './components/SettingsView';
import { VerificationView } from './components/VerificationView';
import { useLiveSocket } from './hooks/useLiveSocket';
import {
  type LayoutMode,
  buildLayoutSlots,
  layoutSlotCount,
  selectVisibleCameras,
} from './lib/layouts';
import type { CameraInfo, LayerVisibility, SelectedTrackRef } from './api/types';

type AppTab = 'live' | 'verification' | 'logs' | 'people' | 'settings';

export function App() {
  const {
    connected,
    systemHealth,
    settings,
    authStatus,
    cameras,
    frames,
    lastFrameAtMs,
    lastActivityAtMs,
    alerts,
    health,
    zones,
    acknowledgeAlert,
    setCameraZonesLocal,
    refreshCameras,
    refreshSystem,
    setSettingsLocal,
    setAuthStatusLocal,
  } = useLiveSocket();

  const [activeTab, setActiveTab] = useState<AppTab>('live');
  const [layoutMode, setLayoutMode] = useState<LayoutMode>('auto');
  const [activityFocus, setActivityFocus] = useState(false);
  const [slotAssignments, setSlotAssignments] = useState<Record<number, string>>({});
  const [draggedCamId, setDraggedCamId] = useState<string | null>(null);
  const [pendingVerifCount, setPendingVerifCount] = useState(0);
  const [clockMs, setClockMs] = useState(() => Date.now());

  const [focusedCameraId, setFocusedCameraId] = useState<string | null>(null);
  const [selectedTrack, setSelectedTrack] = useState<SelectedTrackRef | null>(null);
  const [modalOpen, setModalOpen] = useState(false);
  const [modalTab, setModalTab] = useState<CameraModalTab>('local');
  const [adminModalOpen, setAdminModalOpen] = useState(false);
  const [quickError, setQuickError] = useState<string | null>(null);
  const [visibility, setVisibility] = useState<LayerVisibility>({
    boxes: true,
    labels: true,
    trackIds: true,
    zones: true,
    hiddenClasses: [],
  });

  const prevVisibleRef = useRef<string[]>([]);

  useEffect(() => {
    if (!activityFocus) return;
    const id = window.setInterval(() => setClockMs(Date.now()), 500);
    return () => window.clearInterval(id);
  }, [activityFocus]);

  useEffect(() => {
    const fetchCount = () => {
      getVerificationCandidates()
        .then((res) => setPendingVerifCount(res.groups.length))
        .catch(() => {});
    };
    fetchCount();
    const id = window.setInterval(fetchCount, 8000);
    return () => window.clearInterval(id);
  }, []);

  const visibleCameras = useMemo(() => {
    const selected = selectVisibleCameras(
      cameras,
      lastActivityAtMs,
      layoutMode,
      activityFocus,
      settings.motion_hold_seconds * 1000,
      clockMs,
      prevVisibleRef.current
    );
    prevVisibleRef.current = selected.map((c) => c.camera_id);
    return selected;
  }, [cameras, lastActivityAtMs, layoutMode, activityFocus, settings.motion_hold_seconds, clockMs]);

  const layoutSlots = useMemo(
    () => buildLayoutSlots(visibleCameras, layoutMode, slotAssignments),
    [visibleCameras, layoutMode, slotAssignments]
  );

  const focusedCamera = cameras.find((c) => c.camera_id === focusedCameraId) ?? null;

  const openModal = (tab: CameraModalTab) => {
    setModalTab(tab);
    setModalOpen(true);
  };

  const moveCameraToSlot = (cameraId: string, targetSlotIdx: number) => {
    setSlotAssignments((prev) => {
      // Snapshot current layout placement so swaps are intuitive even with unassigned slots
      const next: Record<number, string> = {};
      layoutSlots.forEach((cam, idx) => {
        if (cam) next[idx] = cam.camera_id;
      });
      Object.assign(next, prev);

      let sourceSlotIdx: number | null = null;
      for (const [k, v] of Object.entries(next)) {
        if (v === cameraId) {
          sourceSlotIdx = Number(k);
          break;
        }
      }
      const occupantAtTarget = next[targetSlotIdx];
      next[targetSlotIdx] = cameraId;
      if (sourceSlotIdx !== null && sourceSlotIdx !== targetSlotIdx) {
        if (occupantAtTarget && occupantAtTarget !== cameraId) {
          next[sourceSlotIdx] = occupantAtTarget;
        } else {
          delete next[sourceSlotIdx];
        }
      }
      return next;
    });
  };

  const handleToggleRun = async (cam: CameraInfo) => {
    setQuickError(null);
    const status = health[cam.camera_id]?.status ?? cam.health.status;
    const isPaused = !cam.enabled || status === 'stopped';
    try {
      if (isPaused) await startCamera(cam.camera_id);
      else await stopCamera(cam.camera_id);
      await refreshCameras();
    } catch (err) {
      setQuickError(err instanceof Error ? err.message : 'Camera toggle failed');
    }
  };

  const handleRemove = async (cameraId: string) => {
    setQuickError(null);
    try {
      await deleteCamera(cameraId);
      if (focusedCameraId === cameraId) setFocusedCameraId(null);
      if (selectedTrack?.cameraId === cameraId) setSelectedTrack(null);
      setSlotAssignments((prev) => {
        const next: Record<number, string> = {};
        for (const [k, v] of Object.entries(prev)) {
          if (v !== cameraId) next[Number(k)] = v;
        }
        return next;
      });
      await refreshCameras();
    } catch (err) {
      setQuickError(err instanceof Error ? err.message : 'Camera removal failed');
    }
  };

  const handleQuickDemo = async () => {
    setQuickError(null);
    try {
      await createCamera({
        camera_id: `demo-${Date.now().toString(36).slice(-5)}`,
        name: 'Synthetic Demo',
        source_type: 'synthetic',
        width: 640,
        height: 480,
        target_fps: 12,
        synthetic_targets: 2,
        seed: Math.floor(Math.random() * 10000),
        enabled: true,
      });
      await refreshCameras();
    } catch (err) {
      setQuickError(err instanceof Error ? err.message : 'Could not launch synthetic demo');
    }
  };

  const layoutClass =
    layoutMode === '1+5' ? 'layout-1plus5' : layoutMode === 'auto' ? '' : `layout-${layoutMode}`;
  const slotLimit = layoutSlotCount(layoutMode);
  const isFixedLayout = layoutMode !== 'auto';

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="brand">
          <h1>Multi_AI_Sec</h1>
          <span className="conn-pill">
            <span className={`dot ${connected ? 'online' : ''}`} />
            {connected ? 'Live' : 'Reconnecting'}
          </span>
          {systemHealth && (
            <span className="conn-pill" title="Active object detector">
              {systemHealth.detector_name}
            </span>
          )}
        </div>

        <nav className="nav-tabs">
          <button
            type="button"
            className={`btn ${activeTab === 'live' ? 'btn-primary' : ''}`}
            onClick={() => setActiveTab('live')}
          >
            Live View
          </button>
          <button
            type="button"
            className={`btn ${activeTab === 'verification' ? 'btn-primary' : ''}`}
            onClick={() => setActiveTab('verification')}
          >
            Verification{pendingVerifCount > 0 ? ` (${pendingVerifCount})` : ''}
          </button>
          <button
            type="button"
            className={`btn ${activeTab === 'logs' ? 'btn-primary' : ''}`}
            onClick={() => setActiveTab('logs')}
          >
            Detection Logs
          </button>
          <button
            type="button"
            className={`btn ${activeTab === 'people' ? 'btn-primary' : ''}`}
            onClick={() => setActiveTab('people')}
          >
            People & Lists
          </button>
          <button
            type="button"
            className={`btn ${activeTab === 'settings' ? 'btn-primary' : ''}`}
            onClick={() => setActiveTab('settings')}
          >
            Settings
          </button>
        </nav>

        <div className="header-actions">
          <button
            type="button"
            className="btn"
            onClick={() => setAdminModalOpen(true)}
            title="Admin password permissions"
          >
            {!authStatus.password_configured
              ? 'Admin: Open'
              : authStatus.is_admin
                ? 'Admin: Unlocked'
                : 'Admin: Locked'}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => openModal('local')}
          >
            + Add Camera
          </button>
        </div>
      </header>

      {activeTab === 'live' && (
        <div className="live-toolbar">
          <div className="toolbar-group">
            <span className="muted">Layout:</span>
            {(['auto', '1x1', '2x2', '3x3', '4x4', '1+5'] as LayoutMode[]).map((m) => (
              <button
                key={m}
                type="button"
                className={`btn ${layoutMode === m ? 'btn-primary' : ''}`}
                onClick={() => {
                  setFocusedCameraId(null);
                  setLayoutMode(m);
                }}
              >
                {m === 'auto' ? 'Auto' : m}
              </button>
            ))}
          </div>

          <div className="toolbar-group">
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={activityFocus}
                onChange={(e) => setActivityFocus(e.target.checked)}
              />
              Activity Focus ({settings.motion_hold_seconds.toFixed(0)}s hold)
            </label>
            {isFixedLayout && (
              <span className="muted" style={{ fontSize: 11 }}>
                Drag any camera into any slot (or click Move)
              </span>
            )}
            {Number.isFinite(slotLimit) && cameras.length > slotLimit && (
              <span className="badge">
                Showing {visibleCameras.length} / {cameras.length}
              </span>
            )}
          </div>

          <LayerToggles visibility={visibility} onChange={setVisibility} />
        </div>
      )}

      {quickError && (
        <div className="error-banner" style={{ margin: '10px 16px 0' }}>
          {quickError}
        </div>
      )}

      {activeTab === 'live' && (
        <main className="main-layout">
          <section>
            {focusedCamera ? (
              <FocusedCamera
                camera={focusedCamera}
                frame={frames[focusedCamera.camera_id]}
                lastFrameAt={lastFrameAtMs[focusedCamera.camera_id]}
                lastActivityAt={lastActivityAtMs[focusedCamera.camera_id]}
                health={health[focusedCamera.camera_id]}
                zones={zones[focusedCamera.camera_id] ?? []}
                visibility={visibility}
                settings={settings}
                selectedTrack={selectedTrack}
                onSelectTrack={setSelectedTrack}
                onBack={() => setFocusedCameraId(null)}
                onToggleRun={() => void handleToggleRun(focusedCamera)}
                onRemove={() => void handleRemove(focusedCamera.camera_id)}
                onZonesUpdated={(next) => setCameraZonesLocal(focusedCamera.camera_id, next)}
              />
            ) : cameras.length === 0 && !isFixedLayout ? (
              <div className="empty-stage">
                <h2>Operator Console Ready</h2>
                <p className="muted">
                  No cameras are connected yet. Pick your exact USB webcam or phone camera by name,
                  connect an RTSP IP camera, start a synthetic test feed, or switch to a fixed
                  layout (2x2, 1+5, 3x3, 4x4) to preview placeholder slots.
                </p>
                <div className="empty-actions">
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => openModal('local')}
                  >
                    Scan Local Cameras
                  </button>
                  <button type="button" className="btn" onClick={() => openModal('rtsp')}>
                    Add RTSP Stream
                  </button>
                  <button type="button" className="btn" onClick={() => void handleQuickDemo()}>
                    Launch Synthetic Demo
                  </button>
                </div>
              </div>
            ) : (
              <div className={`camera-grid ${layoutClass}`}>
                {layoutSlots.map((cam, slotIdx) => {
                  const slotLabel =
                    layoutMode === '1+5'
                      ? slotIdx === 0
                        ? 'Slot 1 (Big Primary)'
                        : `Slot ${slotIdx + 1} (Small)`
                      : `Slot ${slotIdx + 1}`;
                  return (
                    <div
                      key={cam ? `${slotIdx}-${cam.camera_id}` : `empty-slot-${slotIdx}`}
                      className={`slot-wrapper ${draggedCamId ? 'drop-ready' : ''}`}
                      draggable={Boolean(cam && isFixedLayout)}
                      onDragStart={() => {
                        if (cam) setDraggedCamId(cam.camera_id);
                      }}
                      onDragEnd={() => setDraggedCamId(null)}
                      onDragOver={(e) => {
                        if (isFixedLayout) e.preventDefault();
                      }}
                      onDrop={(e) => {
                        e.preventDefault();
                        if (draggedCamId) {
                          moveCameraToSlot(draggedCamId, slotIdx);
                          setDraggedCamId(null);
                        }
                      }}
                    >
                      {cam ? (
                        <CameraTile
                          camera={cam}
                          frame={frames[cam.camera_id]}
                          lastFrameAt={lastFrameAtMs[cam.camera_id]}
                          lastActivityAt={lastActivityAtMs[cam.camera_id]}
                          health={health[cam.camera_id]}
                          zones={zones[cam.camera_id] ?? []}
                          visibility={visibility}
                          settings={settings}
                          selectedTrack={selectedTrack}
                          activityFocus={activityFocus}
                          onSelectTrack={setSelectedTrack}
                          onToggleFocus={() => setFocusedCameraId(cam.camera_id)}
                          onToggleRun={() => void handleToggleRun(cam)}
                          onRemove={() => void handleRemove(cam.camera_id)}
                        />
                      ) : (
                        <div className="placeholder-tile">
                          <strong>{slotLabel}</strong>
                          <span className="muted">Empty camera slot</span>
                          <div className="preset-group">
                            <button
                              type="button"
                              className="btn"
                              onClick={() => openModal('local')}
                            >
                              + Add Camera
                            </button>
                            {cameras.length > 0 && (
                              <select
                                value=""
                                onChange={(e) => {
                                  if (e.target.value) moveCameraToSlot(e.target.value, slotIdx);
                                }}
                              >
                                <option value="">Move camera here...</option>
                                {cameras.map((c) => (
                                  <option key={c.camera_id} value={c.camera_id}>
                                    {c.name}
                                  </option>
                                ))}
                              </select>
                            )}
                          </div>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </section>

          <aside className="sidebar">
            <DetailsPanel selectedTrack={selectedTrack} frames={frames} />
            <AlertsPanel alerts={alerts} onAcknowledge={acknowledgeAlert} />
          </aside>
        </main>
      )}

      {activeTab === 'verification' && (
        <main className="page-container">
          <VerificationView
            dailyLimit={settings.daily_best_candidates_limit}
            onPendingCountChange={setPendingVerifCount}
          />
        </main>
      )}

      {activeTab === 'logs' && (
        <main className="page-container">
          <DetectionLogsView
            cameras={cameras}
            defaultThreshold={settings.confidence_threshold}
            onRequireAdmin={() => setAdminModalOpen(true)}
          />
        </main>
      )}

      {activeTab === 'people' && (
        <main className="page-container">
          <PeopleListsView
            cameras={cameras}
            onRequireAdmin={() => setAdminModalOpen(true)}
          />
        </main>
      )}

      {activeTab === 'settings' && (
        <main className="page-container">
          <SettingsView
            settings={settings}
            authStatus={authStatus}
            onSettingsSaved={(next) => {
              setSettingsLocal(next);
              void refreshSystem();
            }}
            onOpenAdminModal={() => setAdminModalOpen(true)}
          />
        </main>
      )}

      <CameraManagerModal
        open={modalOpen}
        initialTab={modalTab}
        onClose={() => setModalOpen(false)}
        onCameraAdded={() => void refreshCameras()}
      />

      <AdminAuthModal
        open={adminModalOpen}
        authStatus={authStatus}
        onClose={() => setAdminModalOpen(false)}
        onAuthChanged={setAuthStatusLocal}
      />
    </div>
  );
}
export default App;
