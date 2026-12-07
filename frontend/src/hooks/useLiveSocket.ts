import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ackAlert as apiAckAlert,
  getAlerts,
  getAuthStatus,
  getCameras,
  getHealth,
  getSettings,
  getZones,
} from '../api/client';
import type {
  AlertEvent,
  AuthStatus,
  CameraHealthSummary,
  CameraInfo,
  FrameMessage,
  RuntimeSettings,
  SystemHealth,
  WsMessage,
  Zone,
} from '../api/types';

function groupZonesByCamera(list: Zone[]): Record<string, Zone[]> {
  const grouped: Record<string, Zone[]> = {};
  for (const z of list) {
    if (!grouped[z.camera_id]) grouped[z.camera_id] = [];
    grouped[z.camera_id].push(z);
  }
  return grouped;
}

const DEFAULT_SETTINGS: RuntimeSettings = {
  detector_kind: 'onnx',
  model_path: 'models/yolo26m.onnx',
  provider_preference: 'auto',
  confidence_threshold: 0.35,
  min_label_confidence: 0.35,
  top_k_labels: 1,
  top_k_identities: 3,
  identity_enabled: true,
  identity_similarity_threshold: 0.55,
  identity_margin_threshold: 0.05,
  identity_refresh_interval_frames: 6,
  min_face_quality: 0.35,
  daily_best_candidates_limit: 3,
  min_initial_templates: 3,
  max_templates_per_person: 12,
  reappear_grace_seconds: 5.0,
  recording_enabled: true,
  motion_hold_seconds: 4.0,
  detached_preview: true,
  detection_max_fps: 12.0,
  smooth_overlay_boxes: true,
};

export interface LiveSocketState {
  connected: boolean;
  systemHealth: SystemHealth | null;
  settings: RuntimeSettings;
  authStatus: AuthStatus;
  cameras: CameraInfo[];
  frames: Record<string, FrameMessage>;
  lastFrameAtMs: Record<string, number>;
  lastActivityAtMs: Record<string, number>;
  alerts: AlertEvent[];
  health: Record<string, CameraHealthSummary>;
  zones: Record<string, Zone[]>;
  acknowledgeAlert: (alertId: string) => Promise<void>;
  setCameraZonesLocal: (cameraId: string, camZones: Zone[]) => void;
  refreshCameras: () => Promise<void>;
  refreshSystem: () => Promise<void>;
  setSettingsLocal: (s: RuntimeSettings) => void;
  setAuthStatusLocal: (a: AuthStatus) => void;
}

export function useLiveSocket(): LiveSocketState {
  const [connected, setConnected] = useState(false);
  const [systemHealth, setSystemHealth] = useState<SystemHealth | null>(null);
  const [settings, setSettings] = useState<RuntimeSettings>(DEFAULT_SETTINGS);
  const [authStatus, setAuthStatus] = useState<AuthStatus>({
    password_configured: false,
    is_admin: true,
  });
  const [cameras, setCameras] = useState<CameraInfo[]>([]);
  const [frames, setFrames] = useState<Record<string, FrameMessage>>({});
  const [lastFrameAtMs, setLastFrameAtMs] = useState<Record<string, number>>({});
  const [lastActivityAtMs, setLastActivityAtMs] = useState<Record<string, number>>({});
  const [alerts, setAlerts] = useState<AlertEvent[]>([]);
  const [health, setHealth] = useState<Record<string, CameraHealthSummary>>({});
  const [zones, setZones] = useState<Record<string, Zone[]>>({});

  const retryDelayRef = useRef(500);
  const disposedRef = useRef(false);

  const applyCameraList = useCallback((nextCameras: CameraInfo[]) => {
    setCameras(nextCameras);
    const activeIds = new Set(nextCameras.map((c) => c.camera_id));
    setHealth((prev) => {
      const next: Record<string, CameraHealthSummary> = {};
      for (const cam of nextCameras) {
        next[cam.camera_id] = prev[cam.camera_id] ?? cam.health;
        if (!cam.enabled || cam.health.status === 'stopped') {
          next[cam.camera_id] = cam.health;
        }
      }
      return next;
    });
    setFrames((prev) => {
      const next: Record<string, FrameMessage> = {};
      for (const [id, frame] of Object.entries(prev)) {
        if (activeIds.has(id)) next[id] = frame;
      }
      return next;
    });
    setLastFrameAtMs((prev) => {
      const next: Record<string, number> = {};
      for (const [id, ts] of Object.entries(prev)) {
        if (activeIds.has(id)) next[id] = ts;
      }
      return next;
    });
  }, []);

  const refreshCameras = useCallback(async () => {
    const cams = await getCameras();
    applyCameraList(cams);
  }, [applyCameraList]);

  const refreshSystem = useCallback(async () => {
    const [sys, cfg, auth] = await Promise.all([getHealth(), getSettings(), getAuthStatus()]);
    setSystemHealth(sys);
    setSettings(cfg);
    setAuthStatus(auth);
  }, []);

  useEffect(() => {
    let active = true;
    Promise.all([getHealth(), getSettings(), getAuthStatus(), getCameras(), getZones(), getAlerts(50)])
      .then(([sys, cfg, auth, cams, zList, aList]) => {
        if (!active) return;
        setSystemHealth(sys);
        setSettings(cfg);
        setAuthStatus(auth);
        applyCameraList(cams);
        setZones(groupZonesByCamera(zList));
        setAlerts(aList.slice(0, 200));
      })
      .catch(() => {
        // Initial load may race startup; WebSocket hello will hydrate state
      });
    return () => {
      active = false;
    };
  }, [applyCameraList]);

  useEffect(() => {
    disposedRef.current = false;
    let ws: WebSocket | null = null;
    let timer: number | undefined;

    const connect = () => {
      if (disposedRef.current) return;
      const proto = window.location.protocol === 'https:' ? 'wss' : 'ws';
      ws = new WebSocket(`${proto}://${window.location.host}/api/ws`);

      ws.onopen = () => {
        setConnected(true);
        retryDelayRef.current = 500;
        refreshSystem().catch(() => {});
      };

      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data as string) as WsMessage;
          if (msg.type === 'hello') {
            applyCameraList(msg.cameras);
            setZones(groupZonesByCamera(msg.zones));
          } else if (msg.type === 'cameras') {
            applyCameraList(msg.cameras);
          } else if (msg.type === 'settings') {
            setSettings(msg.settings);
            getHealth().then(setSystemHealth).catch(() => {});
          } else if (msg.type === 'frame') {
            const now = Date.now();
            setFrames((prev) => ({ ...prev, [msg.camera_id]: msg }));
            setLastFrameAtMs((prev) => ({ ...prev, [msg.camera_id]: now }));
            if (msg.tracks.length > 0 || msg.detections.length > 0) {
              setLastActivityAtMs((prev) => ({ ...prev, [msg.camera_id]: now }));
            }
          } else if (msg.type === 'health') {
            setHealth((prev) => {
              const next = { ...prev };
              for (const summary of msg.cameras) next[summary.camera_id] = summary;
              return next;
            });
          } else if (msg.type === 'zones') {
            setZones((prev) => ({ ...prev, [msg.camera_id]: msg.zones }));
          } else if (msg.type === 'alert') {
            setAlerts((prev) => {
              if (prev.some((a) => a.alert_id === msg.alert.alert_id)) return prev;
              return [msg.alert, ...prev].slice(0, 200);
            });
          } else if (msg.type === 'alert_ack') {
            setAlerts((prev) =>
              prev.map((a) => (a.alert_id === msg.alert_id ? { ...a, acknowledged: true } : a))
            );
          }
        } catch {
          // Ignore malformed message
        }
      };

      ws.onclose = () => {
        setConnected(false);
        if (disposedRef.current) return;
        const delay = retryDelayRef.current;
        retryDelayRef.current = Math.min(8000, delay * 2);
        timer = window.setTimeout(connect, delay);
      };

      ws.onerror = () => {
        ws?.close();
      };
    };

    connect();
    return () => {
      disposedRef.current = true;
      if (timer !== undefined) window.clearTimeout(timer);
      ws?.close();
    };
  }, [applyCameraList, refreshSystem]);

  const acknowledgeAlert = useCallback(async (alertId: string) => {
    const updated = await apiAckAlert(alertId);
    setAlerts((prev) => prev.map((a) => (a.alert_id === alertId ? updated : a)));
  }, []);

  const setCameraZonesLocal = useCallback((cameraId: string, camZones: Zone[]) => {
    setZones((prev) => ({ ...prev, [cameraId]: camZones }));
  }, []);

  return {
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
    setSettingsLocal: setSettings,
    setAuthStatusLocal: setAuthStatus,
  };
}
