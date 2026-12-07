export type AlertSeverity = 'warning' | 'critical';
export type SourceKind = 'rtsp' | 'usb' | 'video_file' | 'synthetic';
export type CameraBackend = 'auto' | 'dshow' | 'msmf' | 'v4l2' | 'any';
export type ProviderPref = 'auto' | 'cpu' | 'cuda' | 'directml' | 'openvino';

export interface BBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface Point2D {
  x: number;
  y: number;
}

export interface ClassCandidate {
  class_id: number;
  class_name: string;
  confidence: number;
}

export interface Detection {
  bbox: BBox;
  class_id: number;
  class_name: string;
  confidence: number;
  detector_name: string;
  top_k_classes?: ClassCandidate[];
}

export interface IdentityCandidate {
  person_id: string;
  display_name: string;
  similarity: number;
}

export interface IdentityMatch {
  status: 'matched' | 'unknown' | 'pending' | 'low_quality';
  matched_person_id: string | null;
  display_name: string;
  top_k: IdentityCandidate[];
  margin: number | null;
  frames_aggregated: number;
  metric: 'cosine_similarity';
  updated_utc: string;
}

export interface Track {
  track_id: number;
  camera_id: string;
  bbox: BBox;
  class_id: number;
  class_name: string;
  confidence: number;
  age_frames: number;
  hits: number;
  time_since_update: number;
  first_seen_monotonic_s: number;
  last_seen_monotonic_s: number;
  vx_per_s?: number;
  vy_per_s?: number;
  identity: IdentityMatch | null;
  top_k_classes?: ClassCandidate[];
}

export interface Zone {
  zone_id: string;
  name: string;
  camera_id: string;
  polygon: Point2D[];
  severity: AlertSeverity;
  enabled: boolean;
  target_classes: string[];
}

export interface AlertEvent {
  alert_id: string;
  camera_id: string;
  zone_id: string | null;
  track_id: number | null;
  severity: AlertSeverity;
  rule_name: string;
  message: string;
  created_utc: string;
  requires_human_review: boolean;
  acknowledged: boolean;
  metadata: Record<string, unknown>;
}

export interface CameraHealthSummary {
  camera_id: string;
  source_kind: string;
  status: string;
  frames_captured: number;
  frames_dropped: number;
  reconnect_attempts: number;
  actual_fps: number;
  ai_fps?: number;
  processed_frames: number;
  error_count: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  active_tracks: number;
  latest_detections: number;
  last_error: string | null;
}

export interface CameraInfo {
  camera_id: string;
  name: string;
  source_type: SourceKind;
  enabled: boolean;
  device_index?: number | null;
  backend?: CameraBackend;
  uri?: string | null;
  target_fps: number;
  width: number;
  height: number;
  health: CameraHealthSummary;
}

export interface DiscoveredCamera {
  device_index: number;
  name: string;
  backend: CameraBackend;
  path?: string;
  width?: number;
  height?: number;
}

export interface SystemHealth {
  status: string;
  profile: string;
  cameras: number;
  detector_name: string;
  detector_providers: string[];
}

export interface CreateCameraPayload {
  camera_id: string;
  name: string;
  enabled?: boolean;
  source_type: SourceKind;
  device_index?: number | null;
  backend?: CameraBackend;
  uri?: string | null;
  target_fps?: number;
  width?: number;
  height?: number;
  queue_size?: number;
  loop_video?: boolean;
  seed?: number;
  synthetic_targets?: number;
}

export interface RuntimeSettings {
  detector_kind: 'mock' | 'onnx';
  model_path: string | null;
  provider_preference: ProviderPref;
  confidence_threshold: number;
  min_label_confidence: number;
  top_k_labels: number;
  top_k_identities: number;
  identity_enabled: boolean;
  identity_similarity_threshold: number;
  identity_margin_threshold: number;
  identity_refresh_interval_frames: number;
  min_face_quality: number;
  daily_best_candidates_limit: number;
  min_initial_templates: number;
  max_templates_per_person: number;
  reappear_grace_seconds: number;
  recording_enabled: boolean;
  motion_hold_seconds: number;
  detached_preview: boolean;
  detection_max_fps: number;
  smooth_overlay_boxes: boolean;
}

export interface ModelInfo {
  id: string;
  name: string;
  kind: 'mock' | 'onnx';
  model_path: string | null;
  size_mb: number;
}

export interface HardwareInfo {
  cpu: string;
  platform: string;
  onnxruntime_version: string | null;
  available_providers: string[];
  cuda_ready: boolean;
  directml_ready: boolean;
  openvino_ready: boolean;
  nvidia_gpu: { present: boolean; name: string | null; driver: string | null };
  cuda_note: string;
}

export interface BenchmarkResultRow {
  model: string;
  model_path: string;
  size_mb: number;
  provider: string;
  active_providers: string[];
  p50_ms: number;
  p95_ms: number;
  fps: number;
  error: string | null;
}

export interface PersonRecord {
  person_id: string;
  display_name: string;
  list_type: 'allowlist' | 'watchlist' | 'neutral';
  consent_note: string;
  enrolled_at_utc: string;
  expires_at_utc: string | null;
  embedding_count: number;
}

export interface PolicyRule {
  rule_id: string;
  scope: string;
  entity_type: 'object' | 'person';
  entity_id: string;
  entity_name: string;
  list_type: 'allowlist' | 'watchlist';
  severity: AlertSeverity;
  enabled: boolean;
  created_utc: string;
}

export interface DetectionLogRecord {
  event_id: string;
  camera_id: string;
  track_id: number;
  class_name: string;
  confidence: number;
  top_k_classes: ClassCandidate[];
  identity_status: string;
  matched_person_id: string | null;
  display_name: string;
  top_k_identities: IdentityCandidate[];
  first_seen_utc: string;
  last_seen_utc: string;
  duration_seconds: number;
  frame_count: number;
  has_crop: boolean;
  has_scene: boolean;
  raw_detections: Detection[];
  recording_id: string | null;
  recording_offset_s: number;
}

export interface VerificationCandidate {
  candidate_id: string;
  candidate_type: 'daily_update' | 'unknown_person';
  group_key: string;
  person_id: string | null;
  display_name: string;
  camera_id: string;
  event_id: string | null;
  captured_date: string;
  captured_utc: string;
  quality_score: number;
  sharpness: number;
  has_face: boolean;
  face_score: number;
  status: 'pending' | 'approved' | 'dismissed';
  has_crop: boolean;
}

export interface VerificationGroup {
  candidate_type: 'daily_update' | 'unknown_person';
  group_key: string;
  person_id: string | null;
  display_name: string;
  camera_id: string;
  event_id: string | null;
  captured_date: string;
  candidates: VerificationCandidate[];
}

export interface PersonTemplateInfo {
  embedding_id: string;
  model_name: string;
  quality_score: number;
  captured_date: string | null;
  has_crop: boolean;
  source: string;
  created_at_utc: string;
}

export interface SimilarDetectionMatch {
  event: DetectionLogRecord;
  similarity: number;
  metric: 'cosine_similarity';
}

export interface AuthStatus {
  password_configured: boolean;
  is_admin: boolean;
}

export interface FrameMessage {
  type: 'frame';
  camera_id: string;
  frame_index: number;
  captured_utc: string;
  width: number;
  height: number;
  latency_ms: number;
  detections: Detection[];
  tracks: Track[];
}

export type WsMessage =
  | { type: 'hello'; cameras: CameraInfo[]; zones: Zone[] }
  | { type: 'cameras'; cameras: CameraInfo[] }
  | { type: 'settings'; settings: RuntimeSettings }
  | FrameMessage
  | { type: 'alert'; alert: AlertEvent }
  | { type: 'alert_ack'; alert_id: string }
  | { type: 'health'; cameras: CameraHealthSummary[] }
  | { type: 'zones'; camera_id: string; zones: Zone[] };

export interface LayerVisibility {
  boxes: boolean;
  labels: boolean;
  trackIds: boolean;
  zones: boolean;
  hiddenClasses: string[];
}

export interface SelectedTrackRef {
  cameraId: string;
  trackId: number;
}
