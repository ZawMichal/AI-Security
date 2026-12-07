import type {
  AlertEvent,
  AlertSeverity,
  AuthStatus,
  BenchmarkResultRow,
  CameraBackend,
  CameraInfo,
  CreateCameraPayload,
  DetectionLogRecord,
  DiscoveredCamera,
  HardwareInfo,
  ModelInfo,
  PersonRecord,
  PersonTemplateInfo,
  PolicyRule,
  RuntimeSettings,
  SimilarDetectionMatch,
  SystemHealth,
  VerificationGroup,
  Zone,
} from './types';

let adminToken: string | null =
  typeof window !== 'undefined' ? window.sessionStorage.getItem('multi_ai_sec_admin_token') : null;

export function setAdminToken(token: string | null): void {
  adminToken = token;
  if (typeof window !== 'undefined') {
    if (token) window.sessionStorage.setItem('multi_ai_sec_admin_token', token);
    else window.sessionStorage.removeItem('multi_ai_sec_admin_token');
  }
}

export function getAdminToken(): string | null {
  return adminToken;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (adminToken) {
    headers.set('X-Admin-Token', adminToken);
  }
  const res = await fetch(url, { ...init, headers });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const parsed = (await res.json()) as { detail?: string };
      if (parsed?.detail) detail = parsed.detail;
    } catch {
      const txt = await res.text();
      if (txt) detail = txt;
    }
    throw new Error(`HTTP ${res.status}: ${detail}`);
  }
  return (await res.json()) as T;
}

export function getHealth(): Promise<SystemHealth> {
  return requestJson<SystemHealth>('/api/health');
}

export function getCameras(): Promise<CameraInfo[]> {
  return requestJson<CameraInfo[]>('/api/cameras');
}

export function discoverCameras(backend: CameraBackend = 'auto'): Promise<DiscoveredCamera[]> {
  return requestJson<DiscoveredCamera[]>(
    `/api/devices/cameras?backend=${encodeURIComponent(backend)}`
  );
}

export function createCamera(payload: CreateCameraPayload): Promise<CameraInfo> {
  return requestJson<CameraInfo>('/api/cameras', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function deleteCamera(cameraId: string): Promise<{ deleted: string }> {
  return requestJson<{ deleted: string }>(`/api/cameras/${encodeURIComponent(cameraId)}`, {
    method: 'DELETE',
  });
}

export function startCamera(cameraId: string): Promise<CameraInfo> {
  return requestJson<CameraInfo>(`/api/cameras/${encodeURIComponent(cameraId)}/start`, {
    method: 'POST',
  });
}

export function stopCamera(cameraId: string): Promise<CameraInfo> {
  return requestJson<CameraInfo>(`/api/cameras/${encodeURIComponent(cameraId)}/stop`, {
    method: 'POST',
  });
}

export function getZones(cameraId?: string): Promise<Zone[]> {
  const qs = cameraId ? `?camera_id=${encodeURIComponent(cameraId)}` : '';
  return requestJson<Zone[]>(`/api/zones${qs}`);
}

export function putZones(cameraId: string, zones: Zone[]): Promise<Zone[]> {
  return requestJson<Zone[]>(`/api/cameras/${encodeURIComponent(cameraId)}/zones`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(zones),
  });
}

export function getAlerts(limit = 50, cameraId?: string): Promise<AlertEvent[]> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (cameraId) params.set('camera_id', cameraId);
  return requestJson<AlertEvent[]>(`/api/alerts?${params.toString()}`);
}

export function ackAlert(alertId: string): Promise<AlertEvent> {
  return requestJson<AlertEvent>(`/api/alerts/${encodeURIComponent(alertId)}/ack`, {
    method: 'POST',
  });
}

// --- Settings, Models, Classes, Hardware ---

export function getSettings(): Promise<RuntimeSettings> {
  return requestJson<RuntimeSettings>('/api/settings');
}

export function putSettings(settings: RuntimeSettings): Promise<RuntimeSettings> {
  return requestJson<RuntimeSettings>('/api/settings', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(settings),
  });
}

export function getModels(): Promise<ModelInfo[]> {
  return requestJson<ModelInfo[]>('/api/models');
}

export function getClasses(): Promise<string[]> {
  return requestJson<string[]>('/api/classes');
}

export function getHardware(): Promise<HardwareInfo> {
  return requestJson<HardwareInfo>('/api/hardware');
}

export function runHardwareBenchmark(payload?: {
  models?: string[];
  providers?: string[];
  iterations?: number;
}): Promise<{ hardware: HardwareInfo; results: BenchmarkResultRow[] }> {
  return requestJson('/api/hardware/benchmark', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload ?? {}),
  });
}

// --- Persons & Policy Rules ---

export function getPersons(): Promise<PersonRecord[]> {
  return requestJson<PersonRecord[]>('/api/persons');
}

export function createPerson(payload: {
  display_name: string;
  list_type: 'allowlist' | 'watchlist' | 'neutral';
  consent_note?: string;
  image_base64?: string | null;
}): Promise<PersonRecord> {
  return requestJson<PersonRecord>('/api/persons', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function updatePerson(
  personId: string,
  payload: {
    display_name?: string;
    list_type?: 'allowlist' | 'watchlist' | 'neutral';
    consent_note?: string;
  }
): Promise<PersonRecord> {
  return requestJson<PersonRecord>(`/api/persons/${encodeURIComponent(personId)}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function deletePerson(personId: string): Promise<{ deleted: string }> {
  return requestJson<{ deleted: string }>(`/api/persons/${encodeURIComponent(personId)}`, {
    method: 'DELETE',
  });
}

export function getPersonTemplates(personId: string): Promise<PersonTemplateInfo[]> {
  return requestJson<PersonTemplateInfo[]>(
    `/api/persons/${encodeURIComponent(personId)}/templates`
  );
}

export function uploadPersonPhoto(personId: string, imageBase64: string): Promise<PersonRecord> {
  return requestJson<PersonRecord>(`/api/persons/${encodeURIComponent(personId)}/photos`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_base64: imageBase64 }),
  });
}

export function getVerificationCandidates(
  candidateType?: 'daily_update' | 'unknown_person'
): Promise<{ groups: VerificationGroup[]; total_candidates: number }> {
  const qs = candidateType ? `?candidate_type=${encodeURIComponent(candidateType)}` : '';
  return requestJson(`/api/verification/candidates${qs}`);
}

export function approveVerification(payload: {
  candidate_ids: string[];
  candidate_type: 'daily_update' | 'unknown_person';
  group_key: string;
  captured_date?: string;
  person_id?: string;
  display_name?: string;
  list_type?: 'allowlist' | 'watchlist' | 'neutral';
  consent_note?: string;
}): Promise<{ enrolled: number; dismissed: number; person: PersonRecord | null }> {
  return requestJson('/api/verification/approve', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function dismissVerification(payload: {
  candidate_type: 'daily_update' | 'unknown_person';
  group_key: string;
  captured_date?: string;
}): Promise<{ dismissed: number }> {
  return requestJson('/api/verification/dismiss', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function getPolicies(scope?: string): Promise<PolicyRule[]> {
  const qs = scope ? `?scope=${encodeURIComponent(scope)}` : '';
  return requestJson<PolicyRule[]>(`/api/policies${qs}`);
}

export function createPolicy(payload: {
  scope: string;
  entity_type: 'object' | 'person';
  entity_id: string;
  entity_name: string;
  list_type: 'allowlist' | 'watchlist';
  severity: AlertSeverity;
}): Promise<PolicyRule> {
  return requestJson<PolicyRule>('/api/policies', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function deletePolicy(ruleId: string): Promise<{ deleted: string }> {
  return requestJson<{ deleted: string }>(`/api/policies/${encodeURIComponent(ruleId)}`, {
    method: 'DELETE',
  });
}

// --- Detection Logs, Similar Unknown History, Manual Identification ---

export interface DetectionQueryParams {
  camera_id?: string;
  class_name?: string;
  identity_status?: string;
  search?: string;
  min_confidence?: number;
  sort_by?: string;
  sort_dir?: 'asc' | 'desc';
  limit?: number;
  offset?: number;
}

export function queryDetections(
  params: DetectionQueryParams
): Promise<{ items: DetectionLogRecord[]; total: number }> {
  const qs = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== '') qs.set(k, String(v));
  });
  return requestJson(`/api/detections?${qs.toString()}`);
}

export function detectionCsvUrl(params: DetectionQueryParams): string {
  const qs = new URLSearchParams();
  Object.entries(params).forEach(([k, v]) => {
    if (v !== undefined && v !== '' && k !== 'limit' && k !== 'offset') {
      qs.set(k, String(v));
    }
  });
  return `/api/detections/export.csv?${qs.toString()}`;
}

export function getSimilarDetections(
  eventId: string,
  minSimilarity = 0.65
): Promise<{ event_id: string; total_matches: number; matches: SimilarDetectionMatch[] }> {
  return requestJson(
    `/api/detections/${encodeURIComponent(eventId)}/similar?min_similarity=${minSimilarity}`
  );
}

export function identifyDetection(
  eventId: string,
  payload: {
    person_id?: string;
    display_name?: string;
    list_type?: 'allowlist' | 'watchlist' | 'neutral';
    consent_note?: string;
  }
): Promise<{ person: PersonRecord; event: DetectionLogRecord | null }> {
  return requestJson(`/api/detections/${encodeURIComponent(eventId)}/identify`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
}

export function deleteDetection(eventId: string): Promise<{ deleted: string }> {
  return requestJson<{ deleted: string }>(`/api/detections/${encodeURIComponent(eventId)}`, {
    method: 'DELETE',
  });
}

// --- Admin Auth ---

export function getAuthStatus(): Promise<AuthStatus> {
  return requestJson<AuthStatus>('/api/auth/status');
}

export async function setupAdminPassword(
  newPassword: string,
  currentPassword?: string
): Promise<AuthStatus> {
  const res = await requestJson<AuthStatus & { token: string }>('/api/auth/setup', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ new_password: newPassword, current_password: currentPassword || null }),
  });
  setAdminToken(res.token);
  return { password_configured: res.password_configured, is_admin: res.is_admin };
}

export async function loginAdmin(password: string): Promise<AuthStatus> {
  const res = await requestJson<AuthStatus & { token: string }>('/api/auth/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ password }),
  });
  setAdminToken(res.token);
  return { password_configured: res.password_configured, is_admin: res.is_admin };
}

export async function logoutAdmin(): Promise<void> {
  await requestJson('/api/auth/logout', { method: 'POST' });
  setAdminToken(null);
}
