import { useCallback, useEffect, useState } from 'react';
import {
  approveVerification,
  dismissVerification,
  getPersons,
  getVerificationCandidates,
} from '../api/client';
import type { PersonRecord, VerificationGroup } from '../api/types';
import { ImageInspectorModal } from './ImageInspectorModal';

interface VerificationViewProps {
  dailyLimit: number;
  onPendingCountChange?: (count: number) => void;
}

export function VerificationView({ dailyLimit, onPendingCountChange }: VerificationViewProps) {
  const [groups, setGroups] = useState<VerificationGroup[]>([]);
  const [persons, setPersons] = useState<PersonRecord[]>([]);
  const [selectedByGroup, setSelectedByGroup] = useState<Record<string, string[]>>({});
  const [nameByGroup, setNameByGroup] = useState<Record<string, string>>({});
  const [listByGroup, setListByGroup] = useState<
    Record<string, 'allowlist' | 'watchlist' | 'neutral'>
  >({});
  const [assignPersonByGroup, setAssignPersonByGroup] = useState<Record<string, string>>({});
  const [modeByGroup, setModeByGroup] = useState<Record<string, 'new' | 'existing'>>({});

  const [zoomImg, setZoomImg] = useState<{ title: string; url: string } | null>(null);
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadData = useCallback(async () => {
    setError(null);
    try {
      const [verifRes, pList] = await Promise.all([getVerificationCandidates(), getPersons()]);
      setGroups(verifRes.groups);
      setPersons(pList);
      onPendingCountChange?.(verifRes.groups.length);

      setSelectedByGroup((prev) => {
        const next = { ...prev };
        for (const g of verifRes.groups) {
          const gk = `${g.candidate_type}:${g.group_key}:${g.captured_date}`;
          if (!(gk in next)) {
            // Pre-select candidates with detected faces so operator can quickly uncheck blurry ones
            next[gk] = g.candidates.filter((c) => c.has_face || c.quality_score >= 0.4).map((c) => c.candidate_id);
          }
        }
        return next;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load verification queue');
    }
  }, [onPendingCountChange]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const gKey = (g: VerificationGroup) => `${g.candidate_type}:${g.group_key}:${g.captured_date}`;

  const toggleCandidate = (group: VerificationGroup, candId: string) => {
    const key = gKey(group);
    setSelectedByGroup((prev) => {
      const cur = prev[key] ?? [];
      const next = cur.includes(candId) ? cur.filter((id) => id !== candId) : [...cur, candId];
      return { ...prev, [key]: next };
    });
  };

  const handleApproveDaily = async (group: VerificationGroup) => {
    const key = gKey(group);
    const chosen = selectedByGroup[key] ?? [];
    setBusyKey(key);
    setError(null);
    setNotice(null);
    try {
      const res = await approveVerification({
        candidate_ids: chosen,
        candidate_type: 'daily_update',
        group_key: group.group_key,
        captured_date: group.captured_date,
        person_id: group.person_id ?? undefined,
      });
      setNotice(
        chosen.length > 0
          ? `Added ${res.enrolled} daily appearance photo(s) for ${group.display_name}.`
          : `Skipped daily update for ${group.display_name}.`
      );
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Approval failed');
    } finally {
      setBusyKey(null);
    }
  };

  const handleApproveUnknown = async (group: VerificationGroup) => {
    const key = gKey(group);
    const chosen = selectedByGroup[key] ?? [];
    const mode = modeByGroup[key] ?? 'new';
    setBusyKey(key);
    setError(null);
    setNotice(null);
    try {
      if (chosen.length === 0) {
        await dismissVerification({
          candidate_type: 'unknown_person',
          group_key: group.group_key,
          captured_date: group.captured_date,
        });
        setNotice('Dismissed unknown appearance (0 images selected).');
      } else if (mode === 'existing') {
        const pid = assignPersonByGroup[key] || persons[0]?.person_id;
        if (!pid) throw new Error('Select an existing person first');
        const res = await approveVerification({
          candidate_ids: chosen,
          candidate_type: 'unknown_person',
          group_key: group.group_key,
          captured_date: group.captured_date,
          person_id: pid,
        });
        setNotice(`Added ${res.enrolled} image(s) to ${res.person?.display_name ?? pid}.`);
      } else {
        const name = (nameByGroup[key] || '').trim();
        if (!name) throw new Error('Enter a name for the new person');
        const res = await approveVerification({
          candidate_ids: chosen,
          candidate_type: 'unknown_person',
          group_key: group.group_key,
          captured_date: group.captured_date,
          display_name: name,
          list_type: listByGroup[key] ?? 'neutral',
        });
        setNotice(`Enrolled '${res.person?.display_name}' with ${res.enrolled} face template(s).`);
      }
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Verification failed');
    } finally {
      setBusyKey(null);
    }
  };

  const handleDismiss = async (group: VerificationGroup) => {
    const key = gKey(group);
    setBusyKey(key);
    setError(null);
    try {
      await dismissVerification({
        candidate_type: group.candidate_type,
        group_key: group.group_key,
        captured_date: group.captured_date,
      });
      await loadData();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Dismiss failed');
    } finally {
      setBusyKey(null);
    }
  };

  const dailyGroups = groups.filter((g) => g.candidate_type === 'daily_update');
  const unknownGroups = groups.filter((g) => g.candidate_type === 'unknown_person');

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div className="panel-card">
        <div className="row-between">
          <div>
            <h2 style={{ border: 'none', paddingBottom: 0 }}>
              Detection & Daily Appearance Verification
            </h2>
            <p className="muted" style={{ margin: '4px 0 0' }}>
              Review up to <strong>{dailyLimit}</strong> clearest face-detected shots per person
              (configurable in Settings). Click any image to open and zoom in. Pick 0 to{' '}
              {dailyLimit} clear shots to approve.
            </p>
          </div>
          <button type="button" className="btn" onClick={() => void loadData()}>
            Refresh Queue
          </button>
        </div>
        {error && <div className="error-banner">{error}</div>}
        {notice && <div className="success-banner">{notice}</div>}
      </div>

      {/* Section 1: Daily Appearance Updates for Known People */}
      <div className="panel-card">
        <h2>Daily Appearance Updates — Known People ({dailyGroups.length})</h2>
        {dailyGroups.length === 0 && (
          <span className="muted">
            No pending daily updates. When a known person is seen on a new day with clear face
            shots, their best {dailyLimit} images will appear here for manual approval.
          </span>
        )}
        {dailyGroups.map((group) => {
          const key = gKey(group);
          const chosen = selectedByGroup[key] ?? [];
          return (
            <div key={key} className="verif-group">
              <div className="row-between">
                <div>
                  <strong>{group.display_name}</strong>{' '}
                  <span className="muted">
                    · Date: {group.captured_date} · Camera: {group.camera_id}
                  </span>
                </div>
                <div className="preset-group">
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={busyKey === key}
                    onClick={() => void handleApproveDaily(group)}
                  >
                    Save Selected ({chosen.length}) for Today
                  </button>
                  <button
                    type="button"
                    className="btn"
                    disabled={busyKey === key}
                    onClick={() => void handleDismiss(group)}
                  >
                    Dismiss
                  </button>
                </div>
              </div>

              <div className="verif-cards">
                {group.candidates.map((c) => {
                  const checked = chosen.includes(c.candidate_id);
                  const url = `/api/verification/candidates/${encodeURIComponent(c.candidate_id)}/crop.jpg`;
                  return (
                    <div
                      key={c.candidate_id}
                      className={`verif-card ${checked ? 'selected' : ''}`}
                    >
                      <img
                        src={url}
                        alt={group.display_name}
                        className="verif-img"
                        onClick={() =>
                          setZoomImg({
                            title: `${group.display_name} — Quality ${Math.round(c.quality_score * 100)}%`,
                            url,
                          })
                        }
                      />
                      <div className="verif-meta">
                        <label className="toggle-label">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleCandidate(group, c.candidate_id)}
                          />
                          Include
                        </label>
                        <span className={`badge ${c.has_face ? 'acked' : ''}`}>
                          {c.has_face ? 'Face' : 'Crop'} · {Math.round(c.quality_score * 100)}%
                        </span>
                      </div>
                      <div className="muted" style={{ fontSize: 11 }}>
                        Sharpness: {c.sharpness.toFixed(0)} · Click photo to zoom
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}
      </div>

      {/* Section 2: Unknown People to Identify or Enroll */}
      <div className="panel-card">
        <h2>Unknown People — Manual Identification ({unknownGroups.length})</h2>
        {unknownGroups.length === 0 && (
          <span className="muted">
            No pending unknown person candidates yet. Clear face shots of unrecognized people will
            queue here automatically.
          </span>
        )}
        {unknownGroups.map((group) => {
          const key = gKey(group);
          const chosen = selectedByGroup[key] ?? [];
          const mode = modeByGroup[key] ?? 'new';
          return (
            <div key={key} className="verif-group">
              <div className="row-between">
                <div>
                  <strong>Unknown Person</strong>{' '}
                  <span className="muted">
                    · Camera: {group.camera_id} · Date: {group.captured_date} ·{' '}
                    {group.candidates.length} best shot(s)
                  </span>
                </div>
                <button
                  type="button"
                  className="btn"
                  disabled={busyKey === key}
                  onClick={() => void handleDismiss(group)}
                >
                  Dismiss All
                </button>
              </div>

              <div className="verif-cards">
                {group.candidates.map((c) => {
                  const checked = chosen.includes(c.candidate_id);
                  const url = `/api/verification/candidates/${encodeURIComponent(c.candidate_id)}/crop.jpg`;
                  return (
                    <div
                      key={c.candidate_id}
                      className={`verif-card ${checked ? 'selected' : ''}`}
                    >
                      <img
                        src={url}
                        alt="Unknown person"
                        className="verif-img"
                        onClick={() =>
                          setZoomImg({
                            title: `Unknown (${group.camera_id}) — Quality ${Math.round(c.quality_score * 100)}%`,
                            url,
                          })
                        }
                      />
                      <div className="verif-meta">
                        <label className="toggle-label">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleCandidate(group, c.candidate_id)}
                          />
                          Select
                        </label>
                        <span className={`badge ${c.has_face ? 'acked' : ''}`}>
                          {c.has_face ? 'Face' : 'Crop'} · {Math.round(c.quality_score * 100)}%
                        </span>
                      </div>
                      <div className="muted" style={{ fontSize: 11 }}>
                        Sharpness: {c.sharpness.toFixed(0)} · Click photo to zoom
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="zone-form">
                <select
                  value={mode}
                  onChange={(e) =>
                    setModeByGroup((prev) => ({
                      ...prev,
                      [key]: e.target.value as 'new' | 'existing',
                    }))
                  }
                >
                  <option value="new">Enroll as New Person</option>
                  <option value="existing" disabled={persons.length === 0}>
                    Add to Existing Person ({persons.length})
                  </option>
                </select>

                {mode === 'new' ? (
                  <>
                    <input
                      type="text"
                      placeholder="Person name (e.g. John)"
                      value={nameByGroup[key] ?? ''}
                      onChange={(e) =>
                        setNameByGroup((prev) => ({ ...prev, [key]: e.target.value }))
                      }
                    />
                    <select
                      value={listByGroup[key] ?? 'neutral'}
                      onChange={(e) =>
                        setListByGroup((prev) => ({
                          ...prev,
                          [key]: e.target.value as 'allowlist' | 'watchlist' | 'neutral',
                        }))
                      }
                    >
                      <option value="neutral">Neutral</option>
                      <option value="allowlist">Allowlist</option>
                      <option value="watchlist">Watchlist</option>
                    </select>
                  </>
                ) : (
                  <select
                    value={assignPersonByGroup[key] ?? persons[0]?.person_id ?? ''}
                    onChange={(e) =>
                      setAssignPersonByGroup((prev) => ({ ...prev, [key]: e.target.value }))
                    }
                  >
                    {persons.map((p) => (
                      <option key={p.person_id} value={p.person_id}>
                        {p.display_name} ({p.list_type})
                      </option>
                    ))}
                  </select>
                )}

                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={busyKey === key}
                  onClick={() => void handleApproveUnknown(group)}
                >
                  Approve Selected ({chosen.length})
                </button>
              </div>
            </div>
          );
        })}
      </div>

      <ImageInspectorModal
        open={zoomImg !== null}
        title={zoomImg?.title ?? ''}
        imageUrl={zoomImg?.url ?? ''}
        onClose={() => setZoomImg(null)}
      />
    </div>
  );
}
