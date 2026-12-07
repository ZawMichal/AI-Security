import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  createPerson,
  createPolicy,
  deletePerson,
  deletePolicy,
  getClasses,
  getPersons,
  getPersonTemplates,
  getPolicies,
  updatePerson,
  uploadPersonPhoto,
} from '../api/client';
import type {
  AlertSeverity,
  CameraInfo,
  PersonRecord,
  PersonTemplateInfo,
  PolicyRule,
} from '../api/types';
import { ImageInspectorModal } from './ImageInspectorModal';

interface PeopleListsViewProps {
  cameras: CameraInfo[];
  onRequireAdmin: () => void;
}

export function PeopleListsView({ cameras, onRequireAdmin }: PeopleListsViewProps) {
  const [persons, setPersons] = useState<PersonRecord[]>([]);
  const [policies, setPolicies] = useState<PolicyRule[]>([]);
  const [classes, setClasses] = useState<string[]>([]);
  const [error, setError] = useState<string | null>(null);

  // New person form
  const [displayName, setDisplayName] = useState('');
  const [personListType, setPersonListType] = useState<'allowlist' | 'watchlist' | 'neutral'>(
    'neutral'
  );
  const [consentNote, setConsentNote] = useState('');
  const [photoBase64, setPhotoBase64] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [expandedPersonId, setExpandedPersonId] = useState<string | null>(null);
  const [templates, setTemplates] = useState<PersonTemplateInfo[]>([]);
  const [zoomTpl, setZoomTpl] = useState<{ title: string; url: string } | null>(null);

  // New policy rule form
  const [ruleScope, setRuleScope] = useState('global');
  const [entityType, setEntityType] = useState<'object' | 'person'>('object');
  const [classSearch, setClassSearch] = useState('');
  const [selectedClass, setSelectedClass] = useState('person');
  const [selectedPersonId, setSelectedPersonId] = useState('');
  const [ruleListType, setRuleListType] = useState<'allowlist' | 'watchlist'>('watchlist');
  const [ruleSeverity, setRuleSeverity] = useState<AlertSeverity>('warning');
  const [scopeFilter, setScopeFilter] = useState('all');

  const loadAll = useCallback(async () => {
    try {
      const [pList, polList, clsList] = await Promise.all([
        getPersons(),
        getPolicies(),
        getClasses(),
      ]);
      setPersons(pList);
      setPolicies(polList);
      setClasses(clsList);
      if (pList.length > 0 && !selectedPersonId) {
        setSelectedPersonId(pList[0].person_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load people & lists');
    }
  }, [selectedPersonId]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const filteredClasses = useMemo(() => {
    const q = classSearch.trim().toLowerCase();
    if (!q) return classes;
    return classes.filter((c) => c.toLowerCase().includes(q));
  }, [classes, classSearch]);

  const handlePhotoUpload = (ev: React.ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    if (!file) {
      setPhotoBase64(null);
      return;
    }
    const reader = new FileReader();
    reader.onload = () => setPhotoBase64(typeof reader.result === 'string' ? reader.result : null);
    reader.readAsDataURL(file);
  };

  const handleEnrollPerson = async (ev: React.FormEvent) => {
    ev.preventDefault();
    if (!displayName.trim()) return;
    setBusy(true);
    setError(null);
    try {
      await createPerson({
        display_name: displayName.trim(),
        list_type: personListType,
        consent_note: consentNote.trim(),
        image_base64: photoBase64,
      });
      setDisplayName('');
      setConsentNote('');
      setPhotoBase64(null);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Enrollment failed');
    } finally {
      setBusy(false);
    }
  };

  const handlePersonListChange = async (
    personId: string,
    listType: 'allowlist' | 'watchlist' | 'neutral'
  ) => {
    setError(null);
    try {
      await updatePerson(personId, { list_type: listType });
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Update failed');
    }
  };

  const handleDeletePerson = async (personId: string) => {
    setError(null);
    try {
      await deletePerson(personId);
      if (expandedPersonId === personId) setExpandedPersonId(null);
      await loadAll();
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Delete failed';
      if (msg.includes('403')) onRequireAdmin();
      setError(msg);
    }
  };

  const handleToggleTemplates = async (personId: string) => {
    if (expandedPersonId === personId) {
      setExpandedPersonId(null);
      return;
    }
    setExpandedPersonId(personId);
    try {
      const list = await getPersonTemplates(personId);
      setTemplates(list);
    } catch {
      setTemplates([]);
    }
  };

  const handleAddExtraPhoto = (personId: string, ev: React.ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async () => {
      if (typeof reader.result !== 'string') return;
      setBusy(true);
      setError(null);
      try {
        await uploadPersonPhoto(personId, reader.result);
        await loadAll();
        const list = await getPersonTemplates(personId);
        setTemplates(list);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Photo upload failed');
      } finally {
        setBusy(false);
      }
    };
    reader.readAsDataURL(file);
  };

  const handleAddPolicy = async (ev: React.FormEvent) => {
    ev.preventDefault();
    setBusy(true);
    setError(null);
    try {
      let entityId = selectedClass;
      let entityName = selectedClass;
      if (entityType === 'person') {
        const p = persons.find((item) => item.person_id === selectedPersonId);
        if (!p) throw new Error('Select an enrolled person first');
        entityId = p.person_id;
        entityName = p.display_name;
      }
      await createPolicy({
        scope: ruleScope,
        entity_type: entityType,
        entity_id: entityId,
        entity_name: entityName,
        list_type: ruleListType,
        severity: ruleSeverity,
      });
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not add policy rule');
    } finally {
      setBusy(false);
    }
  };

  const handleDeletePolicy = async (ruleId: string) => {
    setError(null);
    try {
      await deletePolicy(ruleId);
      await loadAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not remove rule');
    }
  };

  const visiblePolicies = useMemo(() => {
    if (scopeFilter === 'all') return policies;
    return policies.filter((p) => p.scope === scopeFilter);
  }, [policies, scopeFilter]);

  return (
    <div className="page-grid">
      {/* Known People Enrollment & Directory */}
      <div className="panel-card">
        <h2>Known People Directory ({persons.length})</h2>
        {error && <div className="error-banner">{error}</div>}

        <form className="modal-body" onSubmit={handleEnrollPerson}>
          <div className="two-col">
            <input
              type="text"
              placeholder="Person display name (e.g. John)"
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              required
            />
            <select
              value={personListType}
              onChange={(e) =>
                setPersonListType(e.target.value as 'allowlist' | 'watchlist' | 'neutral')
              }
            >
              <option value="neutral">Neutral (Known)</option>
              <option value="allowlist">Allowlist / Whitelist</option>
              <option value="watchlist">Watchlist / Blacklist</option>
            </select>
          </div>
          <div className="two-col">
            <input
              type="text"
              placeholder="Authorized consent note (optional)"
              value={consentNote}
              onChange={(e) => setConsentNote(e.target.value)}
            />
            <input type="file" accept="image/*" onChange={handlePhotoUpload} />
          </div>
          <div>
            <button type="submit" className="btn btn-primary" disabled={busy}>
              {busy ? 'Enrolling...' : 'Enroll Known Person'}
            </button>
            <span className="muted" style={{ marginLeft: 10 }}>
              Embeddings are encrypted at rest (AES-256-GCM).
            </span>
          </div>
        </form>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Name</th>
                <th>Global List</th>
                <th>Samples</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {persons.length === 0 && (
                <tr>
                  <td colSpan={4} className="muted">
                    No people enrolled yet. Enroll above or identify someone from Detection Logs.
                  </td>
                </tr>
              )}
              {persons.map((p) => (
                <tr key={p.person_id}>
                  <td>
                    <strong>{p.display_name}</strong>
                    <div className="muted">{p.person_id}</div>
                  </td>
                  <td>
                    <select
                      value={p.list_type}
                      onChange={(e) =>
                        void handlePersonListChange(
                          p.person_id,
                          e.target.value as 'allowlist' | 'watchlist' | 'neutral'
                        )
                      }
                    >
                      <option value="neutral">neutral</option>
                      <option value="allowlist">allowlist</option>
                      <option value="watchlist">watchlist</option>
                    </select>
                  </td>
                  <td>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => void handleToggleTemplates(p.person_id)}
                    >
                      {p.embedding_count} template(s)
                    </button>
                  </td>
                  <td>
                    <div className="preset-group">
                      <label className="btn" style={{ cursor: 'pointer' }}>
                        + Photo
                        <input
                          type="file"
                          accept="image/*"
                          style={{ display: 'none' }}
                          onChange={(e) => handleAddExtraPhoto(p.person_id, e)}
                        />
                      </label>
                      <button
                        type="button"
                        className="btn btn-danger"
                        onClick={() => void handleDeletePerson(p.person_id)}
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

        {expandedPersonId && (
          <div className="verif-group" style={{ marginTop: 8 }}>
            <div className="row-between">
              <strong>
                Stored Face Templates ({templates.length}) —{' '}
                {persons.find((p) => p.person_id === expandedPersonId)?.display_name}
              </strong>
              <button
                type="button"
                className="btn"
                onClick={() => setExpandedPersonId(null)}
              >
                Hide
              </button>
            </div>
            {templates.length === 0 ? (
              <span className="muted">No stored face images yet. Upload photos or approve in Verification tab.</span>
            ) : (
              <div className="verif-cards">
                {templates.map((t) => {
                  const url = `/api/templates/${encodeURIComponent(t.embedding_id)}/crop.jpg`;
                  return (
                    <div key={t.embedding_id} className="verif-card">
                      {t.has_crop ? (
                        <img
                          src={url}
                          alt="template"
                          className="verif-img"
                          onClick={() =>
                            setZoomTpl({
                              title: `Template (${t.captured_date ?? 'unknown date'}) · Quality ${Math.round(t.quality_score * 100)}%`,
                              url,
                            })
                          }
                        />
                      ) : (
                        <div className="verif-img muted" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                          No preview
                        </div>
                      )}
                      <div className="muted" style={{ fontSize: 11 }}>
                        {t.captured_date ?? '-'} · Q {Math.round(t.quality_score * 100)}% ({t.source})
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}
      </div>

      <ImageInspectorModal
        open={zoomTpl !== null}
        title={zoomTpl?.title ?? ''}
        imageUrl={zoomTpl?.url ?? ''}
        onClose={() => setZoomTpl(null)}
      />

      {/* Global & Per-Camera Allowlist / Watchlist Rules + Full 80-Class YOLO Catalog */}
      <div className="panel-card">
        <h2>Allowlists & Watchlists — Global & Per-Camera ({classes.length} YOLO Labels)</h2>

        <form className="modal-body" onSubmit={handleAddPolicy}>
          <div className="two-col">
            <label className="form-field">
              <span className="muted">Scope (Multi-Camera Global or Specific Camera)</span>
              <select value={ruleScope} onChange={(e) => setRuleScope(e.target.value)}>
                <option value="global">Global (All Cameras)</option>
                {cameras.map((c) => (
                  <option key={c.camera_id} value={c.camera_id}>
                    Camera: {c.name} ({c.camera_id})
                  </option>
                ))}
              </select>
            </label>
            <label className="form-field">
              <span className="muted">Target Type</span>
              <select
                value={entityType}
                onChange={(e) => setEntityType(e.target.value as 'object' | 'person')}
              >
                <option value="object">YOLO26 Object Label (80 classes)</option>
                <option value="person">Enrolled Person</option>
              </select>
            </label>
          </div>

          {entityType === 'object' ? (
            <div className="two-col">
              <input
                type="text"
                placeholder="Search 80 YOLO26 labels (e.g. car, knife, dog)..."
                value={classSearch}
                onChange={(e) => {
                  setClassSearch(e.target.value);
                  const first = classes.find((c) =>
                    c.toLowerCase().includes(e.target.value.trim().toLowerCase())
                  );
                  if (first) setSelectedClass(first);
                }}
              />
              <select value={selectedClass} onChange={(e) => setSelectedClass(e.target.value)}>
                {filteredClasses.map((cls) => (
                  <option key={cls} value={cls}>
                    {cls}
                  </option>
                ))}
              </select>
            </div>
          ) : (
            <select
              value={selectedPersonId}
              onChange={(e) => setSelectedPersonId(e.target.value)}
            >
              {persons.length === 0 && <option value="">No enrolled persons yet</option>}
              {persons.map((p) => (
                <option key={p.person_id} value={p.person_id}>
                  {p.display_name} ({p.person_id})
                </option>
              ))}
            </select>
          )}

          <div className="two-col">
            <select
              value={ruleListType}
              onChange={(e) => setRuleListType(e.target.value as 'allowlist' | 'watchlist')}
            >
              <option value="watchlist">Watchlist / Blacklist (Trigger Alert)</option>
              <option value="allowlist">Allowlist / Whitelist (Suppress Zone Alerts)</option>
            </select>
            <select
              value={ruleSeverity}
              onChange={(e) => setRuleSeverity(e.target.value as AlertSeverity)}
            >
              <option value="warning">warning</option>
              <option value="critical">critical</option>
            </select>
          </div>

          <div>
            <button type="submit" className="btn btn-primary" disabled={busy}>
              Add List Rule
            </button>
          </div>
        </form>

        <div className="row-between">
          <span className="muted">Active Rules ({visiblePolicies.length})</span>
          <select value={scopeFilter} onChange={(e) => setScopeFilter(e.target.value)}>
            <option value="all">All Scopes</option>
            <option value="global">Global Only</option>
            {cameras.map((c) => (
              <option key={c.camera_id} value={c.camera_id}>
                {c.name}
              </option>
            ))}
          </select>
        </div>

        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Scope</th>
                <th>Type</th>
                <th>Target</th>
                <th>List</th>
                <th>Severity</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {visiblePolicies.length === 0 && (
                <tr>
                  <td colSpan={6} className="muted">
                    No allowlist/watchlist rules configured yet.
                  </td>
                </tr>
              )}
              {visiblePolicies.map((r) => (
                <tr key={r.rule_id}>
                  <td>{r.scope === 'global' ? 'Global' : r.scope}</td>
                  <td>{r.entity_type}</td>
                  <td>{r.entity_name}</td>
                  <td>
                    <span className={`badge ${r.list_type === 'allowlist' ? 'acked' : ''}`}>
                      {r.list_type}
                    </span>
                  </td>
                  <td>{r.severity}</td>
                  <td>
                    <button
                      type="button"
                      className="btn btn-danger"
                      onClick={() => void handleDeletePolicy(r.rule_id)}
                    >
                      Remove
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
