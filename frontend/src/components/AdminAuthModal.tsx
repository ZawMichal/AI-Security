import { useState } from 'react';
import { loginAdmin, logoutAdmin, setupAdminPassword } from '../api/client';
import type { AuthStatus } from '../api/types';

interface AdminAuthModalProps {
  open: boolean;
  authStatus: AuthStatus;
  onClose: () => void;
  onAuthChanged: (next: AuthStatus) => void;
}

export function AdminAuthModal({
  open,
  authStatus,
  onClose,
  onAuthChanged,
}: AdminAuthModalProps) {
  const [password, setPassword] = useState('');
  const [newPassword, setNewPassword] = useState('');
  const [currentPassword, setCurrentPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const handleLogin = async (ev: React.FormEvent) => {
    ev.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const next = await loginAdmin(password);
      setPassword('');
      onAuthChanged(next);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Login failed');
    } finally {
      setBusy(false);
    }
  };

  const handleSetup = async (ev: React.FormEvent) => {
    ev.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const next = await setupAdminPassword(newPassword, currentPassword || undefined);
      setNewPassword('');
      setCurrentPassword('');
      onAuthChanged(next);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not update admin password');
    } finally {
      setBusy(false);
    }
  };

  const handleLock = async () => {
    setBusy(true);
    setError(null);
    try {
      await logoutAdmin();
      onAuthChanged({ password_configured: authStatus.password_configured, is_admin: false });
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Logout failed');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" style={{ maxWidth: 440 }} onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <h2>Admin Permissions</h2>
          <button type="button" className="btn" onClick={onClose}>
            Close
          </button>
        </div>

        <p className="muted" style={{ margin: 0 }}>
          When an admin password is set, deleting enrolled people or detection history requires
          unlocking admin mode. All admin actions are recorded in the append-only audit log.
        </p>

        {error && <div className="error-banner">{error}</div>}

        {authStatus.password_configured && !authStatus.is_admin && (
          <form className="modal-body" onSubmit={handleLogin}>
            <label className="form-field">
              <span className="muted">Enter Admin Password to Unlock</span>
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                required
                autoFocus
              />
            </label>
            <button type="submit" className="btn btn-primary" disabled={busy}>
              {busy ? 'Unlocking...' : 'Unlock Admin'}
            </button>
          </form>
        )}

        {authStatus.password_configured && authStatus.is_admin && (
          <div className="modal-body">
            <div className="device-row">
              <span>Admin session is currently <strong>unlocked</strong>.</span>
              <button type="button" className="btn btn-danger" disabled={busy} onClick={handleLock}>
                Lock Now
              </button>
            </div>
            <form className="modal-body" onSubmit={handleSetup}>
              <strong style={{ fontSize: 13 }}>Change Admin Password</strong>
              <input
                type="password"
                placeholder="Current password"
                value={currentPassword}
                onChange={(e) => setCurrentPassword(e.target.value)}
                required
              />
              <input
                type="password"
                placeholder="New password (min 4 chars)"
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
                minLength={4}
                required
              />
              <button type="submit" className="btn" disabled={busy}>
                Update Password
              </button>
            </form>
          </div>
        )}

        {!authStatus.password_configured && (
          <form className="modal-body" onSubmit={handleSetup}>
            <label className="form-field">
              <span className="muted">Set Admin Password (min 4 characters)</span>
              <input
                type="password"
                placeholder="Choose admin password"
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
                minLength={4}
                required
                autoFocus
              />
            </label>
            <button type="submit" className="btn btn-primary" disabled={busy}>
              {busy ? 'Saving...' : 'Enable Admin Password'}
            </button>
          </form>
        )}
      </div>
    </div>
  );
}
