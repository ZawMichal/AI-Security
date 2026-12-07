import { useState } from 'react';
import type { AlertEvent } from '../api/types';

interface AlertsPanelProps {
  alerts: AlertEvent[];
  onAcknowledge: (alertId: string) => Promise<void>;
}

export function AlertsPanel({ alerts, onAcknowledge }: AlertsPanelProps) {
  const [pendingId, setPendingId] = useState<string | null>(null);

  const handleAck = async (alertId: string) => {
    setPendingId(alertId);
    try {
      await onAcknowledge(alertId);
    } finally {
      setPendingId(null);
    }
  };

  return (
    <div className="panel-card">
      <h2>Live Alerts ({alerts.length})</h2>
      <div className="alerts-list">
        {alerts.length === 0 && <span className="muted">No alerts recorded yet.</span>}
        {alerts.map((alert) => (
          <div key={alert.alert_id} className={`alert-row ${alert.severity}`}>
            <div className="alert-top">
              <strong>{alert.severity.toUpperCase()}</strong>
              <span className="muted">
                {new Date(alert.created_utc).toLocaleTimeString()}
              </span>
            </div>
            <div>{alert.message}</div>
            <div className="alert-top">
              <span className="muted">Camera: {alert.camera_id}</span>
              {alert.acknowledged ? (
                <span className="badge acked">Acknowledged</span>
              ) : (
                alert.requires_human_review && (
                  <span className="badge">Needs human review</span>
                )
              )}
            </div>
            {!alert.acknowledged && (
              <div>
                <button
                  type="button"
                  className="btn"
                  disabled={pendingId === alert.alert_id}
                  onClick={() => handleAck(alert.alert_id)}
                >
                  {pendingId === alert.alert_id ? 'Acknowledging...' : 'Acknowledge'}
                </button>
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
}
