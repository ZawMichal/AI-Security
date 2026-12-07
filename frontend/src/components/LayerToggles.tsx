import type { LayerVisibility } from '../api/types';

interface LayerTogglesProps {
  visibility: LayerVisibility;
  onChange: (next: LayerVisibility) => void;
}

export function LayerToggles({ visibility, onChange }: LayerTogglesProps) {
  const toggleFlag = (key: 'boxes' | 'labels' | 'trackIds' | 'zones') => {
    onChange({ ...visibility, [key]: !visibility[key] });
  };

  return (
    <div className="toggles-bar">
      <label className="toggle-label">
        <input type="checkbox" checked={visibility.boxes} onChange={() => toggleFlag('boxes')} />
        Boxes
      </label>
      <label className="toggle-label">
        <input type="checkbox" checked={visibility.labels} onChange={() => toggleFlag('labels')} />
        Labels
      </label>
      <label className="toggle-label">
        <input
          type="checkbox"
          checked={visibility.trackIds}
          onChange={() => toggleFlag('trackIds')}
        />
        Track IDs
      </label>
      <label className="toggle-label">
        <input type="checkbox" checked={visibility.zones} onChange={() => toggleFlag('zones')} />
        Zones
      </label>
    </div>
  );
}
