import { useState } from 'react';
import type {
  CameraHealthSummary,
  CameraInfo,
  FrameMessage,
  LayerVisibility,
  Point2D,
  RuntimeSettings,
  SelectedTrackRef,
  Zone,
} from '../api/types';
import { CameraTile } from './CameraTile';
import { ZoneEditor } from './ZoneEditor';

interface FocusedCameraProps {
  camera: CameraInfo;
  frame?: FrameMessage;
  lastFrameAt?: number;
  lastActivityAt?: number;
  health?: CameraHealthSummary;
  zones: Zone[];
  visibility: LayerVisibility;
  settings: RuntimeSettings;
  selectedTrack: SelectedTrackRef | null;
  onSelectTrack: (ref: SelectedTrackRef | null) => void;
  onBack: () => void;
  onToggleRun: () => void;
  onRemove: () => void;
  onZonesUpdated: (zones: Zone[]) => void;
}

export function FocusedCamera({
  camera,
  frame,
  lastFrameAt,
  lastActivityAt,
  health,
  zones,
  visibility,
  settings,
  selectedTrack,
  onSelectTrack,
  onBack,
  onToggleRun,
  onRemove,
  onZonesUpdated,
}: FocusedCameraProps) {
  const [drawingMode, setDrawingMode] = useState(false);
  const [draftPolygon, setDraftPolygon] = useState<Point2D[]>([]);

  return (
    <div>
      <CameraTile
        camera={camera}
        frame={frame}
        lastFrameAt={lastFrameAt}
        lastActivityAt={lastActivityAt}
        health={health}
        zones={zones}
        visibility={visibility}
        settings={settings}
        selectedTrack={selectedTrack}
        focused
        drawingMode={drawingMode}
        draftPolygon={draftPolygon}
        onSelectTrack={onSelectTrack}
        onAddDraftPoint={(pt) => setDraftPolygon((prev) => [...prev, pt])}
        onToggleFocus={onBack}
        onToggleRun={onToggleRun}
        onRemove={onRemove}
      />
      <ZoneEditor
        cameraId={camera.camera_id}
        zones={zones}
        drawingMode={drawingMode}
        draftPolygon={draftPolygon}
        onStartDraw={() => {
          setDraftPolygon([]);
          setDrawingMode(true);
        }}
        onCancelDraw={() => {
          setDraftPolygon([]);
          setDrawingMode(false);
        }}
        onZonesUpdated={onZonesUpdated}
      />
    </div>
  );
}
