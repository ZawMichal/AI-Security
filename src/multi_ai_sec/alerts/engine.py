"""Stateful zone-entry and allowlist/watchlist alert engine with cooldowns."""

from __future__ import annotations

import threading
import uuid

from multi_ai_sec.alerts.geometry import point_in_polygon, track_anchor
from multi_ai_sec.core.schemas import AlertEvent, PolicyRule, Track, Zone


class AlertEngine:
    """Evaluates normalized polygon zone-entry and global/per-camera watchlist/allowlist rules."""

    def __init__(
        self,
        zones: list[Zone] | None = None,
        cooldown_s: float = 30.0,
        policies: list[PolicyRule] | None = None,
    ) -> None:
        self._cooldown_s = cooldown_s
        self._lock = threading.Lock()
        self._zones_by_cam: dict[str, list[Zone]] = {}
        self._policies: list[PolicyRule] = list(policies or [])
        self._inside: set[tuple[str, str, int]] = set()
        self._last_alert_s: dict[tuple[str, int], float] = {}

        for zone in zones or []:
            self._zones_by_cam.setdefault(zone.camera_id, []).append(zone)

    def set_zones(self, camera_id: str, zones: list[Zone]) -> None:
        """Replace all zones for camera_id and prune presence state for removed zones."""
        with self._lock:
            self._zones_by_cam[camera_id] = list(zones)
            active_zone_ids = {z.zone_id for z in zones}
            self._inside = {
                key
                for key in self._inside
                if key[0] != camera_id or key[1] in active_zone_ids
            }

    def set_policies(self, policies: list[PolicyRule]) -> None:
        """Replace active global and per-camera allowlist/watchlist policy rules."""
        with self._lock:
            self._policies = list(policies)

    def zones_for(self, camera_id: str) -> list[Zone]:
        """Return zones configured for camera_id."""
        with self._lock:
            return list(self._zones_by_cam.get(camera_id, []))

    def all_zones(self) -> list[Zone]:
        """Return all zones across all cameras."""
        with self._lock:
            result: list[Zone] = []
            for cam_zones in self._zones_by_cam.values():
                result.extend(cam_zones)
            return result

    def _effective_rules(self, camera_id: str) -> dict[tuple[str, str], PolicyRule]:
        """Merge global and camera-specific policies (camera scope overrides global)."""
        merged: dict[tuple[str, str], PolicyRule] = {}
        for rule in self._policies:
            if not rule.enabled:
                continue
            if rule.scope == "global":
                merged[(rule.entity_type, rule.entity_id)] = rule
        for rule in self._policies:
            if not rule.enabled:
                continue
            if rule.scope == camera_id:
                merged[(rule.entity_type, rule.entity_id)] = rule
        return merged

    def process(self, camera_id: str, tracks: list[Track], now_s: float) -> list[AlertEvent]:
        """Evaluate zone entries and allowlist/watchlist rules for tracks on camera_id."""
        emitted: list[AlertEvent] = []
        with self._lock:
            zones = self._zones_by_cam.get(camera_id, [])
            rules = self._effective_rules(camera_id)
            prev_inside = {key for key in self._inside if key[0] == camera_id}
            other_inside = {key for key in self._inside if key[0] != camera_id}
            next_inside: set[tuple[str, str, int]] = set()

            def is_allowlisted(track: Track) -> bool:
                obj_rule = rules.get(("object", track.class_name))
                if obj_rule is not None and obj_rule.list_type == "allowlist":
                    return True
                if (
                    track.identity is not None
                    and track.identity.status == "matched"
                    and track.identity.matched_person_id
                ):
                    p_rule = rules.get(("person", track.identity.matched_person_id))
                    if p_rule is not None and p_rule.list_type == "allowlist":
                        return True
                return False

            # 1. Watchlist object & person rules (global or camera-specific)
            for track in tracks:
                obj_rule = rules.get(("object", track.class_name))
                if obj_rule is not None and obj_rule.list_type == "watchlist":
                    cd_key = (f"policy:{obj_rule.rule_id}", track.track_id)
                    last_ts = self._last_alert_s.get(cd_key)
                    if last_ts is None or (now_s - last_ts) >= self._cooldown_s:
                        self._last_alert_s[cd_key] = now_s
                        scope_lbl = "global" if obj_rule.scope == "global" else camera_id
                        emitted.append(
                            AlertEvent(
                                alert_id=uuid.uuid4().hex,
                                camera_id=camera_id,
                                zone_id=None,
                                track_id=track.track_id,
                                severity=obj_rule.severity,
                                rule_name="watchlist_object",
                                message=(
                                    f"Watchlisted object '{track.class_name}' #{track.track_id} "
                                    f"detected ({scope_lbl} rule)"
                                ),
                                requires_human_review=True,
                                metadata={
                                    "class_name": track.class_name,
                                    "confidence": track.confidence,
                                    "rule_id": obj_rule.rule_id,
                                    "scope": obj_rule.scope,
                                },
                            )
                        )

                if (
                    track.identity is not None
                    and track.identity.status == "matched"
                    and track.identity.matched_person_id
                ):
                    p_rule = rules.get(("person", track.identity.matched_person_id))
                    if p_rule is not None and p_rule.list_type == "watchlist":
                        cd_key = (f"policy:{p_rule.rule_id}", track.track_id)
                        last_ts = self._last_alert_s.get(cd_key)
                        if last_ts is None or (now_s - last_ts) >= self._cooldown_s:
                            self._last_alert_s[cd_key] = now_s
                            scope_lbl = "global" if p_rule.scope == "global" else camera_id
                            emitted.append(
                                AlertEvent(
                                    alert_id=uuid.uuid4().hex,
                                    camera_id=camera_id,
                                    zone_id=None,
                                    track_id=track.track_id,
                                    severity=p_rule.severity,
                                    rule_name="watchlist_person",
                                    message=(
                                        f"Watchlisted person '{track.identity.display_name}' "
                                        f"#{track.track_id} detected ({scope_lbl} rule)"
                                    ),
                                    requires_human_review=True,
                                    metadata={
                                        "person_id": track.identity.matched_person_id,
                                        "display_name": track.identity.display_name,
                                        "rule_id": p_rule.rule_id,
                                        "scope": p_rule.scope,
                                    },
                                )
                            )

            # 2. Polygon zone entry rules (allowlisted entities suppressed)
            for zone in zones:
                if not zone.enabled:
                    continue
                target_set = set(zone.target_classes)
                for track in tracks:
                    if target_set and track.class_name not in target_set:
                        continue
                    if is_allowlisted(track):
                        continue
                    ax, ay = track_anchor(track.bbox)
                    if not point_in_polygon(ax, ay, zone.polygon):
                        continue

                    presence_key = (camera_id, zone.zone_id, track.track_id)
                    next_inside.add(presence_key)

                    if presence_key not in prev_inside:
                        cd_key = (zone.zone_id, track.track_id)
                        last_ts = self._last_alert_s.get(cd_key)
                        if last_ts is None or (now_s - last_ts) >= self._cooldown_s:
                            self._last_alert_s[cd_key] = now_s
                            emitted.append(
                                AlertEvent(
                                    alert_id=uuid.uuid4().hex,
                                    camera_id=camera_id,
                                    zone_id=zone.zone_id,
                                    track_id=track.track_id,
                                    severity=zone.severity,
                                    rule_name="zone_entry",
                                    message=(
                                        f"{track.class_name} #{track.track_id} "
                                        f"entered zone '{zone.name}'"
                                    ),
                                    requires_human_review=True,
                                    metadata={
                                        "class_name": track.class_name,
                                        "confidence": track.confidence,
                                        "bbox": track.bbox.model_dump(),
                                        "anchor": [ax, ay],
                                    },
                                )
                            )

            self._inside = other_inside | next_inside
        return emitted
