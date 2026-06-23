from __future__ import annotations

from typing import Any

import numpy as np

from .common import angle_delta_deg, as_vec3, as_vec4, yaw_deg_from_quat_wxyz


class OnlineWaypointSampler:
    """Stateful online waypoint sampling aligned with the offline policy."""

    def __init__(
        self,
        *,
        min_distance_m: float = 0.8,
        min_yaw_deg: float = 25.0,
        keep_topology_change: bool = True,
    ) -> None:
        self.min_distance_m = max(0.0, float(min_distance_m))
        self.min_yaw_deg = max(0.0, float(min_yaw_deg))
        self.keep_topology_change = bool(keep_topology_change)
        self.last_kept_payload: dict[str, Any] | None = None
        self.last_kept_position: list[float] | None = None
        self.last_kept_yaw: float | None = None
        self.last_kept_topology: str | None = None
        self.reasons_count: dict[str, int] = {}
        self.kept_frame_indices: list[int] = []

    def should_keep(self, payload: dict[str, Any], sequence_index: int) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        position = as_vec3(payload.get("position"))
        yaw = yaw_deg_from_quat_wxyz(as_vec4(payload.get("rotation")))
        topology = str(payload.get("class_node") or "")

        if self.last_kept_payload is None:
            reasons.append("first")
        if position is None:
            reasons.append("missing_position")
        elif self.last_kept_position is not None:
            distance = float(np.linalg.norm(np.asarray(position) - np.asarray(self.last_kept_position)))
            if distance >= self.min_distance_m:
                reasons.append("distance")
        if yaw is not None and self.last_kept_yaw is not None:
            if angle_delta_deg(yaw, self.last_kept_yaw) >= self.min_yaw_deg:
                reasons.append("yaw")
        if self.keep_topology_change and topology and self.last_kept_topology and topology != self.last_kept_topology:
            reasons.append("topology_change")

        if not reasons and sequence_index == 0:
            reasons.append("first_index")
        return bool(reasons), sorted(set(reasons))

    def mark_kept(self, payload: dict[str, Any], sequence_index: int, reasons: list[str]) -> None:
        self.last_kept_payload = payload
        self.last_kept_position = as_vec3(payload.get("position"))
        self.last_kept_yaw = yaw_deg_from_quat_wxyz(as_vec4(payload.get("rotation")))
        self.last_kept_topology = str(payload.get("class_node") or "")
        self.kept_frame_indices.append(int(sequence_index))
        for reason in set(reasons):
            self.reasons_count[reason] = int(self.reasons_count.get(reason, 0)) + 1

    def summary(self, *, input_frames: int, kept_waypoints: int) -> dict[str, Any]:
        return {
            "enabled": True,
            "input_frames": int(input_frames),
            "kept_waypoints": int(kept_waypoints),
            "removed_waypoints": max(0, int(input_frames) - int(kept_waypoints)),
            "min_distance_m": self.min_distance_m,
            "min_yaw_deg": self.min_yaw_deg,
            "keep_topology_change": self.keep_topology_change,
            "reasons_count": dict(sorted(self.reasons_count.items())),
            "kept_frame_indices": list(self.kept_frame_indices),
        }

