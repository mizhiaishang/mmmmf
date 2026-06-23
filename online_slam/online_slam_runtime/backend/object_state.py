from __future__ import annotations

import copy
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .common import as_vec3, as_vec4, json_dumps, safe_float, safe_int


class OnlineObjectStateManager:
    """Maintain stable Object3D tracks from online per-frame observations.

    The frontend Object3D provider already gives an ``object3d_track_id`` when it
    can associate detections. This manager turns those frame observations into a
    tracking summary shaped like the offline ``object3d_tracking_summary.json``.
    """

    def __init__(
        self,
        *,
        output_path: Path,
        min_consecutive_frames: int = 2,
        stable_match_distance_m: float = 1.0,
    ) -> None:
        self.output_path = output_path.resolve()
        self.min_consecutive_frames = max(1, int(min_consecutive_frames))
        self.stable_match_distance_m = max(0.0, float(stable_match_distance_m))
        self.tracks: dict[str, dict[str, Any]] = {}
        self.raw_observation_count = 0
        self.processed_frames = 0

    def update(self, frame_index: int, payload: dict[str, Any], *, sample_index: int | None = None) -> None:
        self.processed_frames += 1
        sample_index = int(frame_index if sample_index is None else sample_index)
        detections = payload.get("detections") if isinstance(payload.get("detections"), list) else []
        for det_index, detection in enumerate(detections):
            if not isinstance(detection, dict):
                continue
            track_id = self._track_id_for_detection(detection)
            if not track_id:
                continue
            self.raw_observation_count += 1
            observation = self._observation_from_detection(
                frame_index=frame_index,
                sample_index=sample_index,
                det_index=det_index,
                detection=detection,
                payload=payload,
            )
            track = self.tracks.setdefault(track_id, self._new_track(track_id))
            track["observations"].append(observation)
            track["last_detection"] = copy.deepcopy(detection)

    def write_summary(self) -> dict[str, Any]:
        summary = self.snapshot_tracking_summary()
        return self.write_external_summary(summary)

    def write_external_summary(self, summary: dict[str, Any]) -> dict[str, Any]:
        summary = copy.deepcopy(summary if isinstance(summary, dict) else {})
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        summary["summary_path"] = str(self.output_path)
        self.output_path.write_text(json_dumps(summary, indent=2), encoding="utf-8")
        return summary

    def apply_disappearance_filter(
        self,
        *,
        payloads: list[tuple[int, dict[str, Any]]],
        tracking_summary: dict[str, Any],
        enabled: bool = True,
        max_observation_distance_m: float = 3.0,
        position_tolerance_m: float = 1.0,
        match_distance_m: float = 1.0,
        min_visible_misses: int = 2,
        fov_margin_deg: float = 8.0,
        hfov: float = 91.0,
        vfov: float = 65.0,
    ) -> dict[str, Any]:
        summary = copy.deepcopy(tracking_summary if isinstance(tracking_summary, dict) else {})
        stable_objects = summary.get("objects")
        if not isinstance(stable_objects, list):
            stable_objects = []
            summary["objects"] = stable_objects
        removed_objects = summary.get("removed_objects")
        if not isinstance(removed_objects, list):
            removed_objects = []
            summary["removed_objects"] = removed_objects
        postprocess = summary.setdefault("postprocess", {})
        postprocess["disappearance_filter_enabled"] = bool(enabled)
        postprocess["disappearance_max_observation_distance_m"] = float(max_observation_distance_m)
        postprocess["disappearance_position_tolerance_m"] = float(position_tolerance_m)
        postprocess["disappearance_match_distance_m"] = float(match_distance_m)
        postprocess["disappearance_min_visible_misses"] = max(1, int(min_visible_misses))
        postprocess["disappearance_fov_margin_deg"] = max(0.0, float(fov_margin_deg))
        postprocess["disappearance_visibility_model"] = "camera_view_fov_projection"
        postprocess["disappearance_camera_view_frame"] = "front_camera_optical"
        postprocess["disappearance_hfov_deg"] = float(hfov)
        postprocess["disappearance_vfov_deg"] = float(vfov)

        if not enabled or not stable_objects:
            postprocess["disappearance_removed_object_count"] = 0
            postprocess["disappearance_suspected_object_count"] = 0
            postprocess["removed_object_count"] = len(removed_objects)
            summary["object_count"] = len(stable_objects)
            return summary

        kept_objects = []
        disappearance_removed = []
        suspected_count = 0
        for stable_object in stable_objects:
            if not isinstance(stable_object, dict):
                continue
            decision = self._evaluate_disappearance(
                stable_object=stable_object,
                payloads=payloads,
                max_observation_distance_m=float(max_observation_distance_m),
                position_tolerance_m=float(position_tolerance_m),
                match_distance_m=float(match_distance_m),
                min_visible_misses=max(1, int(min_visible_misses)),
                fov_margin_deg=max(0.0, float(fov_margin_deg)),
                hfov=float(hfov),
                vfov=float(vfov),
            )
            if decision.get("removed"):
                removed = copy.deepcopy(stable_object)
                missed_frames = decision.get("missed_frames") if isinstance(decision, dict) else []
                removal_frame_index = None
                removal_timestamp = None
                if isinstance(missed_frames, list) and missed_frames:
                    last_miss = missed_frames[-1]
                    if isinstance(last_miss, dict):
                        removal_frame_index = last_miss.get("frame_index")
                        removal_timestamp = last_miss.get("timestamp")
                removed["removal_stage"] = "disappearance_filter"
                removed["removal_reason"] = "missing_after_revisit_visibility_check"
                removed["object3d_lifecycle_state"] = "removed_after_disappearance_filter"
                removed["object3d_removal_frame_index"] = safe_int(removal_frame_index)
                removed["object3d_removal_timestamp"] = removal_timestamp
                removed["object3d_removal_time_s"] = self._timestamp_to_seconds(removal_timestamp)
                removed["object3d_removal_reason"] = "missing_after_revisit_visibility_check"
                removed["disappearance_decision"] = decision
                disappearance_removed.append(removed)
            else:
                kept = copy.deepcopy(stable_object)
                kept["object3d_lifecycle_state"] = str(
                    decision.get("lifecycle_state") or kept.get("object3d_lifecycle_state") or "active"
                )
                kept["disappearance_decision"] = decision
                kept["object3d_last_confirmed_frame_index"] = decision.get("last_confirmed_frame_index")
                kept["object3d_last_confirmed_timestamp"] = decision.get("last_confirmed_timestamp")
                kept["object3d_last_confirmed_time_s"] = decision.get("last_confirmed_time_s")
                kept["object3d_disappearance_visibility_check_count"] = decision.get("visibility_opportunity_count")
                kept["object3d_disappearance_visible_miss_count"] = decision.get("visible_miss_count")
                kept["object3d_disappearance_consecutive_visible_miss_count"] = decision.get("consecutive_visible_miss_count")
                kept["object3d_disappearance_max_visible_miss_streak"] = decision.get("max_visible_miss_streak")
                kept["object3d_revisit_confirmed_count"] = decision.get("matched_revisit_count")
                if kept["object3d_lifecycle_state"] == "suspected_missing":
                    suspected_count += 1
                kept_objects.append(kept)

        removed_objects.extend(disappearance_removed)
        summary["objects"] = kept_objects
        summary["removed_objects"] = removed_objects
        summary["object_count"] = len(kept_objects)
        postprocess["disappearance_removed_object_count"] = len(disappearance_removed)
        postprocess["disappearance_suspected_object_count"] = int(suspected_count)
        postprocess["removed_object_count"] = len(removed_objects)
        return summary

    def snapshot_tracking_summary(self) -> dict[str, Any]:
        objects: list[dict[str, Any]] = []
        removed_objects: list[dict[str, Any]] = []
        after_consecutive_count = 0

        for track_id, track in sorted(self.tracks.items()):
            obj = self._summarize_track(track_id, track)
            if obj["longest_consecutive_frame_run"] >= self.min_consecutive_frames:
                after_consecutive_count += 1
                objects.append(obj)
            else:
                removed = dict(obj)
                removed["removal_stage"] = "consecutive_observation_filter"
                removed["removal_reason"] = "below_min_consecutive_frames"
                removed["object3d_lifecycle_state"] = "removed_below_min_consecutive_frames"
                removed_objects.append(removed)

        postprocess = {
            "min_consecutive_frames": self.min_consecutive_frames,
            "after_consecutive_object_count": after_consecutive_count,
            "overlap_filter_enabled": False,
            "overlap_removed_object_count": 0,
            "motion_filter_enabled": False,
            "motion_removed_object_count": 0,
            "disappearance_filter_enabled": False,
            "disappearance_removed_object_count": 0,
            "disappearance_suspected_object_count": 0,
            "removed_object_count": len(removed_objects),
        }
        return {
            "object_source": "online_object3d_state_manager",
            "processed_frames": int(self.processed_frames),
            "raw_object_count": int(self.raw_observation_count),
            "object_count": len(objects),
            "objects": objects,
            "removed_objects": removed_objects,
            "camera_positions": [],
            "postprocess": postprocess,
        }

    def filter_payload_for_nav_graph(self, payload: dict[str, Any], frame_index: int, tracking_summary: dict[str, Any]) -> dict[str, Any]:
        stable_objects = self._candidate_objects(tracking_summary, frame_index)
        stable_by_id = {
            str(obj.get("object_id")): obj
            for obj in stable_objects
            if isinstance(obj, dict) and obj.get("object_id")
        }
        next_payload = copy.deepcopy(payload)
        detections = payload.get("detections") if isinstance(payload.get("detections"), list) else []
        kept: list[dict[str, Any]] = []
        used: set[str] = set()
        for detection in detections:
            if not isinstance(detection, dict):
                continue
            stable_object, match_info = self._resolve_stable_object_for_detection(
                detection=detection,
                stable_by_id=stable_by_id,
                stable_objects=stable_objects,
                used_stable_object_ids=used,
            )
            if stable_object is None:
                continue
            stable_id = str(stable_object.get("object_id") or "")
            if stable_id:
                used.add(stable_id)
            kept.append(self._apply_stable_object_to_detection(detection, stable_object, match_info=match_info))
        next_payload["detections"] = kept
        next_payload["online_object_filter"] = {
            "source": "online_object3d_state_manager",
            "input_detection_count": len([item for item in detections if isinstance(item, dict)]),
            "kept_detection_count": len(kept),
            "stable_object_count": len(stable_objects),
        }
        return next_payload

    def nav_filter_summary(self, *, input_payloads: list[tuple[int, dict[str, Any]]], filtered_payloads: list[tuple[int, dict[str, Any]]], tracking_summary: dict[str, Any]) -> dict[str, Any]:
        input_count = sum(
            len(payload.get("detections") if isinstance(payload.get("detections"), list) else [])
            for _frame_index, payload in input_payloads
        )
        kept_count = sum(
            len(payload.get("detections") if isinstance(payload.get("detections"), list) else [])
            for _frame_index, payload in filtered_payloads
        )
        return {
            "enabled": True,
            "source": "online_object3d_state_manager",
            "stable_object_count": len(tracking_summary.get("objects") if isinstance(tracking_summary.get("objects"), list) else []),
            "input_detection_count": int(input_count),
            "kept_detection_count": int(kept_count),
            "removed_detection_count": max(0, int(input_count) - int(kept_count)),
        }

    def _new_track(self, track_id: str) -> dict[str, Any]:
        return {
            "track_id": track_id,
            "observations": [],
            "last_detection": {},
        }

    def _track_id_for_detection(self, detection: dict[str, Any]) -> str | None:
        explicit = str(detection.get("object3d_track_id") or "").strip()
        if explicit:
            return explicit
        class_name = str(detection.get("class_name") or "object").strip() or "object"
        center = as_vec3(detection.get("bbox_3d_center")) or as_vec3(detection.get("global_position"))
        if center is None:
            return None
        rounded = "_".join(str(int(round(v / max(0.01, self.stable_match_distance_m)))) for v in center[:3])
        return f"online:{class_name}:{rounded}"

    def _observation_from_detection(
        self,
        *,
        frame_index: int,
        sample_index: int,
        det_index: int,
        detection: dict[str, Any],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "frame_index": int(frame_index),
            "sample_index": int(sample_index),
            "det_index": int(det_index),
            "timestamp": str(payload.get("timestamp") or ""),
            "class_name": str(detection.get("class_name") or "object"),
            "confidence": safe_float(detection.get("confidence")),
            "global_position": as_vec3(detection.get("global_position")),
            "bbox_3d_center": as_vec3(detection.get("bbox_3d_center")) or as_vec3(detection.get("global_position")),
            "bbox_3d_extent": as_vec3(detection.get("bbox_3d_extent")),
            "bbox_3d_corners": copy.deepcopy(detection.get("bbox_3d_corners")) if isinstance(detection.get("bbox_3d_corners"), list) else [],
            "global_points_sample": copy.deepcopy(detection.get("global_points_sample")) if isinstance(detection.get("global_points_sample"), list) else [],
            "support_point_count": safe_int(detection.get("support_point_count"), 0),
            "mask_area": safe_int(detection.get("mask_area"), 0),
            "depth": safe_float(detection.get("depth")),
            "bbox": copy.deepcopy(detection.get("bbox")) if isinstance(detection.get("bbox"), dict) else {},
            "image_path": str(detection.get("test_img_file") or detection.get("image_path") or payload.get("image_path") or ""),
            "topology_key": str(payload.get("class_node") or ""),
            "estimation_metadata": copy.deepcopy(detection.get("estimation_metadata")) if isinstance(detection.get("estimation_metadata"), dict) else {},
        }

    def _summarize_track(self, track_id: str, track: dict[str, Any]) -> dict[str, Any]:
        observations = [obs for obs in track.get("observations", []) if isinstance(obs, dict)]
        class_votes = Counter(str(obs.get("class_name") or "object") for obs in observations)
        dominant_class = class_votes.most_common(1)[0][0] if class_votes else "object"
        frame_ids = sorted({int(obs["frame_index"]) for obs in observations if obs.get("frame_index") is not None})
        sample_ids = sorted({int(obs["sample_index"]) for obs in observations if obs.get("sample_index") is not None})
        timestamps = [str(obs.get("timestamp")) for obs in observations if obs.get("timestamp")]
        centers = [as_vec3(obs.get("bbox_3d_center")) for obs in observations]
        centers_np = [np.asarray(center, dtype=np.float64) for center in centers if center is not None]
        centroid = self._mean_vec(centers_np)
        extents = [as_vec3(obs.get("bbox_3d_extent")) for obs in observations]
        extents_np = [np.asarray(extent, dtype=np.float64) for extent in extents if extent is not None]
        extent = self._mean_vec(extents_np)
        latest = observations[-1] if observations else {}
        bbox_center = centroid or as_vec3(latest.get("bbox_3d_center")) or as_vec3(latest.get("global_position")) or [0.0, 0.0, 0.0]
        bbox_extent = extent or as_vec3(latest.get("bbox_3d_extent")) or [0.35, 0.35, 0.7]
        confidence_values = [safe_float(obs.get("confidence")) for obs in observations]
        confidence_values = [v for v in confidence_values if v is not None]
        support_values = [safe_int(obs.get("support_point_count")) for obs in observations]
        support_values = [v for v in support_values if v is not None]
        mask_values = [safe_int(obs.get("mask_area")) for obs in observations]
        mask_values = [v for v in mask_values if v is not None]
        depth_values = [safe_float(obs.get("depth")) for obs in observations]
        depth_values = [v for v in depth_values if v is not None]
        first_timestamp = timestamps[0] if timestamps else None
        last_timestamp = timestamps[-1] if timestamps else None
        return {
            "object_id": track_id,
            "object3d_track_id": track_id,
            "dominant_class_name": dominant_class,
            "class_name": dominant_class,
            "class_votes": dict(class_votes),
            "mean_confidence": self._mean(confidence_values),
            "observations_count": len(observations),
            "observation_count": len(observations),
            "object3d_observed_frame_count": len(frame_ids),
            "total_support_points": int(sum(support_values)) if support_values else 0,
            "mean_support_point_count": self._mean(support_values),
            "latest_support_point_count": safe_int(latest.get("support_point_count"), 0),
            "mean_mask_area": self._mean(mask_values),
            "latest_mask_area": safe_int(latest.get("mask_area"), 0),
            "mean_depth": self._mean(depth_values),
            "longest_consecutive_frame_run": self._longest_consecutive_run(sample_ids or frame_ids),
            "centroid": bbox_center,
            "bbox_3d_center": bbox_center,
            "bbox_3d_extent": bbox_extent,
            "bbox_3d_corners": self._bbox_corners(bbox_center, bbox_extent),
            "global_points_sample": copy.deepcopy(latest.get("global_points_sample")) if isinstance(latest.get("global_points_sample"), list) else [],
            "frame_ids": frame_ids,
            "object3d_first_seen_frame_index": frame_ids[0] if frame_ids else None,
            "object3d_last_seen_frame_index": frame_ids[-1] if frame_ids else None,
            "object3d_sample_frame_ids": sample_ids,
            "object3d_observed_frame_span": (sample_ids[-1] - sample_ids[0] + 1) if sample_ids else ((frame_ids[-1] - frame_ids[0] + 1) if frame_ids else 0),
            "object3d_missing_frame_count": max(0, ((sample_ids[-1] - sample_ids[0] + 1) - len(sample_ids))) if sample_ids else (max(0, ((frame_ids[-1] - frame_ids[0] + 1) - len(frame_ids))) if frame_ids else 0),
            "object3d_observation_rate": (len(sample_ids) / (sample_ids[-1] - sample_ids[0] + 1)) if sample_ids else ((len(frame_ids) / (frame_ids[-1] - frame_ids[0] + 1)) if frame_ids else None),
            "object3d_first_seen_timestamp": first_timestamp,
            "object3d_last_seen_timestamp": last_timestamp,
            "object3d_first_seen_time_s": self._timestamp_to_seconds(first_timestamp),
            "object3d_last_seen_time_s": self._timestamp_to_seconds(last_timestamp),
            "object3d_observed_duration_s": self._duration_seconds(first_timestamp, last_timestamp),
            "object3d_lifecycle_state": "active",
            "motion_state": "static",
            "motion_reason": "online_track_assumed_static_after_stability_filter",
            "motion_metrics": {},
            "global_position_method": str(latest.get("estimation_metadata", {}).get("global_position_method") or latest.get("global_position_method") or "online_object3d_state_manager"),
            "sample_image_path": str(latest.get("image_path") or ""),
            "estimation_metadata": copy.deepcopy(latest.get("estimation_metadata")) if isinstance(latest.get("estimation_metadata"), dict) else {},
        }

    @staticmethod
    def _mean(values: list[float | int]) -> float | None:
        finite = [float(v) for v in values if math.isfinite(float(v))]
        if not finite:
            return None
        return float(sum(finite) / len(finite))

    @staticmethod
    def _mean_vec(values: list[np.ndarray]) -> list[float] | None:
        if not values:
            return None
        stack = np.stack(values, axis=0)
        if not np.isfinite(stack).all():
            return None
        return [float(v) for v in np.mean(stack, axis=0).tolist()]

    @staticmethod
    def _longest_consecutive_run(frame_ids: list[int]) -> int:
        if not frame_ids:
            return 0
        best = 1
        current = 1
        for prev, nxt in zip(frame_ids, frame_ids[1:]):
            if int(nxt) == int(prev) + 1:
                current += 1
            else:
                best = max(best, current)
                current = 1
        return max(best, current)

    @staticmethod
    def _bbox_corners(center: list[float], extent: list[float]) -> list[list[float]]:
        cx, cy, cz = [float(item) for item in center[:3]]
        ex, ey, ez = [float(item) * 0.5 for item in extent[:3]]
        corners = []
        for dx in (-ex, ex):
            for dy in (-ey, ey):
                for dz in (-ez, ez):
                    corners.append([cx + dx, cy + dy, cz + dz])
        return corners

    @staticmethod
    def _timestamp_to_seconds(timestamp: object) -> float | None:
        try:
            value = float(str(timestamp))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(value):
            return None
        return value / 1e9 if value > 1e12 else value

    def _duration_seconds(self, first_timestamp: object, last_timestamp: object) -> float | None:
        first = self._timestamp_to_seconds(first_timestamp)
        last = self._timestamp_to_seconds(last_timestamp)
        if first is None or last is None:
            return None
        return max(0.0, float(last - first))

    @staticmethod
    def _candidate_objects(tracking_summary: dict[str, Any], frame_index: int) -> list[dict[str, Any]]:
        objects = tracking_summary.get("objects") if isinstance(tracking_summary.get("objects"), list) else []
        candidates = []
        for obj in objects:
            if not isinstance(obj, dict):
                continue
            first = safe_int(obj.get("object3d_first_seen_frame_index"))
            last = safe_int(obj.get("object3d_last_seen_frame_index"))
            if first is not None and frame_index < first:
                continue
            removal = safe_int(obj.get("object3d_removal_frame_index"))
            if removal is not None and frame_index >= removal:
                continue
            candidates.append(obj)
        return candidates

    def _evaluate_disappearance(
        self,
        *,
        stable_object: dict[str, Any],
        payloads: list[tuple[int, dict[str, Any]]],
        max_observation_distance_m: float,
        position_tolerance_m: float,
        match_distance_m: float,
        min_visible_misses: int,
        fov_margin_deg: float,
        hfov: float,
        vfov: float,
    ) -> dict[str, Any]:
        object_center = as_vec3(stable_object.get("bbox_3d_center")) or as_vec3(stable_object.get("centroid"))
        if object_center is None:
            return {"removed": False, "reason": "missing_object_center"}
        last_seen = safe_int(stable_object.get("object3d_last_seen_frame_index"))
        if last_seen is None:
            frame_ids = [safe_int(item) for item in stable_object.get("frame_ids", []) if safe_int(item) is not None]
            last_seen = max(frame_ids) if frame_ids else None
        if last_seen is None:
            return {"removed": False, "lifecycle_state": "active", "reason": "missing_last_seen_frame_index"}

        observation_positions = self._collect_observation_positions(stable_object, payloads)
        visible_misses: list[dict[str, Any]] = []
        visibility_opportunity_count = 0
        matched_revisit_count = 0
        total_visible_miss_count = 0
        consecutive_visible_miss_count = 0
        max_visible_miss_streak = 0
        last_confirmed_frame_index = int(last_seen)
        last_confirmed_timestamp = stable_object.get("object3d_last_seen_timestamp")
        last_confirmed_time_s = stable_object.get("object3d_last_seen_time_s")

        for frame_idx, payload in payloads:
            if int(frame_idx) <= int(last_seen):
                continue
            visibility = self._visibility_opportunity(
                payload=payload,
                object_center=object_center,
                observation_positions=observation_positions,
                max_observation_distance_m=max_observation_distance_m,
                position_tolerance_m=position_tolerance_m,
                fov_margin_deg=fov_margin_deg,
                hfov=hfov,
                vfov=vfov,
            )
            if not visibility.get("eligible"):
                continue
            visibility_opportunity_count += 1
            match = self._find_matching_detection(payload, stable_object, object_center, match_distance_m)
            if match is not None:
                matched_revisit_count += 1
                consecutive_visible_miss_count = 0
                last_confirmed_frame_index = int(frame_idx)
                last_confirmed_timestamp = payload.get("timestamp")
                last_confirmed_time_s = self._timestamp_to_seconds(last_confirmed_timestamp)
                camera_position = as_vec3(payload.get("position"))
                if camera_position is not None:
                    observation_positions.append(np.asarray(camera_position, dtype=np.float64))
                continue
            total_visible_miss_count += 1
            consecutive_visible_miss_count += 1
            max_visible_miss_streak = max(max_visible_miss_streak, consecutive_visible_miss_count)
            visible_misses.append(
                {
                    "frame_index": int(frame_idx),
                    "timestamp": payload.get("timestamp"),
                    "camera_distance_m": visibility.get("camera_distance_m"),
                    "horizontal_angle_deg": visibility.get("horizontal_angle_deg"),
                    "vertical_angle_deg": visibility.get("vertical_angle_deg"),
                    "revisit_distance_m": visibility.get("revisit_distance_m"),
                    "visible_miss_streak": int(consecutive_visible_miss_count),
                }
            )
            if consecutive_visible_miss_count >= min_visible_misses:
                return {
                    "removed": True,
                    "lifecycle_state": "removed_after_disappearance_filter",
                    "reason": "missing_after_revisit_visibility_check",
                    "last_seen_frame_index": int(last_seen),
                    "last_seen_timestamp": stable_object.get("object3d_last_seen_timestamp"),
                    "last_confirmed_frame_index": last_confirmed_frame_index,
                    "last_confirmed_timestamp": last_confirmed_timestamp,
                    "last_confirmed_time_s": last_confirmed_time_s,
                    "visibility_opportunity_count": visibility_opportunity_count,
                    "visible_miss_count": total_visible_miss_count,
                    "consecutive_visible_miss_count": consecutive_visible_miss_count,
                    "max_visible_miss_streak": max_visible_miss_streak,
                    "matched_revisit_count": matched_revisit_count,
                    "missed_frames": visible_misses,
                }

        lifecycle_state = "suspected_missing" if consecutive_visible_miss_count > 0 else "active"
        reason = "recent_visible_revisit_misses_below_threshold" if consecutive_visible_miss_count > 0 else "no_later_visibility_opportunity_or_no_miss"
        if matched_revisit_count > 0 and consecutive_visible_miss_count == 0:
            reason = "reconfirmed_during_revisit_checks"
        return {
            "removed": False,
            "lifecycle_state": lifecycle_state,
            "reason": reason,
            "last_seen_frame_index": int(last_seen),
            "last_seen_timestamp": stable_object.get("object3d_last_seen_timestamp"),
            "last_confirmed_frame_index": last_confirmed_frame_index,
            "last_confirmed_timestamp": last_confirmed_timestamp,
            "last_confirmed_time_s": last_confirmed_time_s,
            "visibility_opportunity_count": visibility_opportunity_count,
            "visible_miss_count": total_visible_miss_count,
            "consecutive_visible_miss_count": consecutive_visible_miss_count,
            "max_visible_miss_streak": max_visible_miss_streak,
            "matched_revisit_count": matched_revisit_count,
            "missed_frames": visible_misses,
        }

    @staticmethod
    def _collect_observation_positions(stable_object: dict[str, Any], payloads: list[tuple[int, dict[str, Any]]]) -> list[np.ndarray]:
        frame_ids = {safe_int(item) for item in stable_object.get("frame_ids", []) if safe_int(item) is not None}
        first = safe_int(stable_object.get("object3d_first_seen_frame_index"))
        last = safe_int(stable_object.get("object3d_last_seen_frame_index"))
        if first is not None:
            frame_ids.add(first)
        if last is not None:
            frame_ids.add(last)
        positions = []
        for frame_idx, payload in payloads:
            if frame_ids and int(frame_idx) not in frame_ids:
                continue
            position = as_vec3(payload.get("position"))
            if position is not None:
                positions.append(np.asarray(position, dtype=np.float64))
        return positions

    @staticmethod
    def _visibility_opportunity(
        *,
        payload: dict[str, Any],
        object_center: list[float],
        observation_positions: list[np.ndarray],
        max_observation_distance_m: float,
        position_tolerance_m: float,
        fov_margin_deg: float,
        hfov: float,
        vfov: float,
    ) -> dict[str, Any]:
        camera_view = payload.get("camera_view") if isinstance(payload.get("camera_view"), dict) else {}
        camera_position = as_vec3(camera_view.get("position")) or as_vec3(payload.get("position"))
        camera_rotation = as_vec4(camera_view.get("rotation_wxyz")) or as_vec4(payload.get("rotation"))
        if camera_position is None or camera_rotation is None:
            return {"eligible": False, "reason": "missing_camera_pose"}

        pose = OnlineObjectStateManager._camera_pose_matrix(camera_position, camera_rotation)
        if pose is None:
            return {"eligible": False, "reason": "invalid_camera_pose"}
        object_h = np.ones((4,), dtype=np.float64)
        object_h[:3] = np.asarray(object_center, dtype=np.float64).reshape(3)
        local_point = np.linalg.inv(pose) @ object_h
        forward_depth = float(local_point[2])
        if forward_depth <= 0.15:
            return {"eligible": False, "reason": "behind_camera"}
        if forward_depth > max_observation_distance_m:
            return {
                "eligible": False,
                "reason": "outside_object3d_depth_gate",
                "forward_depth_m": forward_depth,
            }

        camera_distance_m = float(np.linalg.norm(local_point[:3]))
        if camera_distance_m > max_observation_distance_m:
            return {"eligible": False, "reason": "too_far", "camera_distance_m": camera_distance_m}

        horizontal_angle_deg = abs(float(np.degrees(np.arctan2(local_point[0], forward_depth))))
        vertical_angle_deg = abs(float(np.degrees(np.arctan2(local_point[1], forward_depth))))
        view_hfov = safe_float(camera_view.get("hfov_deg"), hfov) if isinstance(camera_view, dict) else float(hfov)
        view_vfov = safe_float(camera_view.get("vfov_deg"), vfov) if isinstance(camera_view, dict) else float(vfov)
        horizontal_limit = max(5.0, float(view_hfov if view_hfov is not None else hfov) * 0.5 - fov_margin_deg)
        vertical_limit = max(5.0, float(view_vfov if view_vfov is not None else vfov) * 0.5 - fov_margin_deg)
        if horizontal_angle_deg > horizontal_limit or vertical_angle_deg > vertical_limit:
            return {"eligible": False, "reason": "outside_safe_fov"}

        revisit_distance_m = None
        if observation_positions:
            revisit_distance_m = min(
                float(np.linalg.norm(np.asarray(camera_position, dtype=np.float64) - observed_position))
                for observed_position in observation_positions
            )
            if revisit_distance_m > position_tolerance_m:
                return {"eligible": False, "reason": "not_close_to_previous_observation_pose"}
        return {
            "eligible": True,
            "camera_distance_m": camera_distance_m,
            "forward_depth_m": forward_depth,
            "horizontal_angle_deg": horizontal_angle_deg,
            "vertical_angle_deg": vertical_angle_deg,
            "revisit_distance_m": revisit_distance_m,
        }

    @staticmethod
    def _camera_pose_matrix(position: list[float], rotation_wxyz: list[float]) -> np.ndarray | None:
        camera_position = as_vec3(position)
        camera_rotation = as_vec4(rotation_wxyz)
        if camera_position is None or camera_rotation is None:
            return None
        rotation_matrix = OnlineObjectStateManager._rotation_matrix_from_quat_wxyz(camera_rotation)
        if rotation_matrix is None:
            return None
        optical_to_world_axes = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        pose = np.eye(4, dtype=np.float64)
        pose[:3, :3] = rotation_matrix @ optical_to_world_axes
        pose[:3, 3] = np.asarray(camera_position, dtype=np.float64)
        return pose

    @staticmethod
    def _rotation_matrix_from_quat_wxyz(rotation_wxyz: list[float]) -> np.ndarray | None:
        try:
            w, x, y, z = [float(item) for item in rotation_wxyz[:4]]
        except (TypeError, ValueError):
            return None
        norm = math.sqrt(w * w + x * x + y * y + z * z)
        if norm <= 1e-12 or not math.isfinite(norm):
            return None
        w, x, y, z = w / norm, x / norm, y / norm, z / norm
        return np.array(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )

    def _find_matching_detection(
        self,
        payload: dict[str, Any],
        stable_object: dict[str, Any],
        object_center: list[float],
        match_distance_m: float,
    ) -> dict[str, Any] | None:
        detections = payload.get("detections") if isinstance(payload.get("detections"), list) else []
        object_id = str(stable_object.get("object_id") or "")
        class_name = str(stable_object.get("dominant_class_name") or stable_object.get("class_name") or "").strip().lower()
        best: dict[str, Any] | None = None
        for detection in detections:
            if not isinstance(detection, dict):
                continue
            detection_track = str(detection.get("object3d_track_id") or "")
            if object_id and detection_track == object_id:
                return {"detection": detection, "match_mode": "track_id", "distance_m": 0.0}
            detection_class = str(detection.get("class_name") or "").strip().lower()
            if class_name and detection_class and class_name != detection_class:
                continue
            center = as_vec3(detection.get("bbox_3d_center")) or as_vec3(detection.get("global_position"))
            if center is None:
                continue
            distance = float(np.linalg.norm(np.asarray(center) - np.asarray(object_center)))
            if distance <= match_distance_m and (best is None or distance < float(best["distance_m"])):
                best = {"detection": detection, "match_mode": "class_spatial", "distance_m": distance}
        return best

    def _resolve_stable_object_for_detection(
        self,
        *,
        detection: dict[str, Any],
        stable_by_id: dict[str, dict[str, Any]],
        stable_objects: list[dict[str, Any]],
        used_stable_object_ids: set[str],
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        track_id = str(detection.get("object3d_track_id") or "")
        stable_object = stable_by_id.get(track_id)
        if stable_object is not None:
            stable_id = str(stable_object.get("object_id") or "")
            if stable_id and stable_id not in used_stable_object_ids:
                return stable_object, {"match_mode": "track_id", "match_distance_m": 0.0, "original_track_id": track_id or None}

        detection_center = as_vec3(detection.get("bbox_3d_center")) or as_vec3(detection.get("global_position"))
        if detection_center is None:
            return None, None
        detection_class = str(detection.get("class_name") or "").strip().lower()
        best: dict[str, Any] | None = None
        for candidate in stable_objects:
            candidate_id = str(candidate.get("object_id") or "")
            if candidate_id in used_stable_object_ids:
                continue
            candidate_class = str(candidate.get("dominant_class_name") or candidate.get("class_name") or "").strip().lower()
            if detection_class and candidate_class and detection_class != candidate_class:
                continue
            candidate_center = as_vec3(candidate.get("bbox_3d_center")) or as_vec3(candidate.get("centroid"))
            if candidate_center is None:
                continue
            distance = float(np.linalg.norm(np.asarray(detection_center) - np.asarray(candidate_center)))
            if distance > self.stable_match_distance_m:
                continue
            if best is None or distance < float(best["distance"]):
                best = {"object": candidate, "distance": distance, "original_track_id": track_id or None}
        if best is None:
            return None, None
        return best["object"], {
            "match_mode": "class_spatial",
            "match_distance_m": float(best["distance"]),
            "original_track_id": best.get("original_track_id"),
        }

    @staticmethod
    def _apply_stable_object_to_detection(
        detection: dict[str, Any],
        stable_object: dict[str, Any],
        *,
        match_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        updated = copy.deepcopy(detection)
        centroid = as_vec3(stable_object.get("centroid")) or as_vec3(stable_object.get("bbox_3d_center"))
        if centroid is not None:
            updated["global_position"] = centroid
        if stable_object.get("dominant_class_name") or stable_object.get("class_name"):
            updated["class_name"] = str(stable_object.get("dominant_class_name") or stable_object.get("class_name"))
        updated["object3d_track_id"] = stable_object.get("object_id")
        updated["global_position_method"] = "online_filtered_object3d_tracking_object"
        for key in (
            "bbox_3d_center",
            "bbox_3d_extent",
            "bbox_3d_corners",
            "global_points_sample",
            "motion_state",
            "motion_reason",
            "motion_metrics",
            "object3d_first_seen_frame_index",
            "object3d_last_seen_frame_index",
            "object3d_observed_frame_count",
            "object3d_observed_frame_span",
            "object3d_missing_frame_count",
            "object3d_observation_rate",
            "object3d_first_seen_timestamp",
            "object3d_last_seen_timestamp",
            "object3d_first_seen_time_s",
            "object3d_last_seen_time_s",
            "object3d_observed_duration_s",
            "object3d_lifecycle_state",
        ):
            if stable_object.get(key) is not None:
                updated[key] = stable_object.get(key)
        updated["support_point_count"] = stable_object.get("total_support_points", updated.get("support_point_count"))
        metadata = updated.get("estimation_metadata") if isinstance(updated.get("estimation_metadata"), dict) else {}
        updated["estimation_metadata"] = {
            **metadata,
            "nav_graph_source": "online_filtered_object3d_tracking_object",
            "stable_object_id": stable_object.get("object_id"),
            "stable_observations_count": stable_object.get("observations_count"),
            "longest_consecutive_frame_run": stable_object.get("longest_consecutive_frame_run"),
            "stable_match_mode": match_info.get("match_mode") if isinstance(match_info, dict) else None,
            "stable_match_distance_m": match_info.get("match_distance_m") if isinstance(match_info, dict) else None,
            "stable_match_original_track_id": match_info.get("original_track_id") if isinstance(match_info, dict) else None,
        }
        return updated
