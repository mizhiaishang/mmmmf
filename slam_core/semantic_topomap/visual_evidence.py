from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np


VISUAL_SCHEMA_VERSION = "semantic_topomap_visual_evidence_v1"


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def safe_float(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def safe_int(value: object) -> int | None:
    number = safe_float(value)
    if number is None:
        return None
    return int(round(number))


def as_vec3(value: object) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    result = [safe_float(value[0]), safe_float(value[1]), safe_float(value[2])]
    if any(item is None for item in result):
        return None
    return [float(result[0]), float(result[1]), float(result[2])]  # type: ignore[arg-type]


def as_vec4(value: object) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    result = [safe_float(value[0]), safe_float(value[1]), safe_float(value[2]), safe_float(value[3])]
    if any(item is None for item in result):
        return None
    return [float(result[0]), float(result[1]), float(result[2]), float(result[3])]  # type: ignore[arg-type]


def unique_ordered(values: list[object]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = normalize_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def sanitize_id(value: object) -> str:
    text = normalize_text(value)
    if not text:
        return "unknown"
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("_") or "unknown"


def topology_id_from_key(value: object) -> str | None:
    key = normalize_text(value)
    if not key:
        return None
    return key if key.startswith("topology:") else f"topology:{key}"


def bbox_dict(value: object) -> dict[str, float | None]:
    bbox = value if isinstance(value, dict) else {}
    return {
        "x1": safe_float(bbox.get("x1")),
        "y1": safe_float(bbox.get("y1")),
        "x2": safe_float(bbox.get("x2")),
        "y2": safe_float(bbox.get("y2")),
    }


def bbox_area(bbox: dict[str, Any]) -> float:
    x1 = safe_float(bbox.get("x1"))
    y1 = safe_float(bbox.get("y1"))
    x2 = safe_float(bbox.get("x2"))
    y2 = safe_float(bbox.get("y2"))
    if x1 is None or y1 is None or x2 is None or y2 is None:
        return 0.0
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def valid_bbox(bbox: dict[str, Any]) -> bool:
    x1 = safe_float(bbox.get("x1"))
    y1 = safe_float(bbox.get("y1"))
    x2 = safe_float(bbox.get("x2"))
    y2 = safe_float(bbox.get("y2"))
    if x1 is None or y1 is None or x2 is None or y2 is None:
        return False
    return x2 > x1 and y2 > y1


def quaternion_yaw_deg(rotation: object) -> float | None:
    q = as_vec4(rotation)
    if q is None:
        return None
    w, x, y, z = q
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(math.degrees(math.atan2(siny_cosp, cosy_cosp)))


def angle_delta_deg(a: float, b: float) -> float:
    return float(abs((float(a) - float(b) + 180.0) % 360.0 - 180.0))


class VisualEvidenceStore:
    """Role-based visual evidence store for objects, waypoints and topologies."""

    object_role_priority = [
        "object_shape_view",
        "object_context_view",
        "median_confirmed_view",
        "first_confirmed_view",
        "last_confirmed_view",
    ]
    topology_role_priority = [
        "center_view",
        "object_context_view",
        "entry_view",
        "exit_view",
        "turning_view",
    ]

    def __init__(
        self,
        root_dir: str | Path,
        *,
        max_object_images: int = 5,
        max_topology_images: int = 5,
        waypoint_max_width: int = 960,
        object_crop_max_width: int = 512,
        object_context_max_width: int = 768,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.max_object_images = max(1, int(max_object_images))
        self.max_topology_images = max(1, int(max_topology_images))
        self.waypoint_max_width = int(waypoint_max_width)
        self.object_crop_max_width = int(object_crop_max_width)
        self.object_context_max_width = int(object_context_max_width)

        self.candidates_dir = self.root_dir / "candidates"
        self.objects_dir = self.root_dir / "objects"
        self.topologies_dir = self.root_dir / "topologies"
        self.waypoints_dir = self.root_dir / "waypoints"
        self.indexes_dir = self.root_dir / "indexes"
        for path in [
            self.candidates_dir,
            self.objects_dir,
            self.topologies_dir,
            self.waypoints_dir,
            self.indexes_dir,
        ]:
            path.mkdir(parents=True, exist_ok=True)

        self.object_candidates_path = self.candidates_dir / "object_candidates.jsonl"
        self.waypoint_images_path = self.candidates_dir / "waypoint_images.jsonl"
        self.object_candidates_path.write_text("", encoding="utf-8")
        self.waypoint_images_path.write_text("", encoding="utf-8")

        self.object_candidates_by_track: dict[str, list[dict[str, Any]]] = {}
        self.object_images_by_track: dict[str, dict[str, Any]] = {}
        self.waypoint_images_by_id: dict[str, dict[str, Any]] = {}
        self.topology_images_by_id: dict[str, dict[str, Any]] = {}
        self.images_by_id: dict[str, dict[str, Any]] = {}

    def record_object_candidates(self, frame_index: int, payload: dict[str, Any]) -> list[dict[str, Any]]:
        detections = payload.get("detections") if isinstance(payload.get("detections"), list) else []
        source_image_path = normalize_text(payload.get("image_path"))
        topology_id = topology_id_from_key(payload.get("class_node"))
        timestamp = normalize_text(payload.get("timestamp")) or None
        frame_class_names = unique_ordered(
            [
                det.get("class_name")
                for det in detections
                if isinstance(det, dict) and normalize_text(det.get("class_name"))
            ]
        )
        visible_track_ids = unique_ordered(
            [
                det.get("object3d_track_id")
                for det in detections
                if isinstance(det, dict) and normalize_text(det.get("object3d_track_id"))
            ]
        )

        records: list[dict[str, Any]] = []
        for det_index, detection in enumerate(detections):
            if not isinstance(detection, dict):
                continue
            track_id = normalize_text(detection.get("object3d_track_id"))
            if not track_id:
                continue
            image_path = normalize_text(detection.get("test_img_file")) or source_image_path
            if not image_path:
                continue

            candidate_id = f"objcand:{sanitize_id(track_id)}:{int(frame_index):06d}:{int(det_index):03d}"
            bbox = bbox_dict(detection.get("bbox"))
            record = {
                "schema_version": VISUAL_SCHEMA_VERSION,
                "candidate_id": candidate_id,
                "object3d_track_id": track_id,
                "frame_index": int(frame_index),
                "timestamp": timestamp,
                "source_image_path": image_path,
                "topology_id": topology_id,
                "class_name": normalize_text(detection.get("class_name")) or None,
                "confidence": safe_float(detection.get("confidence")),
                "bbox_2d": bbox,
                "depth": safe_float(detection.get("depth")),
                "mask_area": safe_int(detection.get("mask_area")),
                "support_point_count": safe_int(detection.get("support_point_count")),
                "bbox_3d_center": as_vec3(detection.get("bbox_3d_center")),
                "bbox_3d_extent": as_vec3(detection.get("bbox_3d_extent")),
                "frame_visible_track_ids": visible_track_ids,
                "frame_class_names": frame_class_names,
                "frame_object_count": len(visible_track_ids),
                "validity": {
                    "has_source_image_path": bool(image_path),
                    "has_valid_bbox": valid_bbox(bbox),
                    "has_object3d_track_id": True,
                },
            }
            detection["visual_candidate_id"] = candidate_id
            detection["image_path"] = image_path
            self.object_candidates_by_track.setdefault(track_id, []).append(record)
            self._append_jsonl(self.object_candidates_path, record)
            records.append(record)
        return records

    def finalize_objects(self, tracking_summary: dict[str, Any]) -> dict[str, dict[str, Any]]:
        objects = tracking_summary.get("objects")
        if not isinstance(objects, list):
            return {}

        for obj in objects:
            if not isinstance(obj, dict):
                continue
            track_id = normalize_text(obj.get("object_id")) or normalize_text(obj.get("object3d_track_id"))
            if not track_id:
                continue
            images = self._build_object_images(track_id, obj, self.object_candidates_by_track.get(track_id, []))
            if images.get("items"):
                obj["images"] = images
                self.object_images_by_track[track_id] = images

        self.write_visual_index()
        return self.object_images_by_track

    def record_waypoint_image(
        self,
        *,
        waypoint_id: str,
        topology_id: str,
        frame_index: int,
        payload: dict[str, Any],
    ) -> dict[str, Any] | None:
        source_image_path = normalize_text(payload.get("image_path"))
        if not source_image_path:
            detections = payload.get("detections") if isinstance(payload.get("detections"), list) else []
            for detection in detections:
                if isinstance(detection, dict):
                    source_image_path = normalize_text(detection.get("image_path")) or normalize_text(
                        detection.get("test_img_file")
                    )
                    if source_image_path:
                        break
        if not source_image_path:
            return None

        safe_waypoint = sanitize_id(waypoint_id)
        frame_text = f"{int(frame_index):06d}"
        image_id = f"img:waypoint:{safe_waypoint}"
        dest = self.waypoints_dir / f"{safe_waypoint}_frame_{frame_text}.jpg"
        path = self._copy_or_resize_image(source_image_path, dest, max_width=self.waypoint_max_width)
        if path is None:
            return None

        detections = payload.get("detections") if isinstance(payload.get("detections"), list) else []
        visible_track_ids = unique_ordered(
            [
                det.get("object3d_track_id")
                for det in detections
                if isinstance(det, dict) and normalize_text(det.get("object3d_track_id"))
            ]
        )
        visible_class_names = unique_ordered(
            [
                det.get("class_name")
                for det in detections
                if isinstance(det, dict) and normalize_text(det.get("class_name"))
            ]
        )
        record = {
            "schema_version": VISUAL_SCHEMA_VERSION,
            "image_id": image_id,
            "kind": "waypoint_view",
            "waypoint_id": waypoint_id,
            "topology_id": topology_id,
            "frame_index": int(frame_index),
            "timestamp": normalize_text(payload.get("timestamp")) or None,
            "path": self._rel(path),
            "source_image_path": source_image_path,
            "position": as_vec3(payload.get("position")),
            "rotation": as_vec4(payload.get("rotation")),
            "visible_object3d_track_ids": visible_track_ids,
            "visible_class_names": visible_class_names,
            "roles": ["waypoint_view"],
            "selection_reasons": ["sampled_navigation_waypoint"],
        }
        self.waypoint_images_by_id[waypoint_id] = record
        self.images_by_id[image_id] = record
        self._append_jsonl(self.waypoint_images_path, record)
        return record

    def attach_to_nav_contents(self, content_payload: dict[str, Any]) -> dict[str, Any]:
        self._attach_waypoints(content_payload)
        self._attach_objects(content_payload)
        self._attach_topologies(content_payload)
        visual_index_path = self.write_visual_index()
        content_payload["visual_evidence"] = {
            "schema_version": VISUAL_SCHEMA_VERSION,
            "root_dir": str(self.root_dir),
            "visual_index": str(visual_index_path),
            "object_candidates": str(self.object_candidates_path),
            "waypoint_images": str(self.waypoint_images_path),
            "selection_policy": "role_based_without_scores",
        }
        return content_payload

    def write_visual_index(self) -> Path:
        payload = {
            "schema_version": VISUAL_SCHEMA_VERSION,
            "root_dir": str(self.root_dir),
            "selection_policy": "role_based_without_scores",
            "object_candidates": str(self.object_candidates_path),
            "waypoint_images": str(self.waypoint_images_path),
            "objects": {
                track_id: [
                    item.get("image_id")
                    for item in images.get("items", [])
                    if isinstance(item, dict) and normalize_text(item.get("image_id"))
                ]
                for track_id, images in sorted(self.object_images_by_track.items())
            },
            "topologies": {
                topology_id: [
                    item.get("image_id")
                    for item in images.get("items", [])
                    if isinstance(item, dict) and normalize_text(item.get("image_id"))
                ]
                for topology_id, images in sorted(self.topology_images_by_id.items())
            },
            "waypoints": {
                waypoint_id: record.get("image_id")
                for waypoint_id, record in sorted(self.waypoint_images_by_id.items())
            },
            "images": self.images_by_id,
        }
        path = self.indexes_dir / "visual_index.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def summary(self) -> dict[str, Any]:
        visual_index_path = self.indexes_dir / "visual_index.json"
        return {
            "schema_version": VISUAL_SCHEMA_VERSION,
            "root_dir": str(self.root_dir),
            "visual_index": str(visual_index_path) if visual_index_path.exists() else None,
            "object_track_count": len(self.object_images_by_track),
            "waypoint_image_count": len(self.waypoint_images_by_id),
            "topology_count": len(self.topology_images_by_id),
            "image_count": len(self.images_by_id),
            "selection_policy": "role_based_without_scores",
        }

    def _build_object_images(
        self,
        track_id: str,
        obj: dict[str, Any],
        candidates: list[dict[str, Any]],
    ) -> dict[str, Any]:
        valid = [
            item
            for item in candidates
            if isinstance(item, dict)
            and valid_bbox(item.get("bbox_2d") if isinstance(item.get("bbox_2d"), dict) else {})
            and Path(normalize_text(item.get("source_image_path"))).exists()
        ]
        valid.sort(key=lambda item: (safe_int(item.get("frame_index")) or -1, normalize_text(item.get("candidate_id"))))
        if not valid:
            return {"selection_policy": "role_based_without_scores", "items": []}

        role_candidates: list[tuple[str, str, dict[str, Any]]] = []
        role_candidates.append(("first_confirmed_view", "first_valid_observation", valid[0]))
        role_candidates.append(("median_confirmed_view", "middle_valid_observation", valid[len(valid) // 2]))
        role_candidates.append(("last_confirmed_view", "last_valid_observation", valid[-1]))
        role_candidates.append(("object_shape_view", "largest_valid_mask_or_bbox_observation", self._select_object_shape(valid)))
        role_candidates.append(("object_context_view", "frame_with_most_neighboring_tracked_objects", self._select_object_context(valid)))

        merged = self._merge_role_candidates(role_candidates, self.object_role_priority, self.max_object_images)
        items = []
        safe_track = sanitize_id(track_id)
        object_dir = self.objects_dir / safe_track
        object_dir.mkdir(parents=True, exist_ok=True)
        for index, entry in enumerate(merged):
            candidate = entry["candidate"]
            primary_role = entry["roles"][0]
            image_id = f"img:object:{safe_track}:{index:03d}"
            saved = self._save_object_views(
                candidate=candidate,
                object_dir=object_dir,
                stem=f"{index:03d}_{sanitize_id(primary_role)}",
            )
            item = {
                "image_id": image_id,
                "kind": "object_visual_evidence",
                "object3d_track_id": track_id,
                "roles": entry["roles"],
                "selection_reasons": entry["selection_reasons"],
                "crop_path": saved.get("crop_path"),
                "context_path": saved.get("context_path"),
                "bbox_overlay_path": saved.get("bbox_overlay_path"),
                "source_image_path": candidate.get("source_image_path"),
                "candidate_id": candidate.get("candidate_id"),
                "frame_index": candidate.get("frame_index"),
                "timestamp": candidate.get("timestamp"),
                "topology_id": candidate.get("topology_id"),
                "class_name": candidate.get("class_name") or obj.get("dominant_class_name") or obj.get("class_name"),
                "bbox_2d": candidate.get("bbox_2d"),
                "validity": candidate.get("validity", {}),
            }
            items.append(item)
            self.images_by_id[image_id] = item

        return {
            "selection_policy": "role_based_without_scores",
            "representative": items[0].get("crop_path") if items else None,
            "items": items,
        }

    @staticmethod
    def _select_object_shape(candidates: list[dict[str, Any]]) -> dict[str, Any]:
        return max(
            candidates,
            key=lambda item: (
                safe_int(item.get("mask_area")) or 0,
                safe_int(item.get("support_point_count")) or 0,
                bbox_area(item.get("bbox_2d") if isinstance(item.get("bbox_2d"), dict) else {}),
                -(safe_int(item.get("frame_index")) or 0),
            ),
        )

    @staticmethod
    def _select_object_context(candidates: list[dict[str, Any]]) -> dict[str, Any]:
        return max(
            candidates,
            key=lambda item: (
                safe_int(item.get("frame_object_count")) or 0,
                len(item.get("frame_class_names") if isinstance(item.get("frame_class_names"), list) else []),
                safe_int(item.get("support_point_count")) or 0,
                -(safe_int(item.get("frame_index")) or 0),
            ),
        )

    def _attach_waypoints(self, content_payload: dict[str, Any]) -> None:
        waypoints = content_payload.get("waypoints") if isinstance(content_payload.get("waypoints"), list) else []
        for waypoint in waypoints:
            if not isinstance(waypoint, dict):
                continue
            waypoint_id = normalize_text(waypoint.get("waypoint_id"))
            record = self.waypoint_images_by_id.get(waypoint_id)
            if not record:
                continue
            waypoint["image"] = record
            image_paths = waypoint.get("image_paths") if isinstance(waypoint.get("image_paths"), list) else []
            waypoint["image_paths"] = unique_ordered(image_paths + [record.get("path"), record.get("source_image_path")])

    def _attach_objects(self, content_payload: dict[str, Any]) -> None:
        objects = content_payload.get("objects") if isinstance(content_payload.get("objects"), list) else []
        waypoints = content_payload.get("waypoints") if isinstance(content_payload.get("waypoints"), list) else []
        valid_topology_ids = {
            normalize_text(topology.get("topology_id"))
            for topology in content_payload.get("topologies", [])
            if isinstance(topology, dict) and normalize_text(topology.get("topology_id"))
        } if isinstance(content_payload.get("topologies"), list) else set()
        valid_waypoint_topology_ids = {
            normalize_text(waypoint.get("topology_id"))
            for waypoint in waypoints
            if isinstance(waypoint, dict)
            and normalize_text(waypoint.get("waypoint_id"))
            and normalize_text(waypoint.get("topology_id")) in valid_topology_ids
        }
        for obj in objects:
            if not isinstance(obj, dict):
                continue
            track_id = normalize_text(obj.get("object3d_track_id")) or normalize_text(obj.get("object_id"))
            images = self.object_images_by_track.get(track_id)
            if not images:
                continue
            items = [
                item
                for item in images.get("items", [])
                if isinstance(item, dict)
                and (
                    not normalize_text(item.get("topology_id"))
                    or normalize_text(item.get("topology_id")) in valid_waypoint_topology_ids
                )
            ]
            if not items:
                continue
            filtered_images = dict(images)
            filtered_images["items"] = items
            representatives = [
                item.get("crop_path")
                for item in items
                if normalize_text(item.get("crop_path")) == normalize_text(images.get("representative"))
            ]
            filtered_images["representative"] = representatives[0] if representatives else items[0].get("crop_path")
            obj["images"] = filtered_images

    def _attach_topologies(self, content_payload: dict[str, Any]) -> None:
        waypoints = content_payload.get("waypoints") if isinstance(content_payload.get("waypoints"), list) else []
        waypoint_by_id = {
            normalize_text(item.get("waypoint_id")): item
            for item in waypoints
            if isinstance(item, dict) and normalize_text(item.get("waypoint_id"))
        }
        topologies = content_payload.get("topologies") if isinstance(content_payload.get("topologies"), list) else []
        for topology in topologies:
            if not isinstance(topology, dict):
                continue
            topology_id = normalize_text(topology.get("topology_id"))
            if not topology_id:
                continue
            waypoint_ids = [
                waypoint_id
                for waypoint_id in topology.get("waypoint_ids", [])
                if normalize_text(waypoint_id) in self.waypoint_images_by_id
            ] if isinstance(topology.get("waypoint_ids"), list) else []
            waypoint_records = [self.waypoint_images_by_id[normalize_text(waypoint_id)] for waypoint_id in waypoint_ids]
            images = self._build_topology_images(topology, waypoint_records, waypoint_by_id)
            if images.get("items"):
                topology["images"] = images
                self.topology_images_by_id[topology_id] = images

    def _build_topology_images(
        self,
        topology: dict[str, Any],
        waypoint_records: list[dict[str, Any]],
        waypoint_by_id: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        if not waypoint_records:
            return {"selection_policy": "role_based_without_scores", "items": []}

        role_candidates: list[tuple[str, str, dict[str, Any]]] = []
        role_candidates.append(("entry_view", "first_waypoint_in_topology", waypoint_records[0]))
        role_candidates.append(("exit_view", "last_waypoint_in_topology", waypoint_records[-1]))

        center = self._select_topology_center(topology, waypoint_records)
        if center is not None:
            role_candidates.append(("center_view", "closest_waypoint_to_topology_centroid", center))

        context = self._select_topology_object_context(waypoint_records, waypoint_by_id)
        if context is not None:
            role_candidates.append(("object_context_view", "contains_most_stable_object_categories", context))

        turning = self._select_topology_turning(waypoint_records)
        if turning is not None:
            role_candidates.append(("turning_view", "largest_yaw_change_inside_topology", turning))

        merged = self._merge_role_candidates(role_candidates, self.topology_role_priority, self.max_topology_images)
        safe_topology = sanitize_id(topology.get("topology_id"))
        topology_dir = self.topologies_dir / safe_topology
        topology_dir.mkdir(parents=True, exist_ok=True)
        items = []
        for index, entry in enumerate(merged):
            record = entry["candidate"]
            primary_role = entry["roles"][0]
            image_id = f"img:topology:{safe_topology}:{index:03d}"
            source_path = self._resolve_existing_path(record.get("path")) or self._resolve_existing_path(
                record.get("source_image_path")
            )
            dest = topology_dir / f"{index:03d}_{sanitize_id(primary_role)}.jpg"
            saved_path = self._copy_or_resize_image(source_path, dest, max_width=self.waypoint_max_width) if source_path else None
            item = {
                "image_id": image_id,
                "kind": "topology_view",
                "topology_id": topology.get("topology_id"),
                "waypoint_id": record.get("waypoint_id"),
                "roles": entry["roles"],
                "selection_reasons": entry["selection_reasons"],
                "path": self._rel(saved_path) if saved_path else record.get("path"),
                "source_waypoint_image": record.get("path"),
                "source_image_path": record.get("source_image_path"),
                "frame_index": record.get("frame_index"),
                "timestamp": record.get("timestamp"),
                "position": record.get("position"),
                "rotation": record.get("rotation"),
                "visible_object3d_track_ids": record.get("visible_object3d_track_ids", []),
                "visible_class_names": record.get("visible_class_names", []),
            }
            items.append(item)
            self.images_by_id[image_id] = item

        return {
            "selection_policy": "role_based_without_scores",
            "representative": items[0].get("path") if items else None,
            "items": items,
        }

    @staticmethod
    def _select_topology_center(topology: dict[str, Any], waypoint_records: list[dict[str, Any]]) -> dict[str, Any] | None:
        centroid = as_vec3(topology.get("centroid"))
        if centroid is None:
            return waypoint_records[len(waypoint_records) // 2] if waypoint_records else None

        def key(record: dict[str, Any]) -> tuple[float, int]:
            position = as_vec3(record.get("position"))
            if position is None:
                return float("inf"), safe_int(record.get("frame_index")) or 0
            dist = math.sqrt(sum((position[i] - centroid[i]) ** 2 for i in range(3)))
            return dist, safe_int(record.get("frame_index")) or 0

        return min(waypoint_records, key=key)

    @staticmethod
    def _select_topology_object_context(
        waypoint_records: list[dict[str, Any]],
        waypoint_by_id: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        if not waypoint_records:
            return None

        def key(record: dict[str, Any]) -> tuple[int, int, int]:
            waypoint = waypoint_by_id.get(normalize_text(record.get("waypoint_id")), {})
            object_ids = waypoint.get("object_ids") if isinstance(waypoint.get("object_ids"), list) else []
            class_names = record.get("visible_class_names") if isinstance(record.get("visible_class_names"), list) else []
            return len(object_ids), len(class_names), -(safe_int(record.get("frame_index")) or 0)

        return max(waypoint_records, key=key)

    @staticmethod
    def _select_topology_turning(waypoint_records: list[dict[str, Any]]) -> dict[str, Any] | None:
        if len(waypoint_records) < 3:
            return None
        best_record = None
        best_delta = 0.0
        for index in range(1, len(waypoint_records) - 1):
            prev_yaw = quaternion_yaw_deg(waypoint_records[index - 1].get("rotation"))
            next_yaw = quaternion_yaw_deg(waypoint_records[index + 1].get("rotation"))
            if prev_yaw is None or next_yaw is None:
                continue
            delta = angle_delta_deg(next_yaw, prev_yaw)
            if delta > best_delta:
                best_delta = delta
                best_record = waypoint_records[index]
        if best_delta < 15.0:
            return None
        return best_record

    def _save_object_views(
        self,
        *,
        candidate: dict[str, Any],
        object_dir: Path,
        stem: str,
    ) -> dict[str, str | None]:
        source_path = normalize_text(candidate.get("source_image_path"))
        image = cv2.imread(source_path)
        if image is None:
            return {"crop_path": None, "context_path": None, "bbox_overlay_path": None}

        bbox = candidate.get("bbox_2d") if isinstance(candidate.get("bbox_2d"), dict) else {}
        crop = self._crop_with_padding(image, bbox, padding_ratio=0.08)
        context = self._crop_with_padding(image, bbox, padding_ratio=0.60)
        overlay = image.copy()
        clipped = self._clip_bbox(bbox, image.shape[1], image.shape[0])
        if clipped is not None:
            x1, y1, x2, y2 = clipped
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)

        crop_path = object_dir / f"{stem}_crop.jpg"
        context_path = object_dir / f"{stem}_context.jpg"
        overlay_path = object_dir / f"{stem}_bbox_overlay.jpg"
        return {
            "crop_path": self._write_image(crop_path, crop, self.object_crop_max_width),
            "context_path": self._write_image(context_path, context, self.object_context_max_width),
            "bbox_overlay_path": self._write_image(overlay_path, overlay, self.waypoint_max_width),
        }

    def _write_image(self, path: Path, image: np.ndarray | None, max_width: int) -> str | None:
        if image is None or image.size == 0:
            return None
        output = self._resize_max_width(image, max_width)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), output):
            return None
        return self._rel(path)

    def _copy_or_resize_image(self, source_path: str | Path | None, dest_path: Path, *, max_width: int) -> Path | None:
        if not source_path:
            return None
        source = Path(str(source_path))
        if not source.exists():
            resolved = self._resolve_existing_path(source_path)
            source = Path(str(resolved)) if resolved else source
        if not source.exists():
            return None
        image = cv2.imread(str(source))
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if image is None:
            try:
                shutil.copy2(source, dest_path)
                return dest_path
            except OSError:
                return None
        output = self._resize_max_width(image, max_width)
        if not cv2.imwrite(str(dest_path), output):
            return None
        return dest_path

    @staticmethod
    def _resize_max_width(image: np.ndarray, max_width: int) -> np.ndarray:
        if max_width <= 0 or image.shape[1] <= max_width:
            return image
        scale = float(max_width) / float(image.shape[1])
        height = max(1, int(round(image.shape[0] * scale)))
        return cv2.resize(image, (int(max_width), height), interpolation=cv2.INTER_AREA)

    @classmethod
    def _crop_with_padding(cls, image: np.ndarray, bbox: dict[str, Any], padding_ratio: float) -> np.ndarray | None:
        clipped = cls._clip_bbox(bbox, image.shape[1], image.shape[0], padding_ratio=padding_ratio)
        if clipped is None:
            return None
        x1, y1, x2, y2 = clipped
        return image[y1:y2, x1:x2].copy()

    @staticmethod
    def _clip_bbox(
        bbox: dict[str, Any],
        width: int,
        height: int,
        *,
        padding_ratio: float = 0.0,
    ) -> tuple[int, int, int, int] | None:
        x1 = safe_float(bbox.get("x1"))
        y1 = safe_float(bbox.get("y1"))
        x2 = safe_float(bbox.get("x2"))
        y2 = safe_float(bbox.get("y2"))
        if x1 is None or y1 is None or x2 is None or y2 is None or x2 <= x1 or y2 <= y1:
            return None
        pad_x = (x2 - x1) * max(0.0, float(padding_ratio))
        pad_y = (y2 - y1) * max(0.0, float(padding_ratio))
        left = max(0, int(math.floor(x1 - pad_x)))
        top = max(0, int(math.floor(y1 - pad_y)))
        right = min(width, int(math.ceil(x2 + pad_x)))
        bottom = min(height, int(math.ceil(y2 + pad_y)))
        if right <= left or bottom <= top:
            return None
        return left, top, right, bottom

    def _rel(self, path: str | Path | None) -> str | None:
        if path is None:
            return None
        candidate = Path(str(path)).resolve()
        try:
            return str(candidate.relative_to(self.root_dir.parent))
        except ValueError:
            return str(candidate)

    def _resolve_existing_path(self, path: object) -> Path | None:
        text = normalize_text(path)
        if not text:
            return None
        direct = Path(text)
        if direct.exists():
            return direct
        under_output = self.root_dir.parent / text
        if under_output.exists():
            return under_output
        return None

    @staticmethod
    def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")

    @staticmethod
    def _merge_role_candidates(
        role_candidates: list[tuple[str, str, dict[str, Any]]],
        priority: list[str],
        max_items: int,
    ) -> list[dict[str, Any]]:
        priority_index = {role: index for index, role in enumerate(priority)}
        by_candidate: dict[str, dict[str, Any]] = {}
        for role, reason, candidate in role_candidates:
            if not isinstance(candidate, dict):
                continue
            candidate_id = normalize_text(candidate.get("candidate_id")) or normalize_text(candidate.get("image_id"))
            if not candidate_id:
                candidate_id = f"frame:{candidate.get('frame_index')}:{candidate.get('waypoint_id')}"
            entry = by_candidate.setdefault(
                candidate_id,
                {
                    "candidate": candidate,
                    "roles": [],
                    "selection_reasons": [],
                },
            )
            if role not in entry["roles"]:
                entry["roles"].append(role)
            if reason not in entry["selection_reasons"]:
                entry["selection_reasons"].append(reason)

        merged = list(by_candidate.values())
        for entry in merged:
            entry["roles"].sort(key=lambda role: priority_index.get(role, len(priority_index)))
        merged.sort(
            key=lambda entry: (
                min(priority_index.get(role, len(priority_index)) for role in entry["roles"]),
                safe_int(entry["candidate"].get("frame_index")) or 0,
                normalize_text(entry["candidate"].get("candidate_id") or entry["candidate"].get("image_id")),
            )
        )
        return merged[: max(1, int(max_items))]
