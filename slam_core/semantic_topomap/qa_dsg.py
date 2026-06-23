from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "semantic_topomap_dsg_v1"
GRAPH_KIND = "qa_ready_semantic_topomap"
DEFAULT_NEAR_OBJECT_DISTANCE_M = 2.0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def as_float(value: object) -> float | None:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):
        return None
    return result


def as_int(value: object) -> int | None:
    number = as_float(value)
    if number is None:
        return None
    return int(round(number))


def as_vec3(value: object) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    result = [as_float(value[0]), as_float(value[1]), as_float(value[2])]
    if any(item is None for item in result):
        return None
    return [float(result[0]), float(result[1]), float(result[2])]  # type: ignore[arg-type]


def as_vec4(value: object) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    result = [as_float(value[0]), as_float(value[1]), as_float(value[2]), as_float(value[3])]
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


def read_json_if_exists(path: Path | None) -> dict[str, Any]:
    if path is None or not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def read_track_csv(path: Path | None) -> list[dict[str, str]]:
    if path is None or not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def merge_dict_prefer_primary(primary: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    merged = dict(fallback)
    for key, value in primary.items():
        if value is None:
            continue
        if isinstance(value, str) and not normalize_text(value):
            continue
        merged[key] = value
    return merged


def compact_detection(detection: dict[str, Any]) -> dict[str, Any]:
    bbox = detection.get("bbox") if isinstance(detection.get("bbox"), dict) else {}
    return {
        "class_name": normalize_text(detection.get("class_name")),
        "confidence": as_float(detection.get("confidence")),
        "bbox": {
            "x1": as_float(bbox.get("x1")),
            "y1": as_float(bbox.get("y1")),
            "x2": as_float(bbox.get("x2")),
            "y2": as_float(bbox.get("y2")),
        },
        "depth": as_float(detection.get("depth")),
        "global_position": as_vec3(detection.get("global_position")),
        "bbox_3d_center": as_vec3(detection.get("bbox_3d_center")),
        "bbox_3d_extent": as_vec3(detection.get("bbox_3d_extent")),
        "object3d_track_id": normalize_text(detection.get("object3d_track_id")) or None,
        "global_position_method": normalize_text(detection.get("global_position_method")) or None,
        "support_point_count": as_int(detection.get("support_point_count")),
        "mask_area": as_int(detection.get("mask_area")),
        "image_path": normalize_text(detection.get("test_img_file")) or normalize_text(detection.get("image_path")) or None,
        "visual_candidate_id": normalize_text(detection.get("visual_candidate_id")) or None,
    }


class QaDsgRecorder:
    """Append online mapping events and keep a lightweight live graph snapshot."""

    def __init__(
        self,
        output_dir: Path,
        *,
        live_every_n_frames: int = 1,
        reset: bool = True,
    ) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.frames_dir = self.output_dir / "frames"
        self.events_path = self.output_dir / "mapping_events.jsonl"
        self.live_path = self.output_dir / "live_dsg.json"
        self.live_every_n_frames = max(1, int(live_every_n_frames))
        self.frame_events: list[dict[str, Any]] = []

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        if reset:
            self.events_path.write_text("", encoding="utf-8")

    def record_frame(self, frame_index: int, payload: dict[str, Any]) -> None:
        detections = payload.get("detections") if isinstance(payload, dict) else []
        if not isinstance(detections, list):
            detections = []
        slam_payload = payload.get("slam") if isinstance(payload.get("slam"), dict) else {}
        online_payload = payload.get("online") if isinstance(payload.get("online"), dict) else {}

        event = {
            "schema_version": SCHEMA_VERSION,
            "event_type": "frame_processed",
            "frame_index": int(frame_index),
            "timestamp": normalize_text(payload.get("timestamp")) or None,
            "waypoint_candidate_id": f"frame:{int(frame_index)}",
            "topology_label": normalize_text(payload.get("class_node")) or None,
            "pose": {
                "position": as_vec3(payload.get("position")),
                "rotation": as_vec4(payload.get("rotation")),
            },
            "depth_source": normalize_text(payload.get("depth_source")) or None,
            "image_path": normalize_text(payload.get("image_path")) or None,
            "rear_image_path": normalize_text(payload.get("rear_image_path")) or None,
            "depth_path": normalize_text(payload.get("depth_path")) or None,
            "lidar_path": normalize_text(payload.get("lidar_path")) or None,
            "slam": {
                "slam_frame_id": as_int(slam_payload.get("slam_frame_id")),
                "slam_timestamp_ns": as_int(slam_payload.get("slam_timestamp_ns")),
                "zed_frame_id": as_int(slam_payload.get("zed_frame_id")),
                "jetson_timestamp_ns": as_int(slam_payload.get("jetson_timestamp_ns")),
                "zed_image_timestamp_ns": as_int(slam_payload.get("zed_image_timestamp_ns")),
                "pose_source": normalize_text(slam_payload.get("pose_source")) or None,
                "sync_id": as_int(slam_payload.get("sync_id")),
                "sensor_sequence_index": as_int(slam_payload.get("sensor_sequence_index")),
                "asset_source_boundary": normalize_text(slam_payload.get("asset_source_boundary")) or None,
            },
            "online": {
                "sensor_sequence_index": as_int(online_payload.get("sensor_sequence_index")),
                "sync_id": as_int(online_payload.get("sync_id")),
                "pose_source": normalize_text(online_payload.get("pose_source")) or None,
                "object_mode": normalize_text(online_payload.get("object_mode")) or None,
                "topology_source": normalize_text(online_payload.get("topology_source")) or None,
                "topology_state": normalize_text(online_payload.get("topology_state")) or None,
                "topology_stable_min_waypoints": as_int(online_payload.get("topology_stable_min_waypoints")),
                "slam_frame_id": as_int(online_payload.get("slam_frame_id")),
                "zed_frame_id": as_int(online_payload.get("zed_frame_id")),
                "jetson_timestamp_ns": as_int(online_payload.get("jetson_timestamp_ns")),
                "zed_image_timestamp_ns": as_int(online_payload.get("zed_image_timestamp_ns")),
                "front_rgb": normalize_text(online_payload.get("front_rgb")) or None,
                "rear_rgb": normalize_text(online_payload.get("rear_rgb")) or None,
                "lidar_scan": normalize_text(online_payload.get("lidar_scan")) or None,
                "asset_source_boundary": normalize_text(online_payload.get("asset_source_boundary")) or None,
            },
            "detections": [compact_detection(item) for item in detections if isinstance(item, dict)],
            "detection_count": sum(1 for item in detections if isinstance(item, dict)),
            "created_at": utc_now_iso(),
        }
        self._append_event(event)
        self.frame_events.append(event)

        frame_path = self.frames_dir / f"frame_{int(frame_index):06d}.json"
        write_json(frame_path, event)

        if int(frame_index) % self.live_every_n_frames == 0:
            self.write_live_snapshot()

    def write_live_snapshot(self) -> dict[str, Any]:
        dsg = build_live_dsg_from_events(self.frame_events)
        dsg["metadata"]["source_kind"] = "online_frame_events"
        dsg["metadata"]["mapping_events_path"] = str(self.events_path)
        write_json(self.live_path, dsg)
        return dsg

    def _append_event(self, event: dict[str, Any]) -> None:
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_live_dsg_from_events(events: list[dict[str, Any]]) -> dict[str, Any]:
    waypoints: dict[str, dict[str, Any]] = {}
    objects: dict[str, dict[str, Any]] = {}
    topologies: dict[str, dict[str, Any]] = {}
    agent_trajectory: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    previous_waypoint_id: str | None = None
    object_seen: dict[str, dict[str, Any]] = {}

    for event in events:
        frame_index = as_int(event.get("frame_index"))
        if frame_index is None:
            continue
        waypoint_id = f"live_waypoint:{frame_index}"
        topology_label = normalize_text(event.get("topology_label")) or "unknown"
        topology_id = f"live_topology:{topology_label}"
        pose = event.get("pose") if isinstance(event.get("pose"), dict) else {}
        position = as_vec3(pose.get("position")) if isinstance(pose, dict) else None
        rotation = as_vec4(pose.get("rotation")) if isinstance(pose, dict) else None
        timestamp = normalize_text(event.get("timestamp")) or None
        image_path = normalize_text(event.get("image_path")) or None
        rear_image_path = normalize_text(event.get("rear_image_path")) or None
        depth_path = normalize_text(event.get("depth_path")) or None
        lidar_path = normalize_text(event.get("lidar_path")) or None
        event_slam = event.get("slam") if isinstance(event.get("slam"), dict) else {}
        event_online = event.get("online") if isinstance(event.get("online"), dict) else {}

        detections = event.get("detections") if isinstance(event.get("detections"), list) else []
        visible_object_ids: list[str] = []
        for det_index, detection in enumerate(detections):
            if not isinstance(detection, dict):
                continue
            track_id = normalize_text(detection.get("object3d_track_id"))
            class_name = normalize_text(detection.get("class_name")) or "unknown"
            object_id = track_id or f"live_object:{class_name}:{frame_index}:{det_index}"
            visible_object_ids.append(object_id)
            current = object_seen.setdefault(
                object_id,
                {
                    "id": object_id,
                    "layer": "OBJECTS",
                    "class_name": class_name,
                    "description": build_object_description(
                        class_name=class_name,
                        topology_key=topology_label,
                        observation_count=0,
                        motion_state=None,
                    ),
                    "position": detection.get("global_position") or detection.get("bbox_3d_center"),
                    "bbox_3d": {
                        "center": detection.get("bbox_3d_center"),
                        "extent": detection.get("bbox_3d_extent"),
                        "corners": [],
                    },
                    "semantic": {
                        "class_votes": {class_name: 1},
                        "mean_confidence": detection.get("confidence"),
                        "aliases": unique_ordered([class_name]),
                    },
                    "temporal_history": {
                        "frame_ids": [],
                        "timestamps": [],
                        "first_seen_frame": frame_index,
                        "last_seen_frame": frame_index,
                        "observation_count": 0,
                    },
                    "observation_history": [],
                    "relations": {
                        "topology_id": topology_id,
                        "region_ids": [],
                        "waypoint_ids": [],
                    },
                    "state": {
                        "motion_state": None,
                        "lifecycle_state": "observed_online",
                        "removed": False,
                    },
                    "features": {
                        "text_embedding_id": object_id,
                        "clip_feature_id": None,
                    },
                },
            )
            current["temporal_history"]["frame_ids"].append(frame_index)
            if timestamp:
                current["temporal_history"]["timestamps"].append(timestamp)
            current["temporal_history"]["last_seen_frame"] = frame_index
            current["temporal_history"]["observation_count"] = int(current["temporal_history"]["observation_count"]) + 1
            current["relations"]["waypoint_ids"] = unique_ordered(current["relations"]["waypoint_ids"] + [waypoint_id])
            current["observation_history"].append(
                {
                    "frame_id": frame_index,
                    "waypoint_id": waypoint_id,
                    "timestamp": timestamp,
                    "bbox_2d": detection.get("bbox"),
                    "depth": detection.get("depth"),
                    "confidence": detection.get("confidence"),
                    "image_path": detection.get("image_path"),
                    "visual_candidate_id": detection.get("visual_candidate_id"),
                    "support_point_count": detection.get("support_point_count"),
                    "mask_area": detection.get("mask_area"),
                    "global_position": detection.get("global_position"),
                }
            )
            edges.append(
                {
                    "source": waypoint_id,
                    "target": object_id,
                    "type": "waypoint_observes_object",
                    "timestamp": timestamp,
                    "frame_index": frame_index,
                    "confidence": detection.get("confidence"),
                    "depth": detection.get("depth"),
                    "provenance": "online_frame_event",
                }
            )

        waypoints[waypoint_id] = {
            "id": waypoint_id,
            "layer": "WAYPOINTS",
            "frame_index": frame_index,
            "timestamp": timestamp,
            "position": position,
            "rotation": rotation,
            "topology_id": topology_id,
            "observed_object_ids": unique_ordered(visible_object_ids),
            "observation_count": len(visible_object_ids),
            "previous_waypoint_id": previous_waypoint_id,
            "next_waypoint_id": None,
            "image_paths": unique_ordered([image_path, rear_image_path]),
            "image": {
                "path": image_path,
                "source_image_path": image_path,
                "kind": "waypoint_view",
            }
            if image_path
            else None,
            "source_path": None,
            "slam": {
                "slam_frame_id": as_int(event_slam.get("slam_frame_id")),
                "slam_timestamp_ns": as_int(event_slam.get("slam_timestamp_ns")),
                "zed_frame_id": as_int(event_slam.get("zed_frame_id")),
                "jetson_timestamp_ns": as_int(event_slam.get("jetson_timestamp_ns")),
                "zed_image_timestamp_ns": as_int(event_slam.get("zed_image_timestamp_ns")),
                "pose_source": normalize_text(event_slam.get("pose_source")) or None,
                "sync_id": as_int(event_slam.get("sync_id")),
                "sensor_sequence_index": as_int(event_slam.get("sensor_sequence_index")) or frame_index,
                "asset_source_boundary": normalize_text(event_slam.get("asset_source_boundary")) or None,
            },
            "online": {
                "sensor_sequence_index": as_int(event_online.get("sensor_sequence_index")) or frame_index,
                "sync_id": as_int(event_online.get("sync_id")),
                "pose_source": normalize_text(event_online.get("pose_source")) or None,
                "object_mode": normalize_text(event_online.get("object_mode")) or None,
                "topology_source": normalize_text(event_online.get("topology_source")) or None,
                "topology_state": normalize_text(event_online.get("topology_state")) or None,
                "topology_stable_min_waypoints": as_int(event_online.get("topology_stable_min_waypoints")),
                "slam_frame_id": as_int(event_online.get("slam_frame_id")),
                "zed_frame_id": as_int(event_online.get("zed_frame_id")),
                "jetson_timestamp_ns": as_int(event_online.get("jetson_timestamp_ns")),
                "zed_image_timestamp_ns": as_int(event_online.get("zed_image_timestamp_ns")),
                "front_rgb": normalize_text(event_online.get("front_rgb")) or image_path or None,
                "rear_rgb": normalize_text(event_online.get("rear_rgb")) or rear_image_path or None,
                "lidar_scan": normalize_text(event_online.get("lidar_scan")) or lidar_path or None,
                "depth_path": depth_path or None,
                "asset_source_boundary": normalize_text(event_online.get("asset_source_boundary")) or None,
            },
        }
        if previous_waypoint_id and previous_waypoint_id in waypoints:
            waypoints[previous_waypoint_id]["next_waypoint_id"] = waypoint_id
            edges.append(
                {
                    "source": previous_waypoint_id,
                    "target": waypoint_id,
                    "type": "waypoint_adjacent_waypoint",
                    "traversable": True,
                    "provenance": "online_frame_event",
                }
            )
        previous_waypoint_id = waypoint_id

        topology = topologies.setdefault(
            topology_id,
            {
                "id": topology_id,
                "layer": "TOPOLOGIES",
                "label": topology_label,
                "topology_key": topology_label,
                "centroid": position,
                "waypoint_ids": [],
                "object_ids": [],
                "region_ids": [],
                "object_name_counts": {},
                "first_seen": timestamp,
                "last_seen": timestamp,
                "lifecycle": {
                    "state": "tentative",
                    "stable_min_waypoints": as_int(event_online.get("topology_stable_min_waypoints")),
                },
            },
        )
        topology["waypoint_ids"] = unique_ordered(topology["waypoint_ids"] + [waypoint_id])
        topology["object_ids"] = unique_ordered(topology["object_ids"] + visible_object_ids)
        for object_id in visible_object_ids:
            obj = object_seen.get(object_id)
            class_name = normalize_text(obj.get("class_name") if isinstance(obj, dict) else "")
            if class_name:
                topology["object_name_counts"][class_name] = int(topology["object_name_counts"].get(class_name, 0)) + 1
        topology["last_seen"] = timestamp or topology.get("last_seen")
        lifecycle = topology.get("lifecycle") if isinstance(topology.get("lifecycle"), dict) else {}
        stable_min_waypoints = as_int(lifecycle.get("stable_min_waypoints"))
        if stable_min_waypoints is None:
            stable_min_waypoints = 1
        lifecycle["stable_min_waypoints"] = stable_min_waypoints
        lifecycle["state"] = "stable" if len(topology["waypoint_ids"]) >= stable_min_waypoints else "tentative"
        topology["lifecycle"] = lifecycle

        agent_trajectory.append(
            {
                "frame_id": frame_index,
                "timestamp": timestamp,
                "position": position,
                "rotation": rotation,
                "waypoint_id": waypoint_id,
                "visible_object_ids": unique_ordered(visible_object_ids),
                "image_path": image_path,
            }
        )
        edges.append(
            {
                "source": "agent:robot",
                "target": waypoint_id,
                "type": "agent_at_waypoint",
                "timestamp": timestamp,
                "frame_index": frame_index,
                "provenance": "online_frame_event",
            }
        )
        edges.append(
            {
                "source": topology_id,
                "target": waypoint_id,
                "type": "topology_contains_waypoint",
                "timestamp": timestamp,
                "provenance": "online_frame_event",
            }
        )

    for object_id, obj in object_seen.items():
        history = obj["temporal_history"]
        history["frame_ids"] = sorted(set(history["frame_ids"]))
        history["timestamps"] = unique_ordered(history["timestamps"])
        history["observation_count"] = len(obj["observation_history"])
        topology_id = obj["relations"]["topology_id"]
        edges.append(
            {
                "source": topology_id,
                "target": object_id,
                "type": "topology_contains_object",
                "provenance": "derived_from_online_observations",
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "graph_kind": GRAPH_KIND,
        "generated_at": utc_now_iso(),
        "metadata": {
            "coordinate_frame": "zed_to_code",
            "source_kind": "online_frame_events",
            "frame_count": len(events),
            "object_near_distance_m": DEFAULT_NEAR_OBJECT_DISTANCE_M,
        },
        "layers": {
            "AGENTS": {
                "nodes": {
                    "agent:robot": {
                        "id": "agent:robot",
                        "layer": "AGENTS",
                        "trajectory": agent_trajectory,
                    }
                }
            },
            "WAYPOINTS": {"nodes": waypoints},
            "OBJECTS": {"nodes": object_seen},
            "TOPOLOGIES": {"nodes": topologies},
            "SEMANTIC_REGIONS": {"nodes": {}},
        },
        "edges": edges,
        "indexes": build_indexes(waypoints, object_seen, topologies, {}),
    }


def export_qa_dsg_from_paths(
    *,
    nav_contents_path: Path,
    tracking_summary_path: Path | None = None,
    track_csv_path: Path | None = None,
    output_dir: Path | None = None,
    mapping_events_path: Path | None = None,
    near_object_distance_m: float = DEFAULT_NEAR_OBJECT_DISTANCE_M,
    write_live_snapshot: bool = False,
) -> dict[str, Any]:
    nav_contents = read_json_if_exists(nav_contents_path)
    tracking_summary = read_json_if_exists(tracking_summary_path)
    track_rows = read_track_csv(track_csv_path)
    dsg = build_qa_dsg(
        nav_contents=nav_contents,
        tracking_summary=tracking_summary,
        track_rows=track_rows,
        source_files={
            "nav_graph_contents": str(nav_contents_path.resolve()),
            "object3d_tracking_summary": str(tracking_summary_path.resolve()) if tracking_summary_path and tracking_summary_path.exists() else None,
            "track_csv": str(track_csv_path.resolve()) if track_csv_path and track_csv_path.exists() else None,
            "mapping_events": str(mapping_events_path.resolve()) if mapping_events_path and mapping_events_path.exists() else None,
        },
        near_object_distance_m=near_object_distance_m,
    )

    qa_output_dir = Path(output_dir or nav_contents_path.parent / "qa_dsg").resolve()
    qa_output_dir.mkdir(parents=True, exist_ok=True)
    indexes_dir = qa_output_dir / "indexes"
    indexes_dir.mkdir(parents=True, exist_ok=True)

    final_path = qa_output_dir / "final_dsg.json"
    live_path = qa_output_dir / "live_dsg.json"
    object_index_path = indexes_dir / "object_text_index.json"
    region_index_path = indexes_dir / "region_text_index.json"
    summary_path = qa_output_dir / "summary.json"

    object_text_index = build_object_text_index(dsg)
    region_text_index = build_region_text_index(dsg)
    visual_evidence = nav_contents.get("visual_evidence") if isinstance(nav_contents.get("visual_evidence"), dict) else {}
    visual_index_path = normalize_text(visual_evidence.get("visual_index")) if isinstance(visual_evidence, dict) else ""

    dsg["indexes"]["files"] = {
        "object_text_index": str(object_index_path),
        "region_text_index": str(region_index_path),
    }
    if visual_index_path:
        dsg["indexes"]["files"]["visual_index"] = visual_index_path

    write_json(final_path, dsg)
    if write_live_snapshot:
        write_json(live_path, dsg)
    write_json(object_index_path, {"items": object_text_index})
    write_json(region_index_path, {"items": region_text_index})

    summary = {
        "schema_version": SCHEMA_VERSION,
        "output_dir": str(qa_output_dir),
        "final_dsg": str(final_path),
        "live_dsg": str(live_path),
        "mapping_events": str(mapping_events_path) if mapping_events_path else None,
        "object_text_index": str(object_index_path),
        "region_text_index": str(region_index_path),
        "visual_index": visual_index_path or None,
        "counts": dsg["metadata"]["counts"],
        "source_files": dsg["metadata"]["source_files"],
        "track_csv_used": bool(track_csv_path and track_csv_path.exists() and len(track_rows) > 0),
    }
    write_json(summary_path, summary)
    return summary


def build_qa_dsg(
    *,
    nav_contents: dict[str, Any],
    tracking_summary: dict[str, Any] | None = None,
    track_rows: list[dict[str, str]] | None = None,
    source_files: dict[str, str | None] | None = None,
    near_object_distance_m: float = DEFAULT_NEAR_OBJECT_DISTANCE_M,
) -> dict[str, Any]:
    tracking_summary = tracking_summary or {}
    track_rows = track_rows or []
    source_files = source_files or {}

    raw_waypoints = nav_contents.get("waypoints") if isinstance(nav_contents.get("waypoints"), list) else []
    raw_objects = nav_contents.get("objects") if isinstance(nav_contents.get("objects"), list) else []
    raw_topologies = nav_contents.get("topologies") if isinstance(nav_contents.get("topologies"), list) else []
    raw_regions = nav_contents.get("semantic_regions") if isinstance(nav_contents.get("semantic_regions"), list) else []
    raw_edges = nav_contents.get("edges") if isinstance(nav_contents.get("edges"), dict) else {}

    waypoints = build_waypoint_nodes(raw_waypoints, track_rows)
    observation_history = collect_observation_history(raw_waypoints)
    region_membership = build_region_membership(raw_regions, raw_topologies)
    objects = build_object_nodes(raw_objects, observation_history, region_membership)
    topologies = build_topology_nodes(raw_topologies, region_membership)
    semantic_regions = build_semantic_region_nodes(raw_regions, topologies)
    agent_node = build_agent_node(waypoints)
    edges = build_edges(
        raw_edges=raw_edges,
        waypoints=waypoints,
        objects=objects,
        topologies=topologies,
        semantic_regions=semantic_regions,
        near_object_distance_m=near_object_distance_m,
    )
    indexes = build_indexes(waypoints, objects, topologies, semantic_regions)

    counts = {
        "agents": 1,
        "waypoints": len(waypoints),
        "objects": len(objects),
        "topologies": len(topologies),
        "semantic_regions": len(semantic_regions),
        "edges": len(edges),
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "graph_kind": GRAPH_KIND,
        "generated_at": utc_now_iso(),
        "metadata": {
            "coordinate_frame": "zed_to_code",
            "source_kind": "nav_graph_contents_plus_object3d_tracking",
            "source_files": source_files,
            "counts": counts,
            "nav_graph_stats": nav_contents.get("stats", {}),
            "semantic_hierarchy": nav_contents.get("semantic_hierarchy", {}),
            "object3d_postprocess": tracking_summary.get("postprocess", {}),
            "object_near_distance_m": float(near_object_distance_m),
        },
        "layers": {
            "AGENTS": {"nodes": {"agent:robot": agent_node}},
            "WAYPOINTS": {"nodes": waypoints},
            "OBJECTS": {"nodes": objects},
            "TOPOLOGIES": {"nodes": topologies},
            "SEMANTIC_REGIONS": {"nodes": semantic_regions},
        },
        "edges": edges,
        "indexes": indexes,
    }


def build_waypoint_nodes(raw_waypoints: list[Any], track_rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    track_by_timestamp = {normalize_text(row.get("timestamp")): row for row in track_rows if normalize_text(row.get("timestamp"))}
    nodes: dict[str, dict[str, Any]] = {}
    for item in raw_waypoints:
        if not isinstance(item, dict):
            continue
        waypoint_id = normalize_text(item.get("waypoint_id"))
        if not waypoint_id:
            continue
        timestamp = normalize_text(item.get("timestamp")) or None
        observations = item.get("observations") if isinstance(item.get("observations"), list) else []
        observed_object_ids = unique_ordered(item.get("object_ids") if isinstance(item.get("object_ids"), list) else [])
        image = item.get("image") if isinstance(item.get("image"), dict) else None
        image_path_candidates: list[object] = [item.get("image_path")]
        if image:
            image_path_candidates.extend([image.get("path"), image.get("source_image_path")])
        image_path_candidates.extend(
            obs.get("image_path")
            for obs in observations
            if isinstance(obs, dict) and normalize_text(obs.get("image_path"))
        )
        image_paths = unique_ordered(image_path_candidates)
        track_row = track_by_timestamp.get(timestamp or "")
        online_payload = item.get("online") if isinstance(item.get("online"), dict) else {}
        slam_payload = item.get("slam") if isinstance(item.get("slam"), dict) else {}
        merged_slam = merge_dict_prefer_primary(
            {
                "slam_frame_id": as_int(online_payload.get("slam_frame_id")) or as_int(slam_payload.get("slam_frame_id")),
                "slam_timestamp_ns": as_int(online_payload.get("slam_timestamp_ns")) or as_int(slam_payload.get("slam_timestamp_ns")),
                "zed_frame_id": as_int(online_payload.get("zed_frame_id")) or as_int(slam_payload.get("zed_frame_id")),
                "jetson_timestamp_ns": as_int(online_payload.get("jetson_timestamp_ns")) or as_int(slam_payload.get("jetson_timestamp_ns")),
                "zed_image_timestamp_ns": as_int(online_payload.get("zed_image_timestamp_ns")) or as_int(slam_payload.get("zed_image_timestamp_ns")),
                "pose_source": normalize_text(online_payload.get("pose_source")) or normalize_text(slam_payload.get("pose_source")) or None,
                "sync_id": as_int(online_payload.get("sync_id")),
                "sensor_sequence_index": as_int(online_payload.get("sensor_sequence_index")),
                "asset_source_boundary": normalize_text(online_payload.get("asset_source_boundary")) or None,
            },
            {
                "slam_frame_id": as_int(track_row.get("slam_frame_id")) if track_row else None,
                "slam_timestamp_ns": as_int(track_row.get("slam_timestamp_ns")) if track_row else None,
                "zed_frame_id": as_int(track_row.get("zed_frame_id")) if track_row else None,
                "jetson_timestamp_ns": as_int(track_row.get("jetson_timestamp_ns")) if track_row else None,
                "zed_image_timestamp_ns": as_int(track_row.get("zed_image_timestamp_ns")) if track_row else None,
                "pose_source": normalize_text(track_row.get("pose_source")) if track_row else None,
                "sync_id": None,
                "sensor_sequence_index": None,
                "asset_source_boundary": None,
            },
        )
        nodes[waypoint_id] = {
            "id": waypoint_id,
            "layer": "WAYPOINTS",
            "frame_index": as_int(item.get("sequence_index")),
            "timestamp": timestamp,
            "position": as_vec3(item.get("position")),
            "rotation": as_vec4(item.get("rotation")),
            "topology_id": normalize_text(item.get("topology_id")) or None,
            "topology_key": normalize_text(item.get("topology_key")) or None,
            "observed_object_ids": observed_object_ids,
            "observation_count": as_int(item.get("observation_count")) or len(observations),
            "previous_waypoint_id": normalize_text(item.get("previous_waypoint_id")) or None,
            "next_waypoint_id": normalize_text(item.get("next_waypoint_id")) or None,
            "adjacent_waypoint_ids": unique_ordered(item.get("adjacent_waypoint_ids") if isinstance(item.get("adjacent_waypoint_ids"), list) else []),
            "image": image,
            "image_paths": image_paths,
            "source_path": normalize_text(item.get("source_path")) or None,
            "slam": merged_slam,
            "online": online_payload,
        }
    return nodes


def collect_observation_history(raw_waypoints: list[Any]) -> dict[str, list[dict[str, Any]]]:
    by_object: dict[str, list[dict[str, Any]]] = {}
    for waypoint in raw_waypoints:
        if not isinstance(waypoint, dict):
            continue
        waypoint_id = normalize_text(waypoint.get("waypoint_id"))
        frame_index = as_int(waypoint.get("sequence_index"))
        timestamp = normalize_text(waypoint.get("timestamp")) or None
        observations = waypoint.get("observations") if isinstance(waypoint.get("observations"), list) else []
        for obs in observations:
            if not isinstance(obs, dict):
                continue
            object_id = normalize_text(obs.get("object_id"))
            if not object_id:
                continue
            history_item = {
                "observation_id": normalize_text(obs.get("observation_id")) or None,
                "frame_id": frame_index,
                "waypoint_id": waypoint_id,
                "timestamp": timestamp,
                "class_name": normalize_text(obs.get("class_name")) or None,
                "confidence": as_float(obs.get("confidence")),
                "bbox_2d": obs.get("bbox") if isinstance(obs.get("bbox"), dict) else None,
                "depth": as_float(obs.get("depth")),
                "image_path": normalize_text(obs.get("image_path")) or None,
                "visual_candidate_id": normalize_text(obs.get("visual_candidate_id")) or None,
                "global_position": as_vec3(obs.get("global_position")),
                "object3d_track_id": normalize_text(obs.get("object3d_track_id")) or None,
                "global_position_method": normalize_text(obs.get("global_position_method")) or None,
                "support_point_count": as_int(obs.get("support_point_count")),
                "mask_area": as_int(obs.get("mask_area")),
                "bbox_3d_center": as_vec3(obs.get("bbox_3d_center")),
                "bbox_3d_extent": as_vec3(obs.get("bbox_3d_extent")),
                "estimation_metadata": obs.get("estimation_metadata") if isinstance(obs.get("estimation_metadata"), dict) else {},
            }
            by_object.setdefault(object_id, []).append(history_item)

    for history in by_object.values():
        history.sort(
            key=lambda item: (
                -1 if item.get("frame_id") is None else int(item["frame_id"]),
                normalize_text(item.get("timestamp")),
                normalize_text(item.get("observation_id")),
            )
        )
    return by_object


def build_region_membership(raw_regions: list[Any], raw_topologies: list[Any]) -> dict[str, dict[str, list[str]]]:
    topology_objects: dict[str, list[str]] = {}
    topology_waypoints: dict[str, list[str]] = {}
    for topology in raw_topologies:
        if not isinstance(topology, dict):
            continue
        topology_id = normalize_text(topology.get("topology_id"))
        if not topology_id:
            continue
        topology_objects[topology_id] = unique_ordered(topology.get("object_ids") if isinstance(topology.get("object_ids"), list) else [])
        topology_waypoints[topology_id] = unique_ordered(topology.get("waypoint_ids") if isinstance(topology.get("waypoint_ids"), list) else [])

    object_regions: dict[str, list[str]] = {}
    topology_regions: dict[str, list[str]] = {}
    region_objects: dict[str, list[str]] = {}
    region_waypoints: dict[str, list[str]] = {}
    for region in raw_regions:
        if not isinstance(region, dict):
            continue
        region_id = normalize_text(region.get("semantic_region_id"))
        if not region_id:
            continue
        topology_ids = unique_ordered(region.get("topology_ids") if isinstance(region.get("topology_ids"), list) else [])
        objects: list[str] = []
        waypoints: list[str] = []
        for topology_id in topology_ids:
            topology_regions.setdefault(topology_id, []).append(region_id)
            objects.extend(topology_objects.get(topology_id, []))
            waypoints.extend(topology_waypoints.get(topology_id, []))
        region_objects[region_id] = unique_ordered(objects)
        region_waypoints[region_id] = unique_ordered(waypoints)
        for object_id in region_objects[region_id]:
            object_regions.setdefault(object_id, []).append(region_id)

    return {
        "object_regions": {key: unique_ordered(value) for key, value in object_regions.items()},
        "topology_regions": {key: unique_ordered(value) for key, value in topology_regions.items()},
        "region_objects": region_objects,
        "region_waypoints": region_waypoints,
    }


def build_object_nodes(
    raw_objects: list[Any],
    observation_history: dict[str, list[dict[str, Any]]],
    region_membership: dict[str, dict[str, list[str]]],
) -> dict[str, dict[str, Any]]:
    nodes: dict[str, dict[str, Any]] = {}
    object_regions = region_membership.get("object_regions", {})
    for item in raw_objects:
        if not isinstance(item, dict):
            continue
        object_id = normalize_text(item.get("object_id"))
        if not object_id:
            continue
        class_name = normalize_text(item.get("class_name")) or "unknown"
        topology_id = normalize_text(item.get("topology_id")) or None
        history = observation_history.get(object_id, [])
        frame_ids = [
            int(obs["frame_id"])
            for obs in history
            if obs.get("frame_id") is not None
        ]
        timestamps = unique_ordered([obs.get("timestamp") for obs in history if obs.get("timestamp")])
        waypoint_ids = unique_ordered(item.get("waypoint_ids") if isinstance(item.get("waypoint_ids"), list) else [])
        if not waypoint_ids:
            waypoint_ids = unique_ordered([obs.get("waypoint_id") for obs in history])
        motion_state = normalize_text(item.get("motion_state")) or None
        nodes[object_id] = {
            "id": object_id,
            "layer": "OBJECTS",
            "class_name": class_name,
            "display_name": class_name,
            "description": build_object_description(
                class_name=class_name,
                topology_key=topology_id,
                observation_count=as_int(item.get("observation_count")) or len(history),
                motion_state=motion_state,
            ),
            "position": as_vec3(item.get("centroid")),
            "bbox_3d": {
                "center": as_vec3(item.get("bbox_3d_center")),
                "extent": as_vec3(item.get("bbox_3d_extent")),
                "corners": item.get("bbox_3d_corners") if isinstance(item.get("bbox_3d_corners"), list) else [],
            },
            "semantic": {
                "class_votes": item.get("class_votes") if isinstance(item.get("class_votes"), dict) else {class_name: as_int(item.get("observation_count")) or len(history) or 1},
                "mean_confidence": as_float(item.get("mean_confidence")),
                "aliases": unique_ordered([class_name, normalize_text(item.get("object3d_track_id"))]),
            },
            "temporal_history": {
                "frame_ids": sorted(set(frame_ids)),
                "timestamps": timestamps,
                "first_seen_frame": as_int(item.get("object3d_first_seen_frame_index")) if item.get("object3d_first_seen_frame_index") is not None else (min(frame_ids) if frame_ids else None),
                "last_seen_frame": as_int(item.get("object3d_last_seen_frame_index")) if item.get("object3d_last_seen_frame_index") is not None else (max(frame_ids) if frame_ids else None),
                "observation_count": as_int(item.get("object3d_observed_frame_count")) or as_int(item.get("observation_count")) or len(history),
                "first_seen_timestamp": normalize_text(item.get("object3d_first_seen_timestamp")) or normalize_text(item.get("first_seen")) or (timestamps[0] if timestamps else None),
                "last_seen_timestamp": normalize_text(item.get("object3d_last_seen_timestamp")) or normalize_text(item.get("last_seen")) or (timestamps[-1] if timestamps else None),
                "duration_s": as_float(item.get("object3d_observed_duration_s")),
                "observation_rate": as_float(item.get("object3d_observation_rate")),
            },
            "observation_history": history,
            "relations": {
                "topology_id": topology_id,
                "region_ids": unique_ordered(object_regions.get(object_id, [])),
                "waypoint_ids": waypoint_ids,
            },
            "state": {
                "motion_state": motion_state,
                "motion_reason": normalize_text(item.get("motion_reason")) or None,
                "motion_metrics": item.get("motion_metrics") if isinstance(item.get("motion_metrics"), dict) else {},
                "lifecycle_state": normalize_text(item.get("object3d_lifecycle_state")) or "active",
                "removed": False,
                "nav_candidate": bool(item.get("nav_candidate", True)),
                "is_dynamic": bool(item.get("is_dynamic", False)),
            },
            "quality": {
                "mean_depth": as_float(item.get("mean_depth")),
                "mean_support_point_count": as_float(item.get("mean_support_point_count")),
                "latest_support_point_count": as_int(item.get("latest_support_point_count")),
                "mean_mask_area": as_float(item.get("mean_mask_area")),
                "latest_mask_area": as_int(item.get("latest_mask_area")),
                "global_position_method": normalize_text(item.get("global_position_method")) or None,
            },
            "features": {
                "text_embedding_id": object_id,
                "clip_feature_id": None,
            },
            "images": item.get("images") if isinstance(item.get("images"), dict) else {"items": []},
            "provenance": {
                "object3d_track_id": normalize_text(item.get("object3d_track_id")) or None,
                "sample_image_path": normalize_text(item.get("sample_image_path")) or None,
                "global_points_sample": item.get("global_points_sample") if isinstance(item.get("global_points_sample"), list) else [],
                "estimation_metadata": item.get("estimation_metadata") if isinstance(item.get("estimation_metadata"), dict) else {},
            },
        }
    return nodes


def build_topology_nodes(
    raw_topologies: list[Any],
    region_membership: dict[str, dict[str, list[str]]],
) -> dict[str, dict[str, Any]]:
    topology_regions = region_membership.get("topology_regions", {})
    nodes: dict[str, dict[str, Any]] = {}
    for item in raw_topologies:
        if not isinstance(item, dict):
            continue
        topology_id = normalize_text(item.get("topology_id"))
        if not topology_id:
            continue
        object_name_counts = item.get("object_name_counts") if isinstance(item.get("object_name_counts"), dict) else {}
        nodes[topology_id] = {
            "id": topology_id,
            "layer": "TOPOLOGIES",
            "label": normalize_text(item.get("label")) or normalize_text(item.get("topology_key")) or topology_id,
            "topology_key": normalize_text(item.get("topology_key")) or None,
            "description": build_topology_description(item),
            "centroid": as_vec3(item.get("centroid")),
            "waypoint_ids": unique_ordered(item.get("waypoint_ids") if isinstance(item.get("waypoint_ids"), list) else []),
            "object_ids": unique_ordered(item.get("object_ids") if isinstance(item.get("object_ids"), list) else []),
            "region_ids": unique_ordered(topology_regions.get(topology_id, [])),
            "lifecycle": {
                "state": normalize_text(item.get("lifecycle_state")) or "stable",
                "stable_min_waypoints": as_int(item.get("stable_min_waypoints")),
            },
            "object_name_counts": object_name_counts,
            "semantic_region_path": unique_ordered(item.get("semantic_region_path") if isinstance(item.get("semantic_region_path"), list) else []),
            "visual_place_type": normalize_text(item.get("topology_place_type")) or None,
            "visual_summary_zh": normalize_text(item.get("topology_visual_summary_zh")) or None,
            "scene_keywords": unique_ordered(item.get("topology_scene_keywords") if isinstance(item.get("topology_scene_keywords"), list) else []),
            "caption_images": unique_ordered(item.get("topology_caption_images") if isinstance(item.get("topology_caption_images"), list) else []),
            "topology_caption": item.get("topology_caption") if isinstance(item.get("topology_caption"), dict) else {},
            "first_seen": normalize_text(item.get("first_seen")) or None,
            "last_seen": normalize_text(item.get("last_seen")) or None,
            "nav_object_names": unique_ordered(item.get("nav_object_names") if isinstance(item.get("nav_object_names"), list) else []),
            "dynamic_object_names": unique_ordered(item.get("dynamic_object_names") if isinstance(item.get("dynamic_object_names"), list) else []),
            "images": item.get("images") if isinstance(item.get("images"), dict) else {"items": []},
        }
    return nodes


def build_semantic_region_nodes(
    raw_regions: list[Any],
    topologies: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    children_by_parent: dict[str, list[str]] = {}
    for item in raw_regions:
        if not isinstance(item, dict):
            continue
        region_id = normalize_text(item.get("semantic_region_id"))
        parent_id = normalize_text(item.get("parent_semantic_region_id"))
        if region_id and parent_id:
            children_by_parent.setdefault(parent_id, []).append(region_id)

    nodes: dict[str, dict[str, Any]] = {}
    for item in raw_regions:
        if not isinstance(item, dict):
            continue
        region_id = normalize_text(item.get("semantic_region_id"))
        if not region_id:
            continue
        topology_ids = unique_ordered(item.get("topology_ids") if isinstance(item.get("topology_ids"), list) else [])
        object_ids: list[str] = []
        waypoint_ids: list[str] = []
        for topology_id in topology_ids:
            topology = topologies.get(topology_id, {})
            object_ids.extend(topology.get("object_ids", []) if isinstance(topology.get("object_ids"), list) else [])
            waypoint_ids.extend(topology.get("waypoint_ids", []) if isinstance(topology.get("waypoint_ids"), list) else [])
        nodes[region_id] = {
            "id": region_id,
            "layer": "SEMANTIC_REGIONS",
            "semantic_level": as_int(item.get("semantic_level")),
            "name": normalize_text(item.get("region_name")) or normalize_text(item.get("label")) or region_id,
            "summary": normalize_text(item.get("region_summary")) or None,
            "centroid": as_vec3(item.get("centroid")),
            "topology_ids": topology_ids,
            "waypoint_ids": unique_ordered(waypoint_ids),
            "object_ids": unique_ordered(object_ids),
            "object_name_counts": item.get("object_name_counts") if isinstance(item.get("object_name_counts"), dict) else {},
            "parent_region_id": normalize_text(item.get("parent_semantic_region_id")) or None,
            "child_region_ids": unique_ordered(children_by_parent.get(region_id, [])),
            "child_topology_ids": unique_ordered(item.get("child_topology_ids") if isinstance(item.get("child_topology_ids"), list) else []),
            "child_ids": unique_ordered(item.get("child_ids") if isinstance(item.get("child_ids"), list) else []),
            "llm_reasoning_brief": normalize_text(item.get("llm_reasoning_brief")) or None,
            "clustering_method": normalize_text(item.get("clustering_method")) or None,
            "source_caption_summaries": unique_ordered(item.get("source_caption_summaries") if isinstance(item.get("source_caption_summaries"), list) else []),
            "scene_keywords": unique_ordered(item.get("scene_keywords") if isinstance(item.get("scene_keywords"), list) else []),
        }
    return nodes


def build_agent_node(waypoints: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ordered = sorted(
        waypoints.values(),
        key=lambda item: (
            -1 if item.get("frame_index") is None else int(item["frame_index"]),
            normalize_text(item.get("timestamp")),
            normalize_text(item.get("id")),
        ),
    )
    trajectory = []
    for waypoint in ordered:
        image_paths = waypoint.get("image_paths") if isinstance(waypoint.get("image_paths"), list) else []
        image = waypoint.get("image") if isinstance(waypoint.get("image"), dict) else {}
        primary_image_path = normalize_text(image.get("path")) if isinstance(image, dict) else ""
        trajectory.append(
            {
                "frame_id": waypoint.get("frame_index"),
                "timestamp": waypoint.get("timestamp"),
                "position": waypoint.get("position"),
                "rotation": waypoint.get("rotation"),
                "waypoint_id": waypoint.get("id"),
                "visible_object_ids": waypoint.get("observed_object_ids", []),
                "image_path": primary_image_path or (image_paths[0] if image_paths else None),
            }
        )
    return {
        "id": "agent:robot",
        "layer": "AGENTS",
        "label": "robot",
        "trajectory": trajectory,
    }


def build_edges(
    *,
    raw_edges: dict[str, Any],
    waypoints: dict[str, dict[str, Any]],
    objects: dict[str, dict[str, Any]],
    topologies: dict[str, dict[str, Any]],
    semantic_regions: dict[str, dict[str, Any]],
    near_object_distance_m: float,
) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []

    for waypoint in waypoints.values():
        edges.append(
            {
                "source": "agent:robot",
                "target": waypoint["id"],
                "type": "agent_at_waypoint",
                "timestamp": waypoint.get("timestamp"),
                "frame_index": waypoint.get("frame_index"),
                "provenance": "derived_from_waypoint_sequence",
            }
        )

    for item in raw_edges.get("topology_waypoint", []) if isinstance(raw_edges.get("topology_waypoint"), list) else []:
        if not isinstance(item, dict):
            continue
        edges.append(
            {
                "source": normalize_text(item.get("topology_id")),
                "target": normalize_text(item.get("waypoint_id")),
                "type": "topology_contains_waypoint",
                "relation": normalize_text(item.get("relation")) or None,
                "provenance": "nav_graph",
            }
        )

    for item in raw_edges.get("waypoint_waypoint", []) if isinstance(raw_edges.get("waypoint_waypoint"), list) else []:
        if not isinstance(item, dict):
            continue
        edges.append(
            {
                "source": normalize_text(item.get("source_waypoint_id")),
                "target": normalize_text(item.get("target_waypoint_id")),
                "type": "waypoint_adjacent_waypoint",
                "relation": normalize_text(item.get("relation")) or None,
                "distance": as_float(item.get("distance")),
                "weight": as_float(item.get("weight")),
                "traversable": bool(item.get("traversable")),
                "provenance": "nav_graph",
            }
        )

    for item in raw_edges.get("waypoint_object", []) if isinstance(raw_edges.get("waypoint_object"), list) else []:
        if not isinstance(item, dict):
            continue
        edges.append(
            {
                "source": normalize_text(item.get("waypoint_id")),
                "target": normalize_text(item.get("object_id")),
                "type": "waypoint_observes_object",
                "relation": normalize_text(item.get("relation")) or None,
                "observation_count": as_int(item.get("observation_count")),
                "mean_confidence": as_float(item.get("mean_confidence")),
                "mean_depth": as_float(item.get("mean_depth")),
                "first_seen": normalize_text(item.get("first_seen")) or None,
                "last_seen": normalize_text(item.get("last_seen")) or None,
                "provenance": "nav_graph",
            }
        )

    for item in raw_edges.get("semantic_topology", []) if isinstance(raw_edges.get("semantic_topology"), list) else []:
        if not isinstance(item, dict):
            continue
        edges.append(
            {
                "source": normalize_text(item.get("semantic_region_id")),
                "target": normalize_text(item.get("topology_id")),
                "type": "region_contains_topology",
                "relation": normalize_text(item.get("relation")) or None,
                "semantic_level": as_int(item.get("semantic_level")),
                "provenance": "nav_graph",
            }
        )

    for item in raw_edges.get("semantic_region", []) if isinstance(raw_edges.get("semantic_region"), list) else []:
        if not isinstance(item, dict):
            continue
        edges.append(
            {
                "source": normalize_text(item.get("parent_semantic_region_id")),
                "target": normalize_text(item.get("child_semantic_region_id")),
                "type": "region_contains_region",
                "relation": normalize_text(item.get("relation")) or None,
                "semantic_level": as_int(item.get("semantic_level")),
                "provenance": "nav_graph",
            }
        )

    for topology in topologies.values():
        topology_id = topology["id"]
        for object_id in topology.get("object_ids", []):
            if object_id in objects:
                edges.append(
                    {
                        "source": topology_id,
                        "target": object_id,
                        "type": "topology_contains_object",
                        "provenance": "derived_from_topology_object_summary",
                    }
                )

    for region in semantic_regions.values():
        region_id = region["id"]
        for object_id in region.get("object_ids", []):
            if object_id in objects:
                edges.append(
                    {
                        "source": region_id,
                        "target": object_id,
                        "type": "region_contains_object",
                        "provenance": "derived_from_region_topology_membership",
                    }
                )

    edges.extend(build_object_near_edges(objects, near_object_distance_m))
    return [edge for edge in edges if normalize_text(edge.get("source")) and normalize_text(edge.get("target"))]


def build_object_near_edges(
    objects: dict[str, dict[str, Any]],
    near_object_distance_m: float,
) -> list[dict[str, Any]]:
    object_items = sorted(objects.items())
    edges: list[dict[str, Any]] = []
    threshold = max(0.0, float(near_object_distance_m))
    if threshold <= 0.0:
        return edges
    for index, (left_id, left) in enumerate(object_items):
        left_pos = as_vec3(left.get("position"))
        if left_pos is None:
            continue
        for right_id, right in object_items[index + 1 :]:
            right_pos = as_vec3(right.get("position"))
            if right_pos is None:
                continue
            distance = math.sqrt(sum((left_pos[axis] - right_pos[axis]) ** 2 for axis in range(3)))
            if distance > threshold:
                continue
            edges.append(
                {
                    "source": left_id,
                    "target": right_id,
                    "type": "object_near_object",
                    "distance_m": distance,
                    "threshold_m": threshold,
                    "provenance": "derived_from_object_centroids",
                }
            )
    return edges


def build_indexes(
    waypoints: dict[str, dict[str, Any]],
    objects: dict[str, dict[str, Any]],
    topologies: dict[str, dict[str, Any]],
    semantic_regions: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    objects_by_class: dict[str, list[str]] = {}
    objects_by_region: dict[str, list[str]] = {}
    objects_by_topology: dict[str, list[str]] = {}
    objects_by_waypoint: dict[str, list[str]] = {}
    waypoints_by_topology: dict[str, list[str]] = {}
    regions_by_name: dict[str, list[str]] = {}
    images_by_node: dict[str, list[str]] = {}

    for object_id, obj in objects.items():
        class_name = normalize_text(obj.get("class_name")).lower()
        if class_name:
            objects_by_class.setdefault(class_name, []).append(object_id)
        relations = obj.get("relations") if isinstance(obj.get("relations"), dict) else {}
        topology_id = normalize_text(relations.get("topology_id"))
        if topology_id:
            objects_by_topology.setdefault(topology_id, []).append(object_id)
        for region_id in relations.get("region_ids", []) if isinstance(relations.get("region_ids"), list) else []:
            objects_by_region.setdefault(region_id, []).append(object_id)
        for waypoint_id in relations.get("waypoint_ids", []) if isinstance(relations.get("waypoint_ids"), list) else []:
            objects_by_waypoint.setdefault(waypoint_id, []).append(object_id)
        image_ids = extract_image_ids(obj.get("images"))
        if image_ids:
            images_by_node[object_id] = image_ids

    for waypoint_id, waypoint in waypoints.items():
        topology_id = normalize_text(waypoint.get("topology_id"))
        if topology_id:
            waypoints_by_topology.setdefault(topology_id, []).append(waypoint_id)
        image_ids = extract_image_ids(waypoint.get("image"))
        if image_ids:
            images_by_node[waypoint_id] = image_ids

    for topology_id, topology in topologies.items():
        image_ids = extract_image_ids(topology.get("images"))
        if image_ids:
            images_by_node[topology_id] = image_ids

    for region_id, region in semantic_regions.items():
        name = normalize_text(region.get("name")).lower()
        if name:
            regions_by_name.setdefault(name, []).append(region_id)

    return {
        "object_by_id": sorted(objects),
        "waypoint_by_id": sorted(waypoints),
        "topology_by_id": sorted(topologies),
        "semantic_region_by_id": sorted(semantic_regions),
        "objects_by_class": sort_index_map(objects_by_class),
        "objects_by_region": sort_index_map(objects_by_region),
        "objects_by_topology": sort_index_map(objects_by_topology),
        "objects_by_waypoint": sort_index_map(objects_by_waypoint),
        "waypoints_by_topology": sort_index_map(waypoints_by_topology),
        "regions_by_name": sort_index_map(regions_by_name),
        "images_by_node": sort_index_map(images_by_node),
        "embedding_index": {
            "object_embedding_file": None,
            "region_embedding_file": None,
            "status": "text_index_only",
        },
    }


def extract_image_ids(value: object) -> list[str]:
    if not isinstance(value, dict):
        return []
    if normalize_text(value.get("image_id")):
        return [normalize_text(value.get("image_id"))]
    items = value.get("items")
    if not isinstance(items, list):
        return []
    return unique_ordered(
        [
            item.get("image_id")
            for item in items
            if isinstance(item, dict) and normalize_text(item.get("image_id"))
        ]
    )


def sort_index_map(index_map: dict[str, list[str]]) -> dict[str, list[str]]:
    return {key: sorted(unique_ordered(values)) for key, values in sorted(index_map.items())}


def build_object_text_index(dsg: dict[str, Any]) -> list[dict[str, Any]]:
    objects = dsg.get("layers", {}).get("OBJECTS", {}).get("nodes", {})
    if not isinstance(objects, dict):
        return []
    items = []
    for object_id, obj in sorted(objects.items()):
        if not isinstance(obj, dict):
            continue
        text = build_object_retrieval_text(obj)
        items.append(
            {
                "id": object_id,
                "layer": "OBJECTS",
                "class_name": obj.get("class_name"),
                "text": text,
                "position": obj.get("position"),
                "region_ids": obj.get("relations", {}).get("region_ids", []) if isinstance(obj.get("relations"), dict) else [],
                "topology_id": obj.get("relations", {}).get("topology_id") if isinstance(obj.get("relations"), dict) else None,
            }
        )
    return items


def build_region_text_index(dsg: dict[str, Any]) -> list[dict[str, Any]]:
    regions = dsg.get("layers", {}).get("SEMANTIC_REGIONS", {}).get("nodes", {})
    topologies = dsg.get("layers", {}).get("TOPOLOGIES", {}).get("nodes", {})
    items = []
    if isinstance(regions, dict):
        for region_id, region in sorted(regions.items()):
            if not isinstance(region, dict):
                continue
            text = " ".join(
                item
                for item in [
                    normalize_text(region.get("name")),
                    normalize_text(region.get("summary")),
                    " ".join(region.get("object_name_counts", {}).keys()) if isinstance(region.get("object_name_counts"), dict) else "",
                ]
                if item
            )
            items.append(
                {
                    "id": region_id,
                    "layer": "SEMANTIC_REGIONS",
                    "name": region.get("name"),
                    "text": text,
                    "centroid": region.get("centroid"),
                    "object_ids": region.get("object_ids", []),
                    "topology_ids": region.get("topology_ids", []),
                }
            )
    if isinstance(topologies, dict):
        for topology_id, topology in sorted(topologies.items()):
            if not isinstance(topology, dict):
                continue
            text = " ".join(
                item
                for item in [
                    normalize_text(topology.get("label")),
                    normalize_text(topology.get("description")),
                    " ".join(topology.get("object_name_counts", {}).keys()) if isinstance(topology.get("object_name_counts"), dict) else "",
                ]
                if item
            )
            items.append(
                {
                    "id": topology_id,
                    "layer": "TOPOLOGIES",
                    "name": topology.get("label"),
                    "text": text,
                    "centroid": topology.get("centroid"),
                    "object_ids": topology.get("object_ids", []),
                    "topology_ids": [topology_id],
                }
            )
    return items


def build_object_retrieval_text(obj: dict[str, Any]) -> str:
    parts = [
        normalize_text(obj.get("display_name")),
        normalize_text(obj.get("class_name")),
        normalize_text(obj.get("description")),
        normalize_text(obj.get("state", {}).get("motion_state")) if isinstance(obj.get("state"), dict) else "",
        normalize_text(obj.get("state", {}).get("lifecycle_state")) if isinstance(obj.get("state"), dict) else "",
    ]
    semantic = obj.get("semantic") if isinstance(obj.get("semantic"), dict) else {}
    aliases = semantic.get("aliases") if isinstance(semantic.get("aliases"), list) else []
    parts.extend(normalize_text(alias) for alias in aliases)
    return " ".join(part for part in parts if part)


def build_object_description(
    *,
    class_name: str,
    topology_key: object,
    observation_count: int,
    motion_state: object,
) -> str:
    pieces = [class_name or "object"]
    topology_text = normalize_text(topology_key)
    if topology_text:
        pieces.append(f"in {topology_text}")
    if observation_count:
        pieces.append(f"observed {int(observation_count)} times")
    motion_text = normalize_text(motion_state)
    if motion_text:
        pieces.append(f"motion state {motion_text}")
    return ", ".join(pieces)


def build_topology_description(topology: dict[str, Any]) -> str:
    label = normalize_text(topology.get("label")) or normalize_text(topology.get("topology_key")) or "topology"
    object_counts = topology.get("object_name_counts") if isinstance(topology.get("object_name_counts"), dict) else {}
    lifecycle_state = normalize_text(topology.get("lifecycle_state"))
    if object_counts:
        top_names = ", ".join(f"{name} x{count}" for name, count in sorted(object_counts.items())[:5])
        suffix = f" ({lifecycle_state})" if lifecycle_state else ""
        return f"{label}{suffix} containing {top_names}"
    suffix = f" ({lifecycle_state})" if lifecycle_state else ""
    return f"{label}{suffix} with no stable object summary"
