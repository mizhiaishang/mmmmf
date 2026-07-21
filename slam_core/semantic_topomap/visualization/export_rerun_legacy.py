#!/usr/bin/env python3
"""Export an offline Rerun replay for cuVSLAM point cloud + semantic topology construction."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


RESULT_DIR = Path("/home/zyf/code_made/result/semantic_graphs_dataset_test3_foreground_filter_full")
DATASET_ROOT = Path("/home/zyf/code_made/core_content/dataset_test3_cuvslam")
CUVSLAM_DIR = Path("/home/zyf/imu/cuvslam/results/dataset_test3_zed_svo2_pointcloud_replay")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=RESULT_DIR)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--cuvslam-dir", type=Path, default=CUVSLAM_DIR)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-frames", type=int, default=-1)
    parser.add_argument("--cloud-points", type=int, default=0, help="Final cuVSLAM landmark count limit; <=0 keeps all points")
    parser.add_argument("--image-width", type=int, default=640)
    parser.add_argument("--include-removed", action="store_true")
    parser.add_argument("--grow-pointcloud", action="store_true", help="Accumulate cuVSLAM landmark snapshots over time")
    parser.add_argument(
        "--grow-final-cloud-by-trajectory",
        action="store_true",
        help="Reveal final cuVSLAM landmarks progressively by nearest trajectory progress instead of sparse snapshot landmarks",
    )
    parser.add_argument(
        "--show-full-cuvslam-trajectory",
        action="store_true",
        help="Also show the complete cuVSLAM trajectory as a static global reference",
    )
    parser.add_argument(
        "--show-static-cuvslam-cloud-reference",
        action="store_true",
        help="Show final cuVSLAM landmarks as a faint static reference even when grow-pointcloud is enabled",
    )
    parser.add_argument("--max-growing-cloud-points", type=int, default=0, help="Growing point cloud limit; <=0 keeps all accumulated points")
    parser.add_argument(
        "--cuvslam-frame-stride",
        type=int,
        default=1,
        help="Visualize one cuVSLAM replay frame every N frames, while always preserving frames needed by semantic records",
    )
    parser.add_argument("--final-cloud-reveal-radius", type=float, default=2.5)
    parser.add_argument("--cloud-color", default="255,255,255", help="RGB color for cuVSLAM points")
    parser.add_argument("--cloud-radius", type=float, default=0.035, help="Radius for cuVSLAM point visualization")
    parser.add_argument("--cloud-secondary-color", default="", help="Optional second RGB point color for contrast")
    parser.add_argument("--cloud-secondary-radius", type=float, default=0.018)
    parser.add_argument("--show-hierarchy", action="store_true", help="Show topology and semantic-region nodes above the map")
    parser.add_argument("--black-background", action="store_true", help="Use a solid black Rerun Spatial3D background")
    parser.add_argument("--object-label-mode", choices=["none", "centers", "boxes", "both"], default="none")
    parser.add_argument("--show-removed-labels", action="store_true")
    parser.add_argument("--hierarchy-label-color-mode", choices=["bright", "class"], default="bright")
    parser.add_argument("--topology-z", type=float, default=4.5)
    parser.add_argument("--semantic-level-z-step", type=float, default=2.0)
    return parser.parse_args()


def vec3(value) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    try:
        out = [float(value[0]), float(value[1]), float(value[2])]
    except Exception:
        return None
    return out if all(math.isfinite(v) for v in out) else None


def zed_to_code(point) -> list[float]:
    x, y, z = [float(v) for v in point]
    return [x, z, -y]


def sample_list(items: list, limit: int) -> list:
    if limit <= 0 or len(items) <= limit:
        return items
    step = max(1, len(items) // limit)
    return items[::step][:limit]


def _last_number(value: object) -> str:
    text = str(value or "")
    parts = []
    current = []
    for char in text:
        if char.isdigit():
            current.append(char)
        elif current:
            parts.append("".join(current))
            current = []
    if current:
        parts.append("".join(current))
    return parts[-1] if parts else ""


def topology_display_label(topology_id: object, label: object) -> str:
    number = _last_number(label) or _last_number(topology_id)
    if number:
        return f"T{number}"
    text = str(label or topology_id or "topology")
    text = "".join(char if char.isascii() and char.isalnum() else "_" for char in text)
    text = "_".join(part for part in text.split("_") if part)
    return f"T:{text[:10] or 'node'}"


def semantic_display_label(region_id: object, level: int) -> str:
    number = _last_number(region_id)
    if int(level) >= 3:
        return "L3-Root"
    return f"L{int(level)}-R{number or 'X'}"


def read_ply(path: Path, limit: int) -> list[list[float]]:
    points = []
    if not path.exists():
        return points
    header = True
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if header:
                if line == "end_header":
                    header = False
                continue
            parts = line.split()
            if len(parts) >= 3:
                p = vec3(parts[:3])
                if p is not None:
                    points.append(zed_to_code(p))
    return sample_list(points, limit)


def select_replay_rows(rows: list[dict], records: list[dict], stride: int) -> tuple[list[dict], set[int]]:
    if not rows:
        return [], set()
    stride = max(1, int(stride))
    if stride <= 1:
        semantic_frame_ids = {
            frame_id
            for frame_id in (int_or_none(record.get("slam_frame_id")) for record in records)
            if frame_id is not None
        }
        return list(rows), semantic_frame_ids

    semantic_frame_ids = {
        frame_id
        for frame_id in (int_or_none(record.get("slam_frame_id")) for record in records)
        if frame_id is not None
    }
    first_frame_id = int(rows[0].get("frame_id") or 0)
    selected: list[dict] = []
    selected_frame_ids: set[int] = set()
    for index, row in enumerate(rows):
        frame_id = int(row.get("frame_id") or 0)
        keep = (
            index == 0
            or index == len(rows) - 1
            or frame_id in semantic_frame_ids
            or ((frame_id - first_frame_id) % stride == 0)
        )
        if not keep or frame_id in selected_frame_ids:
            continue
        selected.append(row)
        selected_frame_ids.add(frame_id)
    return selected, semantic_frame_ids


def read_cuvslam_trajectory(path: Path) -> list[list[float]]:
    points = []
    if not path.exists():
        return points
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                points.append(zed_to_code([row["tx"], row["ty"], row["tz"]]))
            except Exception:
                pass
    return points


def read_cuvslam_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    basis = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                frame_id = int(row["frame_id"])
                timestamp_ns = int(row["timestamp_ns"])
                position = zed_to_code([row["tx"], row["ty"], row["tz"]])
                quat = np.array([float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])], dtype=np.float64)
                rotation = Rotation.from_matrix(basis @ Rotation.from_quat(quat).as_matrix() @ basis.T)
            except Exception:
                continue
            rows.append(
                {
                    "frame_id": frame_id,
                    "timestamp_ns": timestamp_ns,
                    "position": position,
                    "rotation": rotation,
                }
            )
    return rows


def read_cuvslam_poses(path: Path) -> dict[int, tuple[np.ndarray, Rotation]]:
    poses: dict[int, tuple[np.ndarray, Rotation]] = {}
    if not path.exists():
        return poses
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                frame_id = int(row["frame_id"])
                position = np.array(zed_to_code([row["tx"], row["ty"], row["tz"]]), dtype=np.float64)
                quat = np.array([float(row["qx"]), float(row["qy"]), float(row["qz"]), float(row["qw"])], dtype=np.float64)
                basis = np.array(
                    [
                        [1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [0.0, -1.0, 0.0],
                    ],
                    dtype=np.float64,
                )
                rotation = Rotation.from_matrix(basis @ Rotation.from_quat(quat).as_matrix() @ basis.T)
                poses[frame_id] = (position, rotation)
            except Exception:
                continue
    return poses


def read_replay_snapshots(path: Path) -> list[dict]:
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("snapshots", []))


def color_for_label(label: str) -> list[int]:
    h = 0
    for ch in label:
        h = (h * 31 + ord(ch)) % 360
    # Small HSV to RGB helper with vivid but not neon colors.
    c = 0.82
    x = c * (1 - abs((h / 60) % 2 - 1))
    m = 0.16
    if h < 60:
        rgb = (c, x, 0)
    elif h < 120:
        rgb = (x, c, 0)
    elif h < 180:
        rgb = (0, c, x)
    elif h < 240:
        rgb = (0, x, c)
    elif h < 300:
        rgb = (x, 0, c)
    else:
        rgb = (c, 0, x)
    return [int((v + m) * 255) for v in rgb]


def parse_rgb(text: str) -> list[int]:
    try:
        values = [int(float(v.strip())) for v in text.split(",")]
    except Exception:
        return [255, 255, 255]
    if len(values) != 3:
        return [255, 255, 255]
    return [max(0, min(255, v)) for v in values]


def int_or_none(value: object) -> int | None:
    try:
        if value is None or str(value) == "":
            return None
        return int(float(value))
    except Exception:
        return None


def elevated(point: list[float], z: float) -> list[float]:
    return [float(point[0]), float(point[1]), float(z)]


def draw_boxes_on_image(image: np.ndarray, observations: list[dict]) -> np.ndarray:
    out = image.copy()
    for obs in observations:
        bbox = obs.get("bbox") or {}
        try:
            x1, y1, x2, y2 = [int(round(float(bbox[k]))) for k in ["x1", "y1", "x2", "y2"]]
        except Exception:
            continue
        label = str(obs.get("class_name", "object"))
        color = color_for_label(label)
        cv2.rectangle(out, (x1, y1), (x2, y2), tuple(int(c) for c in color[::-1]), 2)
        text = f"{label} {float(obs.get('confidence') or 0.0):.2f}"
        cv2.putText(out, text, (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, tuple(int(c) for c in color[::-1]), 2)
    return out


def normalize_object(item: dict, removed: bool = False) -> dict | None:
    center = vec3(item.get("bbox_3d_center")) or vec3(item.get("centroid"))
    extent = vec3(item.get("bbox_3d_extent"))
    if center is None or extent is None:
        return None
    return {
        "id": str(item.get("object_id", "")),
        "track": str(item.get("object3d_track_id") or item.get("object_id", "")),
        "class": str(item.get("class_name") or item.get("dominant_class_name") or "object"),
        "center": center,
        "extent": extent,
        "obs": int(item.get("observation_count") or item.get("observations_count") or 0),
        "wp": int(item.get("waypoint_count") or 0),
        "conf": float(item.get("mean_confidence") or 0.0),
        "first": item.get("object3d_first_seen_frame_index"),
        "last": item.get("object3d_last_seen_frame_index"),
        "life": str(item.get("object3d_lifecycle_state", "")),
        "removed": bool(removed),
    }


def load_payload(result_dir: Path) -> tuple[dict, dict, list[dict], list[dict], list[dict]]:
    contents = json.loads((result_dir / "nav_graph_contents.json").read_text(encoding="utf-8"))
    tracking = json.loads((result_dir / "object3d_tracking_summary.json").read_text(encoding="utf-8"))
    stats = json.loads((result_dir / "nav_graph_stats.json").read_text(encoding="utf-8"))
    objects = [obj for obj in (normalize_object(item) for item in contents.get("objects", [])) if obj]
    removed = [obj for obj in (normalize_object(item, True) for item in tracking.get("removed_objects", [])) if obj]
    return contents, stats, objects, removed, tracking.get("objects", [])


def load_mapping_events(result_dir: Path) -> list[dict]:
    path = result_dir / "qa_dsg" / "mapping_events.jsonl"
    if not path.exists():
        return []
    events: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            raw = raw.strip()
            if not raw:
                continue
            try:
                payload = json.loads(raw)
            except Exception:
                continue
            if str(payload.get("event_type") or "") != "frame_processed":
                continue
            events.append(payload)
    events.sort(
        key=lambda item: (
            int(item.get("frame_index") or 0),
            str(item.get("timestamp") or ""),
        )
    )
    return events


def build_hierarchy(contents: dict, topology_z: float, semantic_step: float) -> tuple[dict, dict, list[dict], dict, dict]:
    waypoints_by_id = {str(w.get("waypoint_id")): w for w in contents.get("waypoints", [])}
    objects_by_id = {str(o.get("object_id")): o for o in contents.get("objects", [])}
    topology_nodes = {}
    semantic_nodes = {}
    hierarchy_edges = []
    waypoint_positions: dict[str, list[float]] = {}
    object_positions: dict[str, list[float]] = {}

    for waypoint_id, waypoint in waypoints_by_id.items():
        pos = vec3(waypoint.get("position"))
        if pos is not None:
            waypoint_positions[waypoint_id] = pos

    for object_id, obj in objects_by_id.items():
        pos = vec3(obj.get("bbox_3d_center")) or vec3(obj.get("centroid"))
        if pos is not None:
            object_positions[object_id] = pos

    for topo in contents.get("topologies", []):
        center = vec3(topo.get("centroid"))
        if center is None:
            continue
        node = {
            "id": str(topo.get("topology_id", "")),
            "label": str(topo.get("label") or topo.get("topology_key") or topo.get("topology_id")),
            "display_label": topology_display_label(topo.get("topology_id"), topo.get("label") or topo.get("topology_key")),
            "position": elevated(center, topology_z),
            "base_position": center,
            "waypoint_ids": [str(v) for v in topo.get("waypoint_ids", [])],
            "object_ids": [str(v) for v in topo.get("object_ids", [])],
            "wp_count": int(topo.get("waypoint_count") or 0),
            "object_count": int(topo.get("object_count") or 0),
        }
        topology_nodes[node["id"]] = node

    for region in contents.get("semantic_regions", []):
        center = vec3(region.get("centroid"))
        if center is None:
            continue
        level = int(region.get("semantic_level") or 2)
        z = topology_z + max(1, level - 1) * semantic_step
        node = {
            "id": str(region.get("semantic_region_id", "")),
            "label": str(region.get("label") or region.get("region_name") or region.get("semantic_region_id")),
            "display_label": semantic_display_label(region.get("semantic_region_id"), level),
            "level": level,
            "position": elevated(center, z),
            "base_position": center,
            "child_ids": [str(v) for v in region.get("child_ids", [])],
            "topology_ids": [str(v) for v in region.get("topology_ids", [])],
            "direct_topology_ids": [
                str(v)
                for v in (
                    region.get("child_topology_ids")
                    if isinstance(region.get("child_topology_ids"), list)
                    else (region.get("topology_ids", []) if level <= 2 else [])
                )
            ],
            "parent": str(region.get("parent_semantic_region_id") or ""),
            "wp_count": int(region.get("waypoint_count") or 0),
            "object_count": int(region.get("object_count") or 0),
        }
        semantic_nodes[node["id"]] = node

    for topo in topology_nodes.values():
        for waypoint_id in topo["waypoint_ids"]:
            pos = waypoint_positions.get(waypoint_id)
            if pos is not None:
                hierarchy_edges.append({"a": topo["position"], "b": pos, "kind": "topology_waypoint", "id": f'{topo["id"]}->{waypoint_id}', "topology_id": topo["id"], "waypoint_id": waypoint_id})
        for object_id in topo["object_ids"]:
            pos = object_positions.get(object_id)
            if pos is not None:
                hierarchy_edges.append({"a": topo["position"], "b": pos, "kind": "topology_object", "id": f'{topo["id"]}->{object_id}', "topology_id": topo["id"], "object_id": object_id})

    for region in semantic_nodes.values():
        for child_id in region["child_ids"]:
            if child_id == region["id"]:
                continue
            child = semantic_nodes.get(child_id)
            if child:
                hierarchy_edges.append({"a": region["position"], "b": child["position"], "kind": "semantic_child", "id": f'{region["id"]}->{child_id}', "semantic_id": region["id"], "child_id": child_id})
        for topo_id in region["direct_topology_ids"]:
            child = topology_nodes.get(topo_id)
            if child:
                hierarchy_edges.append({"a": region["position"], "b": child["position"], "kind": "semantic_topology", "id": f'{region["id"]}->{topo_id}', "semantic_id": region["id"], "topology_id": topo_id})

    return topology_nodes, semantic_nodes, hierarchy_edges, waypoint_positions, object_positions


def build_frame_records(result_dir: Path, dataset_root: Path, contents: dict, stats: dict, max_frames: int) -> list[dict]:
    track_path = dataset_root / "track.csv"
    track_rows: list[dict] = []
    track_by_frame: dict[int, dict] = {}
    if track_path.exists():
        with track_path.open("r", newline="", encoding="utf-8") as f:
            track_rows = list(csv.DictReader(f))
        track_by_frame = {i: row for i, row in enumerate(track_rows)}

    def safe_int(value: object) -> int | None:
        try:
            if value is None or str(value) == "":
                return None
            return int(float(value))
        except Exception:
            return None

    waypoints_by_frame = {}
    for wp in contents.get("waypoints", []):
        frame = None
        slam = wp.get("slam") if isinstance(wp.get("slam"), dict) else {}
        online = wp.get("online") if isinstance(wp.get("online"), dict) else {}
        image_meta = wp.get("image") if isinstance(wp.get("image"), dict) else {}
        for candidate in (
            online.get("sensor_sequence_index"),
            slam.get("sensor_sequence_index"),
            image_meta.get("frame_index"),
            wp.get("frame_index"),
            wp.get("source_frame_index"),
            str(wp.get("sort_key", "")).split(".")[0] if wp.get("sort_key") is not None else None,
            wp.get("sequence_index"),
        ):
            try:
                if candidate is None or str(candidate) == "":
                    continue
                frame = int(float(candidate))
                break
            except Exception:
                continue
        if frame is None:
            continue
        waypoints_by_frame[frame] = wp

    topologies_by_key: dict[str, str] = {}
    for topo in contents.get("topologies", []):
        if not isinstance(topo, dict):
            continue
        topology_id = str(topo.get("topology_id") or "")
        for candidate in (topo.get("topology_key"), topo.get("label"), topology_id):
            key = str(candidate or "").strip()
            if key:
                topologies_by_key[key] = topology_id

    mapping_events = load_mapping_events(result_dir)
    kept = set(int(v) for v in stats.get("waypoint_sampling", {}).get("kept_frame_indices", []))
    if mapping_events:
        records = []
        for event in mapping_events:
            frame = safe_int(event.get("frame_index"))
            if frame is None:
                continue
            image = str(event.get("image_path") or "")
            if not image:
                continue
            pose = event.get("pose") if isinstance(event.get("pose"), dict) else {}
            position = vec3(pose.get("position"))
            if position is None:
                continue
            waypoint = waypoints_by_frame.get(int(frame))
            slam = event.get("slam") if isinstance(event.get("slam"), dict) else {}
            online = event.get("online") if isinstance(event.get("online"), dict) else {}
            topology_label = str(event.get("topology_label") or "")
            topology_id = ""
            if isinstance(waypoint, dict):
                topology_id = str(waypoint.get("topology_id") or "")
            if not topology_id and topology_label:
                topology_id = str(topologies_by_key.get(topology_label) or "")
            if not topology_id and isinstance(waypoint, dict):
                topology_id = str(topologies_by_key.get(str(waypoint.get("topology_key") or "")) or "")
            slam_frame_id = safe_int(online.get("slam_frame_id"))
            if slam_frame_id is None:
                slam_frame_id = safe_int(slam.get("slam_frame_id"))
            records.append(
                {
                    "frame": int(frame),
                    "timestamp": str(event.get("timestamp") or ""),
                    "image": image,
                    "position": position,
                    "slam_frame_id": slam_frame_id,
                    "is_waypoint": True if not kept else (int(frame) in kept),
                    "waypoint": waypoint,
                    "topology_id": topology_id or None,
                    "topology_label": topology_label or None,
                    "detections": list(event.get("detections", []) or []),
                    "slam": slam,
                    "online": online,
                }
            )
        if max_frames > 0:
            records = records[:max_frames]
        return records

    if waypoints_by_frame:
        records = []
        for frame in sorted(waypoints_by_frame):
            wp = waypoints_by_frame[frame]
            position = vec3(wp.get("position"))
            if position is None:
                continue
            image = str(
                wp.get("image_path")
                or (wp.get("image") or {}).get("source_image_path")
                or (wp.get("image") or {}).get("path")
                or ""
            )
            if not image:
                continue
            slam = wp.get("slam") if isinstance(wp.get("slam"), dict) else {}
            track_row = track_by_frame.get(int(frame), {})
            slam_frame_id = safe_int(slam.get("slam_frame_id"))
            if slam_frame_id is None:
                slam_frame_id = safe_int(track_row.get("slam_frame_id"))
            records.append(
                {
                    "frame": int(frame),
                    "timestamp": str(wp.get("timestamp") or track_row.get("front_cam_ts") or track_row.get("timestamp") or ""),
                    "image": image,
                    "position": position,
                    "slam_frame_id": slam_frame_id,
                    "is_waypoint": True if not kept else (int(frame) in kept),
                    "waypoint": wp,
                }
            )
        if max_frames > 0:
            records = records[:max_frames]
        return records

    records = []
    rows = track_rows
    if max_frames > 0:
        rows = rows[:max_frames]
    for i, row in enumerate(rows):
        timestamp = str(row.get("front_cam_ts") or row.get("timestamp") or "")
        pos = [float(row["tx"]), float(row["ty"]), float(row["tz"])]
        records.append(
            {
                "frame": i,
                "timestamp": timestamp,
                "image": str(dataset_root / "front_cam" / f"{timestamp}.png"),
                "position": pos,
                "slam_frame_id": safe_int(row.get("slam_frame_id")),
                "is_waypoint": i in kept,
                "waypoint": waypoints_by_frame.get(i),
            }
        )
    return records


def observations_for_frame(record: dict) -> list[dict]:
    if isinstance(record.get("detections"), list):
        return list(record.get("detections") or [])
    waypoint = record.get("waypoint") or {}
    return list(waypoint.get("observations", []) or [])


def resize_image_with_scale(path: str, width: int) -> tuple[np.ndarray | None, float]:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        return None, 1.0
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    scale = 1.0
    if width > 0 and image.shape[1] > width:
        scale = width / image.shape[1]
        image = cv2.resize(image, (width, int(image.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return image, scale


def log_text(rr, path: str, text: str) -> None:
    if hasattr(rr, "TextDocument"):
        rr.log(path, rr.TextDocument(text))


def build_final_cloud_reveal_indices(cloud: list[list[float]], positions: list[list[float]], radius: float) -> list[np.ndarray]:
    if not cloud or not positions:
        return []
    points = np.array(cloud, dtype=np.float64)
    positions_np = np.array(positions, dtype=np.float64)
    reveal_indices: list[np.ndarray] = []
    revealed = np.zeros(len(points), dtype=bool)
    radius = max(0.1, float(radius))
    for position in positions_np:
        distances = np.linalg.norm(points - position, axis=1)
        visible = distances <= radius
        revealed |= visible
        reveal_indices.append(np.flatnonzero(revealed))
    return reveal_indices


def expand_active_semantic_ids(active_topology_ids: set[str], semantic_nodes: dict[str, dict]) -> set[str]:
    active_semantic_ids: set[str] = set()
    changed = True
    while changed:
        changed = False
        for node in semantic_nodes.values():
            should_show = any(child in active_topology_ids or child in active_semantic_ids for child in node.get("child_ids", []))
            should_show = should_show or any(topo_id in active_topology_ids for topo_id in node.get("direct_topology_ids", []))
            if should_show and node["id"] not in active_semantic_ids:
                active_semantic_ids.add(node["id"])
                changed = True
            parent = node.get("parent")
            if node["id"] in active_semantic_ids and parent and parent not in active_semantic_ids:
                active_semantic_ids.add(parent)
                changed = True
    return active_semantic_ids


def main() -> int:
    args = parse_args()
    import rerun as rr
    import rerun.blueprint as rrb

    result_dir = args.result_dir.resolve()
    dataset_root = args.dataset_root.resolve()
    cuvslam_dir = args.cuvslam_dir.resolve()
    output = args.output.resolve() if args.output else result_dir / "online_semantic_build_replay.rrd"

    contents, stats, objects, removed_objects, stable_objects_raw = load_payload(result_dir)
    records = build_frame_records(result_dir, dataset_root, contents, stats, args.max_frames)
    cuv_rows = read_cuvslam_rows(cuvslam_dir / "trajectory.csv")
    cloud = read_ply(cuvslam_dir / "final_landmarks.ply", args.cloud_points)
    cuv_traj = [row["position"] for row in cuv_rows] if cuv_rows else read_cuvslam_trajectory(cuvslam_dir / "trajectory.csv")
    cuv_poses = (
        {row["frame_id"]: (np.array(row["position"], dtype=np.float64), row["rotation"]) for row in cuv_rows}
        if cuv_rows
        else read_cuvslam_poses(cuvslam_dir / "trajectory.csv")
    )
    cuv_snapshots = read_replay_snapshots(cuvslam_dir / "replay_snapshots.json")
    snapshot_by_frame = {int(s.get("frame_id")): s for s in cuv_snapshots if s.get("frame_id") is not None}
    replay_rows = list(cuv_rows)
    if replay_rows and args.max_frames > 0 and records:
        matched_frames = [int_or_none(record.get("slam_frame_id")) for record in records]
        matched_frames = [value for value in matched_frames if value is not None]
        if matched_frames:
            replay_limit = max(matched_frames)
            replay_rows = [row for row in replay_rows if int(row["frame_id"]) <= replay_limit]
    if not replay_rows:
        replay_rows = [
            {
                "frame_id": int_or_none(record.get("slam_frame_id")) or int(record["frame"]),
                "timestamp_ns": int_or_none(record.get("timestamp")),
                "position": list(record["position"]),
                "rotation": None,
            }
            for record in records
        ]
    replay_rows, semantic_frame_ids = select_replay_rows(replay_rows, records, args.cuvslam_frame_stride)
    final_cloud_reveal_indices = (
        build_final_cloud_reveal_indices(cloud, [list(row["position"]) for row in replay_rows], args.final_cloud_reveal_radius)
        if args.grow_final_cloud_by_trajectory
        else []
    )
    cloud_color = parse_rgb(args.cloud_color)
    cloud_secondary_color = parse_rgb(args.cloud_secondary_color) if args.cloud_secondary_color else None
    topology_nodes, semantic_nodes, hierarchy_edges, waypoint_positions, object_positions = build_hierarchy(
        contents,
        topology_z=float(args.topology_z),
        semantic_step=float(args.semantic_level_z_step),
    )

    blueprint = None
    if args.black_background:
        blueprint = rrb.Blueprint(
            rrb.Horizontal(
                rrb.Spatial3DView(
                    origin="world",
                    name="3D Online Build",
                    background=rrb.Background(color=[0, 0, 0, 255], kind=rrb.BackgroundKind.SolidColor),
                    line_grid=False,
                ),
                rrb.Vertical(
                    rrb.Spatial2DView(origin="camera", name="RGB Detection"),
                    rrb.TextDocumentView(origin="summary", name="Summary"),
                ),
                column_shares=[0.70, 0.30],
            ),
            collapse_panels=False,
        )

    rr.init("dataset_test3_online_semantic_build", spawn=False, default_blueprint=blueprint)
    rr.save(str(output), default_blueprint=blueprint)
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    if args.show_static_cuvslam_cloud_reference and cloud:
        rr.log(
            "world/cuvslam_landmarks_reference",
            rr.Points3D(cloud, colors=[90, 90, 90], radii=max(0.004, float(args.cloud_radius) * 0.45)),
            static=True,
        )
    if not args.grow_pointcloud:
        rr.log("world/cuvslam_landmarks", rr.Points3D(cloud, colors=cloud_color, radii=float(args.cloud_radius)), static=True)
        if cloud_secondary_color:
            rr.log(
                "world/cuvslam_landmarks_highlight",
                rr.Points3D(cloud, colors=cloud_secondary_color, radii=float(args.cloud_secondary_radius)),
                static=True,
            )
    if args.show_full_cuvslam_trajectory and cuv_traj:
        rr.log("world/cuvslam_trajectory", rr.LineStrips3D([sample_list(cuv_traj, 2400)], colors=[90, 205, 130], radii=0.018), static=True)

    class_names = sorted({o["class"] for o in objects})
    log_text(
        rr,
        "summary",
        "\n".join(
            [
                "dataset_test3 online semantic build replay",
                f"replay frames: {len(replay_rows)}",
                f"semantic frames: {len(records)}",
                f"cuVSLAM trajectory frames: {len(cuv_traj)}",
                f"waypoints: {len(contents.get('waypoints', []))}",
                f"object nodes: {len(objects)}",
                f"stable Object3D tracks: {len(stable_objects_raw)}",
                f"classes: {', '.join(class_names)}",
                "coordinates: cuVSLAM points converted with [x,y,z] -> [x,z,-y]",
                f"hierarchy nodes: topology={len(topology_nodes)}, semantic={len(semantic_nodes)}",
            ]
        ),
    )

    active_waypoints: list[list[float]] = []
    active_waypoint_ids: set[str] = set()
    active_object_ids: set[str] = set()
    active_topology_ids: set[str] = set()
    growing_cloud_by_key: dict[int, list[float]] = {}
    growing_cloud_snapshot_matches = 0
    active_cuv_trajectory: list[list[float]] = []
    records_by_slam_frame: dict[int, list[dict]] = {}
    semantic_records_without_slam_frame_id = 0
    for record in records:
        slam_frame_id = int_or_none(record.get("slam_frame_id"))
        if slam_frame_id is None:
            semantic_records_without_slam_frame_id += 1
            continue
        records_by_slam_frame.setdefault(slam_frame_id, []).append(record)
    record_by_sensor_frame = {int(record["frame"]): record for record in records}
    object_activation_slam_frame: dict[str, int] = {}
    for record in records:
        slam_frame_id = int_or_none(record.get("slam_frame_id"))
        if slam_frame_id is None:
            continue
        waypoint = record.get("waypoint") or {}
        for object_id in waypoint.get("object_ids", []) or []:
            object_activation_slam_frame.setdefault(str(object_id), slam_frame_id)
    for obj in objects:
        if obj["id"] in object_activation_slam_frame:
            continue
        first = obj.get("first")
        if isinstance(first, int):
            record = record_by_sensor_frame.get(first)
            slam_frame_id = int_or_none(record.get("slam_frame_id")) if record else None
            if slam_frame_id is not None:
                object_activation_slam_frame[obj["id"]] = slam_frame_id
    removed_object_last_slam_frame: dict[str, int] = {}
    for obj in removed_objects:
        last = obj.get("last")
        if isinstance(last, int):
            record = record_by_sensor_frame.get(last)
            slam_frame_id = int_or_none(record.get("slam_frame_id")) if record else None
            if slam_frame_id is not None:
                removed_object_last_slam_frame[obj["id"]] = slam_frame_id
    snapshot_frame_ids = sorted(snapshot_by_frame)
    snapshot_cursor = -1
    semantic_records_logged = 0

    for replay_index, replay_row in enumerate(replay_rows):
        slam_frame_id = int(replay_row["frame_id"])
        timestamp_ns = int_or_none(replay_row.get("timestamp_ns"))
        rr.set_time("frame", sequence=slam_frame_id)
        rr.set_time("timestamp", timestamp=(timestamp_ns / 1e9) if timestamp_ns is not None else float(slam_frame_id))

        pos = list(replay_row["position"])
        active_cuv_trajectory.append(pos)
        rr.log("world/current_camera", rr.Points3D([pos], colors=[255, 255, 255], radii=0.09))
        rr.log("world/trajectory_so_far", rr.LineStrips3D([active_cuv_trajectory], colors=[118, 216, 159], radii=0.025))

        if args.grow_pointcloud:
            pts = []
            if args.grow_final_cloud_by_trajectory and final_cloud_reveal_indices:
                indices = final_cloud_reveal_indices[min(replay_index, len(final_cloud_reveal_indices) - 1)]
                if args.max_growing_cloud_points > 0 and len(indices) > args.max_growing_cloud_points:
                    indices = indices[-args.max_growing_cloud_points :]
                pts = [cloud[int(i)] for i in indices]
            else:
                while snapshot_cursor + 1 < len(snapshot_frame_ids) and snapshot_frame_ids[snapshot_cursor + 1] <= slam_frame_id:
                    snapshot_cursor += 1
                    snapshot = snapshot_by_frame[snapshot_frame_ids[snapshot_cursor]]
                    snapshot_frame_id = int(snapshot.get("frame_id"))
                    pose = cuv_poses.get(snapshot_frame_id)
                    if pose is None:
                        continue
                    growing_cloud_snapshot_matches += 1
                    pose_position, pose_rotation = pose
                    for lm in snapshot.get("landmarks", []) or []:
                        key = int(lm.get("id", len(growing_cloud_by_key)))
                        local = np.array(zed_to_code(lm.get("xyz", [0, 0, 0])), dtype=np.float64)
                        world = (pose_rotation.apply(local) + pose_position).tolist()
                        growing_cloud_by_key[key] = world
                    if args.max_growing_cloud_points > 0 and len(growing_cloud_by_key) > args.max_growing_cloud_points:
                        keep_keys = list(growing_cloud_by_key.keys())[-args.max_growing_cloud_points :]
                        growing_cloud_by_key = {k: growing_cloud_by_key[k] for k in keep_keys}
                pts = list(growing_cloud_by_key.values())
            if pts:
                rr.log("world/cuvslam_landmarks_growing", rr.Points3D(pts, colors=cloud_color, radii=float(args.cloud_radius)))
                if cloud_secondary_color:
                    rr.log(
                        "world/cuvslam_landmarks_growing_highlight",
                        rr.Points3D(pts, colors=cloud_secondary_color, radii=float(args.cloud_secondary_radius)),
                    )

        matched_records = records_by_slam_frame.get(slam_frame_id, [])
        if matched_records:
            semantic_records_logged += len(matched_records)
            for record in matched_records:
                image, scale = resize_image_with_scale(record["image"], args.image_width)
                observations = observations_for_frame(record)
                if image is not None:
                    if observations:
                        scaled_observations = []
                        for obs in observations:
                            item = dict(obs)
                            bbox = dict(obs.get("bbox") or {})
                            for key in ["x1", "x2"]:
                                if key in bbox:
                                    bbox[key] = float(bbox[key]) * scale
                            for key in ["y1", "y2"]:
                                if key in bbox:
                                    bbox[key] = float(bbox[key]) * scale
                            item["bbox"] = bbox
                            scaled_observations.append(item)
                        image = draw_boxes_on_image(image, scaled_observations)
                    rr.log("camera/rgb", rr.Image(image).compress(jpeg_quality=75))
                    if observations:
                        boxes_mins = []
                        boxes_sizes = []
                        labels = []
                        colors = []
                        for obs in observations:
                            bbox = obs.get("bbox") or {}
                            try:
                                x1, y1, x2, y2 = [float(bbox[k]) * scale for k in ["x1", "y1", "x2", "y2"]]
                            except Exception:
                                continue
                            boxes_mins.append([x1, y1])
                            boxes_sizes.append([x2 - x1, y2 - y1])
                            label = str(obs.get("class_name", "object"))
                            labels.append(f"{label} {float(obs.get('confidence') or 0.0):.2f}")
                            colors.append(color_for_label(label))
                        if boxes_mins:
                            rr.log("camera/detections", rr.Boxes2D(mins=boxes_mins, sizes=boxes_sizes, labels=labels, colors=colors, radii=2.0))
                        else:
                            rr.log("camera/detections", rr.Clear(recursive=True))
                    else:
                        rr.log("camera/detections", rr.Clear(recursive=True))

                wp = record.get("waypoint")
                if wp:
                    waypoint_id = str(wp.get("waypoint_id") or "")
                    wp_pos = vec3(wp.get("position"))
                    if waypoint_id and waypoint_id not in active_waypoint_ids:
                        active_waypoint_ids.add(waypoint_id)
                        if wp_pos is not None:
                            active_waypoints.append(wp_pos)
                    elif not waypoint_id and wp_pos is not None:
                        active_waypoints.append(wp_pos)
                    for object_id in wp.get("object_ids", []) or []:
                        active_object_ids.add(str(object_id))

                topology_id = ""
                if wp:
                    topology_id = str(wp.get("topology_id") or "")
                if not topology_id:
                    topology_id = str(record.get("topology_id") or "")
                if topology_id:
                    active_topology_ids.add(topology_id)

            if active_waypoints:
                rr.log("world/waypoints", rr.Points3D(active_waypoints, colors=[86, 160, 255], radii=0.06))
                rr.log("world/waypoint_path", rr.LineStrips3D([active_waypoints], colors=[86, 160, 255], radii=0.018))
            else:
                rr.log("world/waypoints", rr.Clear(recursive=True))

            visible_objects = []
            for obj in objects:
                activation_frame = object_activation_slam_frame.get(obj["id"])
                if obj["id"] in active_object_ids or (activation_frame is not None and activation_frame <= slam_frame_id):
                    visible_objects.append(obj)

            if visible_objects:
                centers = [o["center"] for o in visible_objects]
                sizes = [o["extent"] for o in visible_objects]
                labels = [f'{o["class"]}:{o["id"].replace("object:", "")}' for o in visible_objects]
                colors = [color_for_label(o["class"]) for o in visible_objects]
                rr.log(
                    "world/object3d_boxes",
                    rr.Boxes3D(
                        centers=centers,
                        sizes=sizes,
                        labels=labels if args.object_label_mode in {"boxes", "both"} else None,
                        show_labels=args.object_label_mode in {"boxes", "both"},
                        colors=colors,
                        radii=0.018,
                    ),
                )
                rr.log(
                    "world/object3d_centers",
                    rr.Points3D(
                        centers,
                        colors=colors,
                        radii=0.045,
                        labels=labels if args.object_label_mode in {"centers", "both"} else None,
                        show_labels=args.object_label_mode in {"centers", "both"},
                    ),
                )
            else:
                rr.log("world/object3d_boxes", rr.Clear(recursive=True))
                rr.log("world/object3d_centers", rr.Clear(recursive=True))

            if args.include_removed:
                removed_now = [o for o in removed_objects if removed_object_last_slam_frame.get(o["id"], 10**18) <= slam_frame_id]
                if removed_now:
                    rr.log(
                        "world/removed_object3d_boxes",
                        rr.Boxes3D(
                            centers=[o["center"] for o in removed_now],
                            sizes=[o["extent"] for o in removed_now],
                            labels=[f'removed {o["class"]}:{o["id"]}' for o in removed_now] if args.show_removed_labels else None,
                            show_labels=bool(args.show_removed_labels),
                            colors=[255, 100, 100],
                            radii=0.012,
                        ),
                    )

            if args.show_hierarchy:
                active_semantic_ids = expand_active_semantic_ids(active_topology_ids, semantic_nodes)
                active_topologies = [topology_nodes[k] for k in sorted(active_topology_ids) if k in topology_nodes]
                active_semantics = [semantic_nodes[k] for k in sorted(active_semantic_ids) if k in semantic_nodes]
                if active_topologies:
                    topology_label_color = [255, 255, 255] if args.hierarchy_label_color_mode == "bright" else [255, 220, 95]
                    rr.log(
                        "world/hierarchy/topology_nodes",
                        rr.Points3D(
                            [n["position"] for n in active_topologies],
                            colors=[topology_label_color for _ in active_topologies],
                            radii=0.18,
                            labels=[f'{n["display_label"]} w{n["wp_count"]}/o{n["object_count"]}' for n in active_topologies],
                            show_labels=True,
                        ),
                    )
                    rr.log(
                        "world/hierarchy/topology_to_ground",
                        rr.LineStrips3D(
                            [[n["position"], n["base_position"]] for n in active_topologies],
                            colors=[255, 220, 95],
                            radii=0.01,
                        ),
                    )
                else:
                    rr.log("world/hierarchy/topology_nodes", rr.Clear(recursive=True))
                    rr.log("world/hierarchy/topology_to_ground", rr.Clear(recursive=True))
                if active_semantics:
                    semantic_colors = []
                    for n in active_semantics:
                        if args.hierarchy_label_color_mode == "bright":
                            semantic_colors.append([255, 255, 255] if n["level"] == 2 else [255, 245, 80])
                        else:
                            semantic_colors.append([255, 126, 197] if n["level"] == 2 else [192, 126, 255])
                    rr.log(
                        "world/hierarchy/semantic_regions",
                        rr.Points3D(
                            [n["position"] for n in active_semantics],
                            colors=semantic_colors,
                            radii=[0.24 if n["level"] == 2 else 0.32 for n in active_semantics],
                            labels=[f'{n["display_label"]} w{n["wp_count"]}/o{n["object_count"]}' for n in active_semantics],
                            show_labels=True,
                        ),
                    )
                else:
                    rr.log("world/hierarchy/semantic_regions", rr.Clear(recursive=True))
                active_edges = []
                for edge in hierarchy_edges:
                    kind = edge.get("kind")
                    if kind == "topology_waypoint":
                        if edge.get("topology_id") in active_topology_ids and edge.get("waypoint_id") in active_waypoint_ids:
                            active_edges.append(edge)
                    elif kind == "topology_object":
                        if edge.get("topology_id") in active_topology_ids and edge.get("object_id") in active_object_ids:
                            active_edges.append(edge)
                    elif kind == "semantic_topology":
                        if edge.get("semantic_id") in active_semantic_ids and edge.get("topology_id") in active_topology_ids:
                            active_edges.append(edge)
                    elif kind == "semantic_child":
                        child_id = edge.get("child_id")
                        if edge.get("semantic_id") in active_semantic_ids and (child_id in active_semantic_ids or child_id in active_topology_ids):
                            active_edges.append(edge)
                if active_edges:
                    rr.log(
                        "world/hierarchy/edges",
                        rr.LineStrips3D(
                            [[edge["a"], edge["b"]] for edge in active_edges],
                            colors=[180, 190, 255],
                            radii=0.008,
                        ),
                    )
                else:
                    rr.log("world/hierarchy/edges", rr.Clear(recursive=True))

        if replay_index % 200 == 0 or replay_index == len(replay_rows) - 1:
            print(
                f"logged replay step {replay_index + 1}/{len(replay_rows)} "
                f"slam_frame={slam_frame_id} semantic={semantic_records_logged}/{len(records)} "
                f"waypoints={len(active_waypoints)}"
            )

    summary = {
        "output": str(output),
        "frames": len(replay_rows),
        "semantic_frames": len(records),
        "cloud_points": len(cloud),
        "grow_pointcloud": bool(args.grow_pointcloud),
        "grow_final_cloud_by_trajectory": bool(args.grow_final_cloud_by_trajectory),
        "final_cloud_reveal_radius": float(args.final_cloud_reveal_radius),
        "final_cloud_revealed_points": int(len(final_cloud_reveal_indices[-1])) if final_cloud_reveal_indices else 0,
        "growing_cloud_points_final": len(growing_cloud_by_key),
        "growing_cloud_snapshot_matches": growing_cloud_snapshot_matches,
        "records_with_slam_frame_id": sum(1 for record in records if record.get("slam_frame_id") is not None),
        "semantic_records_logged": semantic_records_logged,
        "semantic_records_without_slam_frame_id": semantic_records_without_slam_frame_id,
        "cloud_color": cloud_color,
        "cloud_radius": float(args.cloud_radius),
        "cuvslam_frame_stride": max(1, int(args.cuvslam_frame_stride)),
        "visualized_cuvslam_frames": len(replay_rows),
        "semantic_frame_ids_preserved": sum(1 for frame_id in semantic_frame_ids if frame_id in {int(row["frame_id"]) for row in replay_rows}),
        "show_hierarchy": bool(args.show_hierarchy),
        "object_label_mode": args.object_label_mode,
        "show_removed_labels": bool(args.show_removed_labels),
        "hierarchy_label_color_mode": args.hierarchy_label_color_mode,
        "topology_nodes": len(topology_nodes),
        "semantic_region_nodes": len(semantic_nodes),
        "cuvslam_trajectory_points": len(cuv_traj),
        "replay_driven_by": "cuvslam" if cuv_rows else "semantic",
        "waypoints": len(contents.get("waypoints", [])),
        "object_nodes": len(objects),
        "removed_objects": len(removed_objects),
        "rerun_pythonpath": "/tmp/rerun_sdk:/tmp/rerun_sdk/rerun_sdk",
        "open_command": f"PYTHONPATH=/tmp/rerun_sdk:/tmp/rerun_sdk/rerun_sdk /tmp/rerun_sdk/bin/rerun {output}",
    }
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
