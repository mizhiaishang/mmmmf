from __future__ import annotations

import argparse
import csv
import copy
import json
import math
import multiprocessing as mp
import os
import queue
import shutil
import sys
import threading
import time
import traceback
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

import numpy as np
from scipy.spatial.transform import Rotation

from .backend.final_exporter import FinalExporter
from .backend.nav_graph_builder import OnlineNavGraphBuilder as BackendNavGraphBuilder
from .backend.object_state import OnlineObjectStateManager
from .backend.waypoint_sampler import OnlineWaypointSampler
from .replay import DatasetReplaySource, NS_PER_SECOND, ReplayConfig


PACKAGE_ROOT = Path(__file__).resolve().parents[2]
SLAM_ROOT = Path(os.environ.get("ONLION_SLAM_ROOT", PACKAGE_ROOT.parent / "slam_core")).resolve()


def _json_dumps(payload: dict[str, Any], *, indent: int | None = None) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=indent)


def _safe_float(value: object, default: float | None = None) -> float | None:
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def _safe_int(value: object, default: int | None = None) -> int | None:
    number = _safe_float(value)
    if number is None:
        return default
    return int(round(number))


def _first_not_none(*values: object, default: object | None = None) -> object | None:
    for value in values:
        if value is not None:
            return value
    return default


def _float_or_default(value: object, default: float) -> float:
    number = _safe_float(value)
    return float(number if number is not None else default)


def _int_or_default(value: object, default: int) -> int:
    number = _safe_int(value)
    return int(number if number is not None else default)


def _as_vec3(value: object) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    x = _safe_float(value[0])
    y = _safe_float(value[1])
    z = _safe_float(value[2])
    if x is None or y is None or z is None:
        return None
    return [float(x), float(y), float(z)]


def _as_vec4(value: object) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    parts = [_safe_float(item) for item in value[:4]]
    if any(item is None for item in parts):
        return None
    return [float(item) for item in parts]  # type: ignore[arg-type]


def _yaw_deg_from_quat_wxyz(rotation: list[float] | None) -> float | None:
    if rotation is None or len(rotation) < 4:
        return None
    w, x, y, z = [float(item) for item in rotation[:4]]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(math.degrees(math.atan2(siny_cosp, cosy_cosp)))


def _angle_delta_deg(a: float, b: float) -> float:
    return float(abs((float(a) - float(b) + 180.0) % 360.0 - 180.0))


def _asset_path(event: dict[str, Any], key: str) -> str | None:
    assets = event.get("assets") if isinstance(event.get("assets"), dict) else {}
    asset = assets.get(key) if isinstance(assets, dict) else None
    if not isinstance(asset, dict):
        return None
    path = asset.get("path")
    return str(path) if path else None


def _asset_exists(event: dict[str, Any], key: str) -> bool:
    assets = event.get("assets") if isinstance(event.get("assets"), dict) else {}
    asset = assets.get(key) if isinstance(assets, dict) else None
    return bool(isinstance(asset, dict) and asset.get("exists"))


def _materialize_event_assets(event: dict[str, Any]) -> dict[str, Any]:
    assets = event.get("assets") if isinstance(event.get("assets"), dict) else {}
    changed = False
    for asset in assets.values():
        if not isinstance(asset, dict):
            continue
        source_path = asset.get("source_path")
        target_path = asset.get("path")
        if not source_path or not target_path or asset.get("materialized") is True:
            continue
        src = Path(str(source_path))
        dst = Path(str(target_path))
        if not src.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        asset["materialized"] = True
        changed = True
    if changed:
        return event
    return event


def _timestamp_ns(event: dict[str, Any]) -> int:
    return _int_or_default(event.get("timestamp_ns"), 0)


def _sequence_index(event: dict[str, Any]) -> int:
    return _int_or_default(event.get("sequence_index"), 0)


def _ensure_slam_imports() -> None:
    # Keep runtime/python before semantic_topomap: both contain a ``cuvslam``
    # package name, but only runtime/python/cuvslam is the PyCuVSLAM binding.
    desired_order = [
        SLAM_ROOT / "runtime" / "python",
        SLAM_ROOT,
        SLAM_ROOT / "semantic_topomap",
        SLAM_ROOT / "third_party",
        SLAM_ROOT / "third_party" / "nav_tools",
    ]
    for path in reversed(desired_order):
        text = str(path)
        if not path.exists():
            continue
        while text in sys.path:
            sys.path.remove(text)
        sys.path.insert(0, text)


def _ensure_runtime_environment() -> None:
    _ensure_slam_imports()
    try:
        from semantic_topomap.runtime_env import ensure_runtime_environment
    except Exception:
        return
    ensure_runtime_environment(reexec=False)


def _resolve_model_path(value: str | Path | None, default_relative: str) -> Path:
    path = Path(str(value or default_relative)).expanduser()
    if not path.is_absolute():
        path = SLAM_ROOT / path
    return path.resolve()


def _quat_wxyz_from_pose(pose: dict[str, Any]) -> list[float]:
    return [
        _float_or_default(pose.get("qw"), 1.0),
        _float_or_default(pose.get("qx"), 0.0),
        _float_or_default(pose.get("qy"), 0.0),
        _float_or_default(pose.get("qz"), 0.0),
    ]


def _quat_xyzw_from_pose(pose: dict[str, Any]) -> list[float]:
    return [
        _float_or_default(pose.get("qx"), 0.0),
        _float_or_default(pose.get("qy"), 0.0),
        _float_or_default(pose.get("qz"), 0.0),
        _float_or_default(pose.get("qw"), 1.0),
    ]


def _remap_zed_to_code_pose(
    *,
    position_xyz: list[float],
    quat_xyzw: list[float],
) -> tuple[list[float], list[float]]:
    """Map ZED/cuVSLAM coordinates into the runtime/world frame."""

    basis = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    position = np.asarray(position_xyz, dtype=np.float64)
    rotation = Rotation.from_quat(np.asarray(quat_xyzw, dtype=np.float64)).as_matrix()
    mapped_position = basis @ position
    mapped_rotation = basis @ rotation @ basis.T
    mapped_quat = Rotation.from_matrix(mapped_rotation).as_quat()
    return mapped_position.astype(float).tolist(), mapped_quat.astype(float).tolist()


def _color_from_id(identifier: int) -> list[int]:
    return [(identifier * 17) % 256, (identifier * 31) % 256, (identifier * 47) % 256]


def _finite_vec3(values: Any) -> list[float] | None:
    try:
        vec = [float(v) for v in values]
    except (TypeError, ValueError):
        return None
    if len(vec) != 3 or not all(math.isfinite(v) for v in vec):
        return None
    return vec


def _write_ply(path: Path, points: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write("ply\n")
        handle.write("format ascii 1.0\n")
        handle.write(f"element vertex {len(points)}\n")
        handle.write("property float x\n")
        handle.write("property float y\n")
        handle.write("property float z\n")
        handle.write("property uchar red\n")
        handle.write("property uchar green\n")
        handle.write("property uchar blue\n")
        handle.write("end_header\n")
        for item in points:
            xyz = item.get("xyz") if isinstance(item, dict) else None
            color = item.get("color") if isinstance(item, dict) else None
            if not isinstance(xyz, list) or len(xyz) < 3:
                continue
            if not isinstance(color, list) or len(color) < 3:
                color = [220, 220, 220]
            handle.write(
                f"{float(xyz[0]):.7f} {float(xyz[1]):.7f} {float(xyz[2]):.7f} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


class JsonlLog:
    def __init__(self, path: Path, *, mode: str = "w", lock: Any | None = None):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = lock if lock is not None else threading.Lock()
        self._handle = self.path.open(mode, encoding="utf-8")

    def write(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self._handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
            self._handle.flush()

    def close(self) -> None:
        with self._lock:
            self._handle.close()


class SharedRuntimeStats:
    """Process-safe runtime counters for spawned workers.

    Each counter has a single primary writer in the current runtime, but the
    value wrappers keep reads/writes visible across spawned processes.
    """

    def __init__(self, ctx: Any, manager: Any):
        self._produced_sensor_frames = ctx.Value("i", 0)
        self._pose_packets = ctx.Value("i", 0)
        self._object_packets = ctx.Value("i", 0)
        self._topo_packets = ctx.Value("i", 0)
        self._fused_payloads = ctx.Value("i", 0)
        self._kept_waypoints = ctx.Value("i", 0)
        self._skipped_waypoints = ctx.Value("i", 0)
        self._incomplete_frames = ctx.Value("i", 0)
        self.worker_errors = manager.list()
        self.worker_warnings = manager.list()
        self.started_at = time.time()
        self.finished_at: float | None = None

    @staticmethod
    def _get(value: Any) -> int:
        return int(value.value)

    @staticmethod
    def _set(value: Any, next_value: int) -> None:
        value.value = int(next_value)

    @property
    def produced_sensor_frames(self) -> int:
        return self._get(self._produced_sensor_frames)

    @produced_sensor_frames.setter
    def produced_sensor_frames(self, value: int) -> None:
        self._set(self._produced_sensor_frames, value)

    @property
    def pose_packets(self) -> int:
        return self._get(self._pose_packets)

    @pose_packets.setter
    def pose_packets(self, value: int) -> None:
        self._set(self._pose_packets, value)

    @property
    def object_packets(self) -> int:
        return self._get(self._object_packets)

    @object_packets.setter
    def object_packets(self, value: int) -> None:
        self._set(self._object_packets, value)

    @property
    def topo_packets(self) -> int:
        return self._get(self._topo_packets)

    @topo_packets.setter
    def topo_packets(self, value: int) -> None:
        self._set(self._topo_packets, value)

    @property
    def fused_payloads(self) -> int:
        return self._get(self._fused_payloads)

    @fused_payloads.setter
    def fused_payloads(self, value: int) -> None:
        self._set(self._fused_payloads, value)

    @property
    def kept_waypoints(self) -> int:
        return self._get(self._kept_waypoints)

    @kept_waypoints.setter
    def kept_waypoints(self, value: int) -> None:
        self._set(self._kept_waypoints, value)

    @property
    def skipped_waypoints(self) -> int:
        return self._get(self._skipped_waypoints)

    @skipped_waypoints.setter
    def skipped_waypoints(self, value: int) -> None:
        self._set(self._skipped_waypoints, value)

    @property
    def incomplete_frames(self) -> int:
        return self._get(self._incomplete_frames)

    @incomplete_frames.setter
    def incomplete_frames(self, value: int) -> None:
        self._set(self._incomplete_frames, value)

    def as_dict(self) -> dict[str, Any]:
        finished = self.finished_at if self.finished_at is not None else time.time()
        return {
            "produced_sensor_frames": self.produced_sensor_frames,
            "pose_packets": self.pose_packets,
            "object_packets": self.object_packets,
            "topo_packets": self.topo_packets,
            "fused_payloads": self.fused_payloads,
            "kept_waypoints": self.kept_waypoints,
            "skipped_waypoints": self.skipped_waypoints,
            "incomplete_frames": self.incomplete_frames,
            "worker_errors": list(self.worker_errors),
            "worker_warnings": list(self.worker_warnings),
            "elapsed_seconds": round(finished - self.started_at, 3),
        }


@dataclass(frozen=True)
class OnlineRuntimeConfig:
    output_dir: Path
    pose_mode: str = "trajectory"
    cuvslam_dir: Path | None = None
    svo_path: Path | None = None
    cuvslam_snapshot_stride: int = 30
    cuvslam_max_snapshot_points: int = 2500
    cuvslam_enable_slam: bool = False
    semantic_frame_stride: int = 1
    semantic_frame_hz: float = 1.0
    device: str = "cuda:0"
    yolo_device: str = "cuda:0"
    sam_device: str = "cuda:0"
    yolo_weights: Path = SLAM_ROOT / "models" / "yolo" / "best.pt"
    sam_checkpoint: Path = SLAM_ROOT / "models" / "sam" / "sam_vit_b_01ec64.pth"
    sam_model_type: str = "vit_b"
    object_warmup: bool = True
    object3d_engine_root: Path = SLAM_ROOT / "third_party"
    feature_distance_threshold: float = 1.8
    coord_distance_threshold: float = 2.5
    new_node_distance_threshold: float = 2.7
    hfov: float = 91.0
    vfov: float = 65.0
    opr_root: Path = SLAM_ROOT / "third_party" / "OpenPlaceRecognition"
    opr_config: Path = SLAM_ROOT / "models" / "opr" / "multi-image_lidar_late-fusion.yaml"
    opr_weights: Path = SLAM_ROOT / "models" / "opr" / "multi-image_lidar_late-fusion_itlp-finetune.pth"
    replay_cache_dir: Path | None = None


class ObjectObservationProvider(Protocol):
    mode: str

    def detect(self, event: dict[str, Any], pose: dict[str, Any] | None = None, topology: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        ...


class TopologyProvider(Protocol):
    mode: str

    def locate(self, event: dict[str, Any], pose: dict[str, Any] | None = None) -> dict[str, Any]:
        ...


class PoseCache:
    def __init__(self, store: Any | None = None, lock: Any | None = None) -> None:
        self._lock = lock if lock is not None else threading.Lock()
        self._by_sequence = store if store is not None else {}
        self._latest_key = "__latest__"
        self._timestamps_key = "__timestamps__"
        self._by_timestamp_prefix = "__ts__:"
        self._by_recorded_prefix = "__recorded__:"
        self._by_zed_frame_prefix = "__zed_frame__:"

    def put(self, sequence_index: int | None, pose: dict[str, Any]) -> None:
        with self._lock:
            pose_copy = dict(pose)
            if sequence_index is not None:
                self._by_sequence[int(sequence_index)] = dict(pose_copy)
            self._by_sequence[self._latest_key] = {"sequence_index": int(sequence_index or -1), "pose": dict(pose_copy)}
            timestamp_ns = _pose_timestamp_ns(pose)
            if timestamp_ns is not None:
                ts_key = f"{self._by_timestamp_prefix}{int(timestamp_ns)}"
                self._by_sequence[ts_key] = dict(pose_copy)
                timestamps = list(self._by_sequence.get(self._timestamps_key, []))
                if int(timestamp_ns) not in timestamps:
                    timestamps.append(int(timestamp_ns))
                    timestamps.sort()
                    self._by_sequence[self._timestamps_key] = timestamps
            recorded_frame_index = _safe_int(pose.get("recorded_frame_index"))
            if recorded_frame_index is not None:
                self._by_sequence[f"{self._by_recorded_prefix}{int(recorded_frame_index)}"] = dict(pose_copy)
            zed_frame_id = _safe_int(pose.get("zed_frame_id"))
            if zed_frame_id is None:
                zed_frame_id = _safe_int(pose.get("matched_frame_id"))
            if zed_frame_id is not None:
                self._by_sequence[f"{self._by_zed_frame_prefix}{int(zed_frame_id)}"] = dict(pose_copy)

    def get(self, sequence_index: int) -> dict[str, Any] | None:
        with self._lock:
            pose = self._by_sequence.get(int(sequence_index))
            return dict(pose) if pose is not None else None

    def get_by_recorded_frame_index(self, recorded_frame_index: int | None) -> dict[str, Any] | None:
        if recorded_frame_index is None:
            return None
        with self._lock:
            pose = self._by_sequence.get(f"{self._by_recorded_prefix}{int(recorded_frame_index)}")
            return dict(pose) if isinstance(pose, dict) else None

    def get_by_zed_frame_id(self, zed_frame_id: int | None) -> dict[str, Any] | None:
        if zed_frame_id is None:
            return None
        with self._lock:
            pose = self._by_sequence.get(f"{self._by_zed_frame_prefix}{int(zed_frame_id)}")
            return dict(pose) if isinstance(pose, dict) else None

    def get_nearest_timestamp(self, target_timestamp_ns: int | None) -> dict[str, Any] | None:
        if target_timestamp_ns is None:
            return None
        with self._lock:
            timestamps = list(self._by_sequence.get(self._timestamps_key, []))
            if not timestamps:
                return None
            pos = bisect_left(timestamps, int(target_timestamp_ns))
            candidates: list[int] = []
            if pos < len(timestamps):
                candidates.append(int(timestamps[pos]))
            if pos > 0:
                candidates.append(int(timestamps[pos - 1]))
            if not candidates:
                return None
            best_ts = min(candidates, key=lambda item: abs(int(item) - int(target_timestamp_ns)))
            pose = self._by_sequence.get(f"{self._by_timestamp_prefix}{best_ts}")
            return dict(pose) if isinstance(pose, dict) else None

    def get_latest(self) -> dict[str, Any] | None:
        with self._lock:
            item = self._by_sequence.get(self._latest_key)
            if not isinstance(item, dict):
                return None
            pose = item.get("pose")
            return dict(pose) if isinstance(pose, dict) else None


class TopologyCache:
    def __init__(self, store: Any | None = None, lock: Any | None = None) -> None:
        self._lock = lock if lock is not None else threading.Lock()
        self._by_sequence = store if store is not None else {}

    def put(self, sequence_index: int, topology: dict[str, Any]) -> None:
        with self._lock:
            self._by_sequence[int(sequence_index)] = dict(topology)

    def get(self, sequence_index: int) -> dict[str, Any] | None:
        with self._lock:
            topology = self._by_sequence.get(int(sequence_index))
            return dict(topology) if topology is not None else None


def _wait_for_cache(cache: Any, sequence_index: int, *, timeout_s: float = 30.0, poll_s: float = 0.01) -> dict[str, Any] | None:
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while time.monotonic() <= deadline:
        value = cache.get(sequence_index)
        if value is not None:
            return value
        time.sleep(max(0.001, float(poll_s)))
    return None


def _pose_timestamp_ns(pose: dict[str, Any] | None) -> int | None:
    if not isinstance(pose, dict):
        return None
    value = _first_not_none(
        _safe_int(pose.get("pose_event_timestamp_ns")),
        _safe_int(pose.get("pose_match_timestamp_ns")),
        _safe_int(pose.get("track_timestamp_ns")),
        _safe_int(pose.get("jetson_timestamp_ns")),
        default=None,
    )
    return int(value) if value is not None else None


def _pose_timestamp_delta(pose: dict[str, Any] | None, target_timestamp_ns: int | None) -> float:
    if not isinstance(pose, dict) or target_timestamp_ns is None:
        return float("inf")
    ts = _pose_timestamp_ns(pose)
    if ts is None:
        return float("inf")
    return float(abs(int(ts) - int(target_timestamp_ns)))


def _event_pose_keys(event: dict[str, Any]) -> dict[str, int | None]:
    frame_ids = event.get("frame_ids") if isinstance(event.get("frame_ids"), dict) else {}
    return {
        "sequence_index": _safe_int(event.get("semantic_frame_index"), _sequence_index(event)),
        "recorded_frame_index": _safe_int(
            frame_ids.get("recorded_frame_index") if isinstance(frame_ids, dict) else None,
            _safe_int(frame_ids.get("front_recorded_frame_index") if isinstance(frame_ids, dict) else None),
        ),
        "zed_frame_id": _safe_int(frame_ids.get("zed_frame_id") if isinstance(frame_ids, dict) else None),
    }


def _wait_for_exact_pose(
    cache: Any,
    event: dict[str, Any],
    *,
    timeout_s: float = 30.0,
    poll_s: float = 0.01,
) -> dict[str, Any] | None:
    keys = _event_pose_keys(event)
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    while time.monotonic() <= deadline:
        recorded_frame_index = keys.get("recorded_frame_index")
        zed_frame_id = keys.get("zed_frame_id")
        sequence_index = keys.get("sequence_index")
        if recorded_frame_index is not None and callable(getattr(cache, "get_by_recorded_frame_index", None)):
            pose = cache.get_by_recorded_frame_index(recorded_frame_index)
            if isinstance(pose, dict):
                return pose
        if zed_frame_id is not None and callable(getattr(cache, "get_by_zed_frame_id", None)):
            pose = cache.get_by_zed_frame_id(zed_frame_id)
            if isinstance(pose, dict):
                return pose
        if recorded_frame_index is None and zed_frame_id is None and sequence_index is not None and callable(getattr(cache, "get", None)):
            pose = cache.get(sequence_index)
            if isinstance(pose, dict):
                return pose
        time.sleep(max(0.001, float(poll_s)))
    return None


def _wait_for_nearest_pose(
    cache: Any,
    sequence_index: int,
    *,
    target_timestamp_ns: int | None,
    timeout_s: float = 30.0,
    poll_s: float = 0.01,
) -> dict[str, Any] | None:
    deadline = time.monotonic() + max(0.0, float(timeout_s))
    best: dict[str, Any] | None = None
    while time.monotonic() <= deadline:
        exact = cache.get(sequence_index) if callable(getattr(cache, "get", None)) else None
        if isinstance(exact, dict):
            return exact
        nearest = cache.get_nearest_timestamp(target_timestamp_ns) if callable(getattr(cache, "get_nearest_timestamp", None)) else None
        latest = cache.get_latest() if callable(getattr(cache, "get_latest", None)) else None
        candidates = [item for item in (nearest, latest) if isinstance(item, dict)]
        if candidates:
            best = min(candidates, key=lambda item: _pose_timestamp_delta(item, target_timestamp_ns))
            latest_ts = _first_not_none(
                _pose_timestamp_ns(latest) if isinstance(latest, dict) else None,
                default=None,
            )
            if target_timestamp_ns is None or (latest_ts is not None and int(latest_ts) >= int(target_timestamp_ns)):
                return best
        time.sleep(max(0.001, float(poll_s)))
    return best


class PoseProvider:
    """Pose source for the cuVSLAM line.

    Replays existing cuVSLAM-derived pose rows for dataset playback.
    """

    mode = "trajectory"

    def __init__(self, *, pose_mode: str = "trajectory", cuvslam_dir: Path | None = None):
        self.mode = str(pose_mode)
        self.cuvslam_dir = cuvslam_dir
        self.rows: list[dict[str, str]] = []
        self.timestamps: list[int] = []
        self.rows_by_frame_id: dict[int, int] = {}
        source_csv = self._source_csv(cuvslam_dir)
        if self.mode != "trajectory":
            raise ValueError(f"unsupported pose mode: {self.mode}")
        if source_csv is None or not source_csv.exists():
            raise FileNotFoundError(f"pose csv not found for pose mode {self.mode}: {source_csv}")
        self.track_csv = source_csv
        with source_csv.open("r", newline="", encoding="utf-8") as handle:
            self.rows = [dict(row) for row in csv.DictReader(handle)]
        for index, row in enumerate(self.rows):
            ts = _first_not_none(
                _safe_int(row.get("jetson_timestamp_ns")),
                _safe_int(row.get("timestamp")),
                _safe_int(row.get("zed_image_timestamp_ns")),
                _safe_int(row.get("timestamp_ns")),
                default=0,
            )
            self.timestamps.append(int(ts))
            frame_id = _safe_int(row.get("frame_id"))
            if frame_id is not None:
                self.rows_by_frame_id[int(frame_id)] = index

    def _source_csv(self, cuvslam_dir: Path | None) -> Path | None:
        if cuvslam_dir is None:
            return None
        return cuvslam_dir / "trajectory.csv"

    def lookup(self, event: dict[str, Any]) -> dict[str, Any]:
        timestamp_ns = _timestamp_ns(event)
        index = self._match_index(event, timestamp_ns)
        row = self.rows[index]
        mapped_position, mapped_quat_xyzw = _remap_zed_to_code_pose(
            position_xyz=[
                _float_or_default(row.get("tx"), 0.0),
                _float_or_default(row.get("ty"), 0.0),
                _float_or_default(row.get("tz"), 0.0),
            ],
            quat_xyzw=[
                _float_or_default(row.get("qx"), 0.0),
                _float_or_default(row.get("qy"), 0.0),
                _float_or_default(row.get("qz"), 0.0),
                _float_or_default(row.get("qw"), 1.0),
            ],
        )
        return {
            "position": mapped_position,
            "rotation": [
                float(mapped_quat_xyzw[3]),
                float(mapped_quat_xyzw[0]),
                float(mapped_quat_xyzw[1]),
                float(mapped_quat_xyzw[2]),
            ],
            "pose_source": "runtime_track_csv",
            "pose_mode": self.mode,
            "trajectory_csv": str(self.track_csv),
            "cuvslam_dir": str(self.cuvslam_dir) if self.cuvslam_dir else None,
            "trajectory_row_index": index,
            "pose_match_timestamp_ns": self.timestamps[index],
            "track_timestamp_ns": self.timestamps[index],
            "match_dt_ns": abs(int(timestamp_ns) - int(self.timestamps[index])),
            "recorded_frame_index": _safe_int(
                (event.get("frame_ids") or {}).get("recorded_frame_index") if isinstance(event.get("frame_ids"), dict) else None,
                _safe_int((event.get("frame_ids") or {}).get("front_recorded_frame_index") if isinstance(event.get("frame_ids"), dict) else None),
            ),
            "zed_frame_id": _safe_int((event.get("frame_ids") or {}).get("zed_frame_id") if isinstance(event.get("frame_ids"), dict) else None),
            "matched_frame_id": _safe_int(row.get("frame_id")),
            "match_strategy": "recorded_frame_index",
        }

    def _match_index(self, event: dict[str, Any], timestamp_ns: int) -> int:
        if self.rows_by_frame_id:
            frame_ids = event.get("frame_ids") if isinstance(event.get("frame_ids"), dict) else {}
            recorded = _safe_int(frame_ids.get("front_recorded_frame_index") if isinstance(frame_ids, dict) else None)
            if recorded is not None:
                # export_cuvslam_pointcloud_replay.py increments frame_id before
                # writing trajectory.csv, while zed_svo_index.csv stores zero-based
                # recorded_frame_index.
                cuvslam_frame_id = int(recorded) + 1
                if cuvslam_frame_id in self.rows_by_frame_id:
                    return self.rows_by_frame_id[cuvslam_frame_id]
            zed_frame_id = _safe_int(frame_ids.get("zed_frame_id") if isinstance(frame_ids, dict) else None)
            if zed_frame_id is not None and int(zed_frame_id) in self.rows_by_frame_id:
                return self.rows_by_frame_id[int(zed_frame_id)]
        return self._nearest_index(timestamp_ns)

    def _nearest_index(self, timestamp_ns: int) -> int:
        pos = bisect_left(self.timestamps, int(timestamp_ns))
        if pos <= 0:
            return 0
        if pos >= len(self.timestamps):
            return len(self.timestamps) - 1
        before = pos - 1
        after = pos
        if abs(self.timestamps[before] - timestamp_ns) <= abs(self.timestamps[after] - timestamp_ns):
            return before
        return after

    def finalize(self) -> dict[str, Any]:
        return {}


class SvoCuVslamPoseProvider:
    """Run cuVSLAM directly from a ZED SVO2 stream inside the pose line."""

    mode = "svo"

    def __init__(self, cfg: OnlineRuntimeConfig):
        _ensure_slam_imports()
        from semantic_topomap.cuvslam.export_cuvslam_pointcloud_replay import init_cuvslam_from_zed, init_zed
        import cuvslam
        import pyzed.sl as sl

        self.cfg = cfg
        self.cuvslam = cuvslam
        self.sl = sl
        if cfg.svo_path is None:
            raise ValueError("pose-mode=svo requires --svo-path from the replay/input layer")
        self.svo_path = cfg.svo_path.resolve()
        if not self.svo_path.exists():
            raise FileNotFoundError(f"SVO2 not found: {self.svo_path}")
        self.output_dir = (cfg.cuvslam_dir or (cfg.output_dir / "cuvslam")).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.zed = init_zed(sl, self.svo_path)
        self.tracker = init_cuvslam_from_zed(
            cuvslam,
            self.zed.get_camera_information().camera_configuration.calibration_parameters,
            enable_slam=bool(cfg.cuvslam_enable_slam),
        )
        self.image_left = sl.Mat()
        self.image_right = sl.Mat()
        self.runtime = sl.RuntimeParameters()
        self.current_recorded_index = -1
        self.rows: list[dict[str, Any]] = []
        self.trajectory: list[list[float]] = []
        self.snapshots: list[dict[str, Any]] = []
        self.failed_frames = 0
        self.closed = False
        self._last_pose_payload: dict[str, Any] | None = None

    def lookup(self, event: dict[str, Any]) -> dict[str, Any]:
        frame_ids = event.get("frame_ids") if isinstance(event.get("frame_ids"), dict) else {}
        target_recorded = _safe_int(frame_ids.get("recorded_frame_index") if isinstance(frame_ids, dict) else None)
        if target_recorded is None:
            target_recorded = _safe_int(frame_ids.get("front_recorded_frame_index") if isinstance(frame_ids, dict) else None)
        if target_recorded is None:
            target_recorded = _sequence_index(event)
        if int(target_recorded) < self.current_recorded_index:
            raise RuntimeError(
                "SVO cuVSLAM provider only supports monotonic replay order; "
                f"requested {target_recorded} after {self.current_recorded_index}"
            )

        pose_payload: dict[str, Any] | None = None
        while self.current_recorded_index < int(target_recorded):
            pose_payload = self._grab_next(event)
        if pose_payload is None:
            pose_payload = dict(self._last_pose_payload) if isinstance(self._last_pose_payload, dict) else self._grab_next(event)
        return pose_payload

    def _grab_next(self, event: dict[str, Any]) -> dict[str, Any]:
        err = self.zed.grab(self.runtime)
        if err != self.sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"ZED SVO ended before requested frame: {err}")
        self.current_recorded_index += 1
        self.zed.retrieve_image(self.image_left, self.sl.VIEW.LEFT_GRAY)
        self.zed.retrieve_image(self.image_right, self.sl.VIEW.RIGHT_GRAY)
        timestamp_ns = int(self.zed.get_timestamp(self.sl.TIME_REFERENCE.IMAGE).get_nanoseconds())
        pose_estimate, slam_pose = self.tracker.track(
            timestamp_ns,
            [self.image_left.get_data(), self.image_right.get_data()],
        )
        if pose_estimate.world_from_rig is None:
            self.failed_frames += 1
            target_track_timestamp_ns = _safe_int((event.get("sync") or {}).get("zed_image_timestamp_ns") if isinstance(event.get("sync"), dict) else None, _timestamp_ns(event))
            return {
                "position": [0.0, 0.0, 0.0],
                "rotation": [1.0, 0.0, 0.0, 0.0],
                "pose_source": "cuvslam_svo_failed_frame",
                "pose_mode": "svo",
                "cuvslam_dir": str(self.output_dir),
                "svo_source": "runtime_replay_cache",
                "recorded_frame_index": self.current_recorded_index,
                "zed_frame_id": _safe_int((event.get("frame_ids") or {}).get("zed_frame_id") if isinstance(event.get("frame_ids"), dict) else None),
                "pose_match_timestamp_ns": _timestamp_ns(event),
                "track_timestamp_ns": timestamp_ns,
                "match_dt_ns": abs(int(target_track_timestamp_ns) - int(timestamp_ns)),
            }

        pose = slam_pose if self.cfg.cuvslam_enable_slam and slam_pose is not None else pose_estimate.world_from_rig.pose
        raw_position = _finite_vec3(pose.translation) or [0.0, 0.0, 0.0]
        raw_rotation_xyzw = [float(item) for item in pose.rotation]
        position, rotation_xyzw = _remap_zed_to_code_pose(position_xyz=raw_position, quat_xyzw=raw_rotation_xyzw)
        rotation_wxyz = [rotation_xyzw[3], rotation_xyzw[0], rotation_xyzw[1], rotation_xyzw[2]]
        cuvslam_frame_id = int(self.current_recorded_index) + 1
        self.trajectory.append(position)
        self.rows.append(
            {
                "frame_id": cuvslam_frame_id,
                "timestamp_ns": timestamp_ns,
                "tx": raw_position[0],
                "ty": raw_position[1],
                "tz": raw_position[2],
                "qx": raw_rotation_xyzw[0],
                "qy": raw_rotation_xyzw[1],
                "qz": raw_rotation_xyzw[2],
                "qw": raw_rotation_xyzw[3],
            }
        )
        if cuvslam_frame_id == 1 or cuvslam_frame_id % max(1, int(self.cfg.cuvslam_snapshot_stride)) == 0:
            landmarks = []
            for landmark in self.tracker.get_last_landmarks():
                xyz = _finite_vec3(landmark.coords)
                if xyz is None:
                    continue
                landmark_id = int(landmark.id)
                landmarks.append({"id": landmark_id, "xyz": xyz, "color": _color_from_id(landmark_id)})
                if len(landmarks) >= max(1, int(self.cfg.cuvslam_max_snapshot_points)):
                    break
            self.snapshots.append(
                {
                    "frame_id": cuvslam_frame_id,
                    "timestamp_ns": timestamp_ns,
                    "trajectory_index": len(self.trajectory),
                    "pose": position,
                    "landmarks": landmarks,
                }
            )
        payload = {
            "position": position,
            "rotation": rotation_wxyz,
            "pose_source": "cuvslam_svo",
            "pose_mode": "svo",
            "cuvslam_dir": str(self.output_dir),
            "svo_source": "runtime_replay_cache",
            "recorded_frame_index": self.current_recorded_index,
            "zed_frame_id": _safe_int((event.get("frame_ids") or {}).get("zed_frame_id") if isinstance(event.get("frame_ids"), dict) else None),
            "matched_frame_id": cuvslam_frame_id,
            "pose_match_timestamp_ns": _timestamp_ns(event),
            "track_timestamp_ns": timestamp_ns,
            "match_dt_ns": abs(
                int(
                    _safe_int(
                        (event.get("sync") or {}).get("zed_image_timestamp_ns") if isinstance(event.get("sync"), dict) else None,
                        _timestamp_ns(event),
                    )
                )
                - int(timestamp_ns)
            ),
            "match_strategy": "svo_sequential_recorded_frame_index",
        }
        self._last_pose_payload = dict(payload)
        return payload

    def finalize(self) -> dict[str, Any]:
        if self.closed:
            return {
                "cuvslam_dir": str(self.output_dir),
                "already_closed": True,
            }
        self.closed = True
        try:
            self.zed.close()
        except Exception:
            pass

        trajectory_csv = self.output_dir / "trajectory.csv"
        with trajectory_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["frame_id", "timestamp_ns", "tx", "ty", "tz", "qx", "qy", "qz", "qw"])
            writer.writeheader()
            writer.writerows(self.rows)

        final_points = []
        try:
            final_landmarks = self.tracker.get_final_landmarks()
        except Exception:
            final_landmarks = {}
        for landmark_id, coords in final_landmarks.items():
            xyz = _finite_vec3(coords)
            if xyz is not None:
                final_points.append({"id": int(landmark_id), "xyz": xyz, "color": _color_from_id(int(landmark_id))})
        final_ply = self.output_dir / "final_landmarks.ply"
        _write_ply(final_ply, final_points)

        snapshots_json = self.output_dir / "replay_snapshots.json"
        snapshots_json.write_text(_json_dumps({"snapshots": self.snapshots}, indent=2), encoding="utf-8")
        summary = {
            "pose_mode": "svo",
            "svo_source": "runtime_replay_cache",
            "cuvslam_dir": str(self.output_dir),
            "processed_frames": int(self.current_recorded_index + 1),
            "tracked_frames": len(self.rows),
            "failed_frames": int(self.failed_frames),
            "trajectory_csv": str(trajectory_csv),
            "final_landmarks_ply": str(final_ply),
            "replay_snapshots_json": str(snapshots_json),
            "final_landmarks_count": len(final_points),
            "snapshot_count": len(self.snapshots),
            "enable_slam": bool(self.cfg.cuvslam_enable_slam),
        }
        (self.output_dir / "summary.json").write_text(_json_dumps(summary, indent=2), encoding="utf-8")
        return summary


class RealObjectObservationProvider:
    """YOLO -> SAM -> Object3D provider reused from the existing SLAM pipeline."""

    mode = "real"
    requires_pose = True
    requires_topology = True

    def __init__(self, cfg: OnlineRuntimeConfig):
        init_started = time.perf_counter()
        _ensure_slam_imports()
        import cv2
        import quaternion
        from ultralytics import YOLO
        from semantic_topomap.build_map_legacy import FrameSemanticPayloadBuilder

        self.cv2 = cv2
        self.quaternion = quaternion
        self.cfg = cfg
        self.model = YOLO(str(cfg.yolo_weights))
        if str(cfg.yolo_device).startswith("cuda"):
            self.model.to(str(cfg.yolo_device))
        self.payload_builder = FrameSemanticPayloadBuilder(
            output_root=str(cfg.output_dir / "semantic_map" / "object3d_runtime"),
            hfov=float(cfg.hfov),
            vfov=float(cfg.vfov),
            save_step_artifacts=False,
            object3d_engine_root=str(cfg.object3d_engine_root),
            sam_checkpoint=str(cfg.sam_checkpoint),
            sam_model_type=str(cfg.sam_model_type),
            sam_device=str(cfg.sam_device),
        )
        self.warmup_summary = self._warmup_models() if bool(cfg.object_warmup) else {"enabled": False}
        self.initialization_elapsed_ms = round((time.perf_counter() - init_started) * 1000.0, 3)

    def diagnostics(self) -> dict[str, Any]:
        return {
            "initialization_elapsed_ms": self.initialization_elapsed_ms,
            "warmup": self.warmup_summary,
        }

    def _sync_cuda(self) -> None:
        try:
            import torch

            devices = [str(self.cfg.yolo_device), str(self.cfg.sam_device)]
            if torch.cuda.is_available() and any(item.startswith("cuda") for item in devices):
                torch.cuda.synchronize()
        except Exception:
            return

    def _warmup_models(self) -> dict[str, Any]:
        summary: dict[str, Any] = {"enabled": True}
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)

        started = time.perf_counter()
        try:
            self.model(dummy, device=str(self.cfg.yolo_device), verbose=False)
            self._sync_cuda()
            summary["yolo_elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        except Exception as exc:  # noqa: BLE001
            summary["yolo_error"] = str(exc)

        predictor = getattr(getattr(self.payload_builder, "object3d_mask_provider", None), "predictor", None)
        if predictor is None:
            summary["sam_skipped"] = "predictor_not_available"
            return summary

        started = time.perf_counter()
        try:
            predictor.set_image(dummy)
            predictor.predict(
                box=np.array([96.0, 96.0, 360.0, 360.0], dtype=np.float32),
                multimask_output=False,
            )
            self._sync_cuda()
            summary["sam_elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        except Exception as exc:  # noqa: BLE001
            summary["sam_error"] = str(exc)
        return summary

    def detect(self, event: dict[str, Any], pose: dict[str, Any] | None = None, topology: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        if pose is None:
            raise RuntimeError("real object provider requires pose from cuvslam line")
        front_path = _asset_path(event, "front_rgb")
        depth_path = _asset_path(event, "depth")
        if not front_path:
            raise FileNotFoundError("front_rgb asset missing for real object provider")
        if not depth_path:
            raise FileNotFoundError("depth asset missing for real object provider")

        image_bgr = self.cv2.imread(front_path)
        if image_bgr is None:
            raise FileNotFoundError(f"front_rgb unreadable: {front_path}")
        image_rgb = image_bgr[:, :, :3]

        depth_raw = self.cv2.imread(depth_path, self.cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            raise FileNotFoundError(f"depth unreadable: {depth_path}")
        if getattr(depth_raw, "ndim", 0) == 3:
            depth_raw = depth_raw[:, :, 0]
        if np.issubdtype(depth_raw.dtype, np.integer):
            depth = depth_raw.astype(np.float32) / 1000.0
        else:
            depth = depth_raw.astype(np.float32)

        position = np.asarray(_as_vec3(pose.get("position")) or [0.0, 0.0, 0.0], dtype=np.float32)
        rotation_wxyz = _as_vec4(pose.get("rotation")) or [1.0, 0.0, 0.0, 0.0]
        rotation = self.quaternion.quaternion(*[float(item) for item in rotation_wxyz])
        node_label = str((topology or {}).get("class_node") or "node_0")

        result = self.model(image_rgb, device=str(self.cfg.yolo_device), verbose=False)[0]
        object3d_frame_idx = _safe_int(event.get("semantic_frame_index"), _sequence_index(event))
        payload = self.payload_builder.build(
            result=result,
            rgb=image_rgb,
            depth_map=depth,
            frame_idx=int(object3d_frame_idx),
            position=position,
            rotation=rotation,
            test_img_file=front_path,
            node_label=node_label,
            depth_source=f"recorded_depth:{depth_path}",
            frame_timestamp=str(_timestamp_ns(event)),
        )
        detections = payload.get("detections", [])
        sanitized = []
        for item in detections:
            if not isinstance(item, dict):
                continue
            detection = dict(item)
            detection["source_image_path"] = front_path
            detection["runtime_image_path"] = front_path
            detection["runtime_depth_path"] = depth_path
            sanitized.append(detection)
        return sanitized


class DescriptorTopoProvider:
    """Online TopoSLAM provider using OPR descriptor + CurrentNode state."""

    mode = "descriptor"
    requires_pose = True

    def __init__(self, cfg: OnlineRuntimeConfig):
        _ensure_slam_imports()
        import cv2
        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from opr.datasets.augmentations import DefaultCloudSetTransform, DefaultCloudTransform, DefaultImageTransform
        from opr.utils import init_model
        from semantic_topomap.build_map_legacy import append_import_roots, resolve_opr_device
        from semantic_topomap.current_node import CurrentNode
        from semantic_topomap.dataset.prepare_legacy import decode_vlp16_packets
        from semantic_topomap.topomap import Topomap

        self.cfg = cfg
        self.cv2 = cv2
        self.torch = torch
        self.decode_vlp16_packets = decode_vlp16_packets
        append_import_roots(str(cfg.opr_root), package_name="opr")
        self.device = resolve_opr_device(str(cfg.device))
        self.image_transform = DefaultImageTransform(resize=(320, 192), train=False)
        self.pointcloud_transform = DefaultCloudTransform(train=False)
        self.pointcloud_set_transform = DefaultCloudSetTransform(train=False)
        self.mink_quantization_size = 0.5
        model_config = OmegaConf.load(str(cfg.opr_config))
        model = instantiate(model_config)
        # Use the OPR model directly for online per-frame descriptor inference.
        # The PlaceRecognitionPipeline wrapper initializes an offline database and
        # currently hard-requires database_dir/track.csv, which blocks raw-dataset
        # online runs before any topology packets are produced.
        self.model = init_model(
            model=model,
            weights_path=str(cfg.opr_weights),
            device=self.device,
        )
        self.descriptor_cache: dict[int, np.ndarray] = {}
        self.last_descriptor_elapsed_ms = 0.0
        self.last_descriptor_cache_hit = False
        self.topomap = Topomap()
        self.current_node = CurrentNode(leaving_threshold=float(cfg.new_node_distance_threshold))
        self.creating_new_node = True

    def locate(self, event: dict[str, Any], pose: dict[str, Any] | None = None) -> dict[str, Any]:
        sequence_index = _sequence_index(event)
        sample = self._sample_from_event(event, pose)
        query_descriptor = self._descriptor_for_sample(sequence_index, sample)
        gt_pose = sample["pose"]
        gt_location = gt_pose[:3]
        if hasattr(gt_location, "cpu"):
            gt_location = gt_location.cpu().numpy()
        gt_location = np.asarray(gt_location, dtype=np.float32)

        nearest_node_indices, distances = self.topomap.locate_node(query_descriptor, gt_location, k=1)
        transition = "stay"
        if nearest_node_indices[0] == -1 and len(self.current_node.current_feature) == 0:
            self.creating_new_node = True
            transition = "init"
        elif nearest_node_indices[0] == -1:
            if self.current_node.leaving_current(query_descriptor, gt_location):
                self.current_node.current_to_graph(self.topomap)
                self.creating_new_node = True
                transition = "new_node_after_leave"
        else:
            nearest_index = nearest_node_indices[0]
            feature_distance = float(distances[0])
            history_node_center = self.topomap.get_node_center(nearest_index)
            coord_distance = float(np.linalg.norm(gt_location - history_node_center))
            if (
                feature_distance <= float(self.cfg.feature_distance_threshold)
                and coord_distance <= float(self.cfg.coord_distance_threshold)
            ):
                self.current_node.current_to_graph(self.topomap)
                self.current_node.load_history(nearest_index, self.topomap)
                transition = "load_history"
            elif (
                feature_distance > float(self.cfg.feature_distance_threshold)
                and coord_distance > float(self.cfg.coord_distance_threshold)
            ):
                if self.current_node.leaving_current(query_descriptor, gt_location):
                    self.current_node.current_to_graph(self.topomap)
                    self.creating_new_node = True
                    transition = "new_node_after_far"

        if self.creating_new_node:
            self.current_node.current_id = self.topomap.get_num_nodes()
            self.creating_new_node = False
            transition = "create_node"

        self.current_node.update_current(query_descriptor, gt_location)
        node_id = int(self.current_node.current_id)
        return {
            "class_node": f"node_{node_id}",
            "topology_source": "descriptor_toposlam",
            "topology_state": "online",
            "transition": transition,
            "topomap_node_count": int(self.topomap.get_num_nodes()),
            "current_feature_count": len(self.current_node.current_feature),
            "descriptor_mode": "online_single_frame",
            "descriptor_elapsed_ms": round(float(self.last_descriptor_elapsed_ms), 3),
            "descriptor_cache_hit": bool(self.last_descriptor_cache_hit),
        }

    def _descriptor_for_sample(self, sequence_index: int, sample: dict[str, Any]) -> np.ndarray:
        cached = self.descriptor_cache.get(int(sequence_index))
        if cached is not None:
            self.last_descriptor_elapsed_ms = 0.0
            self.last_descriptor_cache_hit = True
            return cached

        started = time.perf_counter()
        batch = self._collate_samples([sample])
        with self.torch.no_grad():
            batch = {key: value.to(self.device) for key, value in batch.items()}
            final_descriptor = self.model(batch)["final_descriptor"]
        descriptor = final_descriptor.detach().cpu().numpy()[0].astype("float32")
        self.descriptor_cache[int(sequence_index)] = descriptor
        self.last_descriptor_elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.last_descriptor_cache_hit = False
        return descriptor

    def _sample_from_event(self, event: dict[str, Any], pose: dict[str, Any] | None) -> dict[str, Any]:
        front_path = _asset_path(event, "front_rgb")
        rear_path = _asset_path(event, "rear_rgb")
        lidar_path = _asset_path(event, "lidar_scan")
        if not front_path or not rear_path or not lidar_path:
            raise FileNotFoundError("toposlam event missing front/rear/lidar runtime assets")

        front = self._load_image_tensor(front_path)
        rear = self._load_image_tensor(rear_path)
        points = self._load_lidar_tensor(lidar_path)
        pose_vec = self._pose_tensor(event, pose)
        return {
            "idx": self.torch.tensor(_sequence_index(event)),
            "pose": pose_vec,
            "image_front_cam": front,
            "image_back_cam": rear,
            "pointcloud_lidar_coords": points,
            "pointcloud_lidar_feats": self.torch.ones_like(points[:, :1]),
        }

    def _load_image_tensor(self, path: str) -> Any:
        image_bgr = self.cv2.imread(str(path))
        if image_bgr is None:
            raise FileNotFoundError(f"toposlam image unreadable: {path}")
        image_rgb = self.cv2.cvtColor(image_bgr[:, :, :3], self.cv2.COLOR_BGR2RGB)
        return self.image_transform(image_rgb)

    def _load_lidar_tensor(self, path: str) -> Any:
        pc = self._decode_lidar_points(path)
        in_range = np.all(np.logical_and(-100 <= pc, pc <= 100), axis=1)
        pc = pc[in_range]
        if pc.size == 0:
            pc = np.zeros((1, 3), dtype=np.float32)
        return self.torch.tensor(pc, dtype=self.torch.float32)

    def _decode_lidar_points(self, path: str) -> np.ndarray:
        lidar_path = Path(str(path))
        raw_bytes = lidar_path.read_bytes()

        # Raw dataset replay uses recorded Velodyne packets. Prepared datasets
        # may already contain float32 xyzi point clouds, so support both.
        packet_points = self.decode_vlp16_packets(raw_bytes)
        if packet_points.size > 0:
            return packet_points[:, :3]

        raw = np.frombuffer(raw_bytes, dtype=np.float32)
        if raw.size >= 4 and raw.size % 4 == 0:
            return raw.reshape((-1, 4))[:, :3]
        if raw.size >= 3 and raw.size % 3 == 0:
            return raw.reshape((-1, 3))
        raise ValueError(
            f"unsupported lidar binary layout: {lidar_path} "
            f"(float32_count={raw.size}, bytes={len(raw_bytes)})"
        )

    def _pose_tensor(self, event: dict[str, Any], pose: dict[str, Any] | None) -> Any:
        pose_dict = pose if isinstance(pose, dict) else {}
        position = _as_vec3(pose_dict.get("position")) or [0.0, 0.0, 0.0]
        rotation = _as_vec4(pose_dict.get("rotation")) or [1.0, 0.0, 0.0, 0.0]
        return self.torch.tensor(
            [float(position[0]), float(position[1]), float(position[2]), float(rotation[1]), float(rotation[2]), float(rotation[3]), float(rotation[0])],
            dtype=self.torch.float32,
        )

    def _collate_samples(self, samples: list[dict[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {
            "idxs": self.torch.stack([item["idx"] for item in samples], dim=0),
            "poses": self.torch.stack([item["pose"] for item in samples], dim=0),
            "images_front_cam": self.torch.stack([item["image_front_cam"] for item in samples], dim=0),
            "images_back_cam": self.torch.stack([item["image_back_cam"] for item in samples], dim=0),
        }
        coords_list = [item["pointcloud_lidar_coords"] for item in samples]
        feats_list = [item["pointcloud_lidar_feats"] for item in samples]
        if self.pointcloud_set_transform is not None:
            n_points = [int(coords.shape[0]) for coords in coords_list]
            coords_tensor = self.torch.cat(coords_list, dim=0).unsqueeze(0)
            coords_tensor = self.pointcloud_set_transform(coords_tensor)
            coords_list = list(self.torch.split(coords_tensor.squeeze(0), split_size_or_sections=n_points, dim=0))
        try:
            import MinkowskiEngine as ME

            quantized_coords = []
            quantized_feats = []
            for coords, feats in zip(coords_list, feats_list):
                q_coords, q_feats = ME.utils.sparse_quantize(
                    coordinates=coords,
                    features=feats,
                    quantization_size=self.mink_quantization_size,
                )
                quantized_coords.append(q_coords)
                quantized_feats.append(q_feats)
            result["pointclouds_lidar_coords"] = ME.utils.batched_coordinates(quantized_coords)
            result["pointclouds_lidar_feats"] = self.torch.cat(quantized_feats)
        except Exception:
            result["pointclouds_lidar_coords"] = self.torch.cat(coords_list, dim=0)
            result["pointclouds_lidar_feats"] = self.torch.cat(feats_list, dim=0)
        return result

    def diagnostics(self) -> dict[str, Any]:
        return {
            "descriptor_mode": "online_single_frame",
            "descriptor_cache_size": len(self.descriptor_cache),
            "device": str(self.device),
        }


def _make_object_provider(cfg: OnlineRuntimeConfig) -> ObjectObservationProvider:
    return RealObjectObservationProvider(cfg)


def _make_topology_provider(cfg: OnlineRuntimeConfig) -> TopologyProvider:
    return DescriptorTopoProvider(cfg)


def _make_pose_provider(cfg: OnlineRuntimeConfig) -> PoseProvider:
    if cfg.pose_mode == "svo":
        return SvoCuVslamPoseProvider(cfg)  # type: ignore[return-value]
    return PoseProvider(pose_mode=cfg.pose_mode, cuvslam_dir=cfg.cuvslam_dir)


class SensorProducer(threading.Thread):
    def __init__(
        self,
        *,
        events: list[dict[str, Any]],
        pose_queue: queue.Queue,
        object_queue: queue.Queue,
        topo_queue: queue.Queue,
        backend_queue: queue.Queue,
        stats: Any,
        event_log: JsonlLog | None = None,
        no_sleep: bool = True,
        speed: float = 1.0,
        semantic_frame_stride: int = 1,
    ):
        super().__init__(name="line0_sensor_replay", daemon=True)
        self.events = events
        self.pose_queue = pose_queue
        self.object_queue = object_queue
        self.topo_queue = topo_queue
        self.backend_queue = backend_queue
        self.stats = stats
        self.event_log = event_log
        self.no_sleep = bool(no_sleep)
        self.speed = max(0.001, float(speed))
        self.semantic_frame_stride = max(1, int(semantic_frame_stride))

    def run(self) -> None:
        first_ts = _timestamp_ns(self.events[0]) if self.events else 0
        started = time.monotonic()
        try:
            for event in self.events:
                if not self.no_sleep:
                    elapsed = (_timestamp_ns(event) - first_ts) / NS_PER_SECOND / self.speed
                    delay = started + max(0.0, elapsed) - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                event_type = str(event.get("event_type") or "")
                sequence_index = _sequence_index(event)
                if event_type == "cuvslam_frame":
                    self.pose_queue.put(dict(event))
                    if self.event_log:
                        self.event_log.write(
                            {
                                "line": "sensor_replay",
                                "event": "emit_high_rate_cuvslam_frame",
                                "sequence_index": sequence_index,
                                "timestamp_ns": _timestamp_ns(event),
                            }
                        )
                    continue
                if event_type != "sensor_frame":
                    if self.event_log:
                        self.event_log.write(
                            {
                                "line": "sensor_replay",
                                "event": "skip_unsupported_event_type",
                                "event_type": event_type,
                                "sequence_index": sequence_index,
                            }
                        )
                    continue
                is_semantic_frame = sequence_index % self.semantic_frame_stride == 0
                if not is_semantic_frame:
                    if self.event_log:
                        self.event_log.write(
                            {
                                "line": "sensor_replay",
                                "event": "skip_non_semantic_frame",
                                "sequence_index": sequence_index,
                                "semantic_frame_stride": self.semantic_frame_stride,
                            }
                        )
                    continue
                semantic_index = sequence_index // self.semantic_frame_stride
                event = dict(event)
                event["semantic_frame_index"] = int(semantic_index)
                event["semantic_frame_stride"] = int(self.semantic_frame_stride)
                event = _materialize_event_assets(event)
                packet = {"packet_type": "sensor_frame", "source_line": "sensor_replay", "event": event}
                self.pose_queue.put(dict(event))
                for target in (self.object_queue, self.topo_queue):
                    target.put(event)
                self.backend_queue.put(packet)
                self.stats.produced_sensor_frames += 1
                if self.event_log:
                    self.event_log.write({"line": "sensor_replay", "packet": packet})
        except Exception as exc:  # noqa: BLE001
            self.stats.worker_errors.append(f"sensor_replay: {exc}")
        finally:
            for target in (self.pose_queue, self.object_queue, self.topo_queue):
                target.put(None)
            self.backend_queue.put({"packet_type": "source_done", "source_line": "sensor_replay"})


class PoseWorker(threading.Thread):
    def __init__(
        self,
        *,
        input_queue: queue.Queue,
        backend_queue: queue.Queue,
        provider: PoseProvider,
        pose_cache: PoseCache,
        stats: Any,
        event_log: JsonlLog | None = None,
    ):
        super().__init__(name="line1_cuvslam_pose", daemon=True)
        self.input_queue = input_queue
        self.backend_queue = backend_queue
        self.provider = provider
        self.pose_cache = pose_cache
        self.stats = stats
        self.event_log = event_log
        self.final_summary: dict[str, Any] = {}

    def run(self) -> None:
        try:
            while True:
                event = self.input_queue.get()
                if event is None:
                    break
                started = time.perf_counter()
                pose = self.provider.lookup(event)
                sequence_index = _sequence_index(event)
                pose["pose_event_timestamp_ns"] = _timestamp_ns(event)
                pose["pose_event_type"] = str(event.get("event_type") or "")
                pose["pose_event_sequence_index"] = int(sequence_index)
                cache_sequence_index = sequence_index if str(event.get("event_type") or "") == "sensor_frame" else None
                self.pose_cache.put(cache_sequence_index, pose)
                event_type = str(event.get("event_type") or "")
                packet = None
                if event_type == "sensor_frame":
                    packet = {
                        "packet_type": "pose_packet",
                        "source_line": "cuvslam_pose",
                        "sequence_index": sequence_index,
                        "timestamp_ns": _timestamp_ns(event),
                        "pose": pose,
                        "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
                    }
                    self.backend_queue.put(packet)
                self.stats.pose_packets += 1
                if self.event_log:
                    payload = {"line": "cuvslam_pose", "event_type": event_type, "sequence_index": sequence_index}
                    if packet is not None:
                        payload["packet"] = packet
                    self.event_log.write(payload)
        except Exception as exc:  # noqa: BLE001
            if self.event_log:
                self.event_log.write({"line": "cuvslam_pose", "event": "worker_error", "error": str(exc), "traceback": traceback.format_exc()})
            self.stats.worker_errors.append(f"cuvslam_pose: {exc}")
        finally:
            finalize = getattr(self.provider, "finalize", None)
            if callable(finalize):
                try:
                    summary = finalize()
                    if isinstance(summary, dict):
                        self.final_summary = summary
                except Exception as exc:  # noqa: BLE001
                    self.stats.worker_errors.append(f"cuvslam_pose_finalize: {exc}")
            self.backend_queue.put({"packet_type": "source_done", "source_line": "cuvslam_pose"})


class ObjectWorker(threading.Thread):
    def __init__(
        self,
        *,
        input_queue: queue.Queue,
        backend_queue: queue.Queue,
        provider: ObjectObservationProvider,
        pose_cache: PoseCache,
        topology_cache: TopologyCache,
        stats: Any,
        event_log: JsonlLog | None = None,
    ):
        super().__init__(name="line2_yolo_sam_object", daemon=True)
        self.input_queue = input_queue
        self.backend_queue = backend_queue
        self.provider = provider
        self.pose_cache = pose_cache
        self.topology_cache = topology_cache
        self.stats = stats
        self.event_log = event_log
        self.camera_positions: list[list[float]] = []

    def run(self) -> None:
        try:
            while True:
                event = self.input_queue.get()
                if event is None:
                    break
                started = time.perf_counter()
                sequence_index = _sequence_index(event)
                if bool(getattr(self.provider, "requires_pose", False)):
                    pose = _wait_for_exact_pose(self.pose_cache, event, timeout_s=30.0)
                else:
                    pose = _wait_for_exact_pose(self.pose_cache, event, timeout_s=30.0) or self.pose_cache.get_latest()
                if bool(getattr(self.provider, "requires_topology", False)):
                    topology = _wait_for_cache(self.topology_cache, sequence_index, timeout_s=30.0)
                else:
                    topology = self.topology_cache.get(sequence_index)
                observations = self.provider.detect(event, pose=pose, topology=topology)
                if isinstance(pose, dict):
                    position = _as_vec3(pose.get("position"))
                    if position is not None:
                        self.camera_positions.append(position)
                packet = {
                    "packet_type": "object_packet",
                    "source_line": "yolo_sam_object",
                    "sequence_index": sequence_index,
                    "timestamp_ns": _timestamp_ns(event),
                    "observations": observations,
                    "object_mode": getattr(self.provider, "mode", "unknown"),
                    "pose": pose,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
                }
                self.backend_queue.put(packet)
                self.stats.object_packets += 1
                if self.event_log:
                    self.event_log.write({"line": "yolo_sam_object", "packet": packet})
        except Exception as exc:  # noqa: BLE001
            if self.event_log:
                self.event_log.write({"line": "yolo_sam_object", "event": "worker_error", "error": str(exc), "traceback": traceback.format_exc()})
            self.stats.worker_errors.append(f"yolo_sam_object: {exc}")
        finally:
            summary = self._export_provider_tracking_summary()
            if summary is not None:
                self.backend_queue.put(
                    {
                        "packet_type": "object_tracking_summary",
                        "source_line": "yolo_sam_object",
                        "tracking_summary": summary,
                    }
                )
            self.backend_queue.put({"packet_type": "source_done", "source_line": "yolo_sam_object"})

    def _export_provider_tracking_summary(self) -> dict[str, Any] | None:
        builder = getattr(self.provider, "payload_builder", None)
        export = getattr(builder, "export_tracking_summary", None)
        if not callable(export):
            return None
        try:
            return export(
                camera_positions=self.camera_positions,
                min_consecutive_frames=2,
                overlap_filter_enabled=True,
                overlap_iou_threshold=0.05,
                overlap_min_ratio_threshold=0.35,
                motion_filter_enabled=True,
                motion_filter_classes="person",
                motion_unknown_filter_enabled=True,
                motion_min_consecutive_observations=2,
                motion_static_max_center_span_m=1.0,
                motion_static_max_median_step_m=0.35,
                motion_static_max_single_step_m=1.2,
            )
        except Exception as exc:  # noqa: BLE001
            self.stats.worker_errors.append(f"yolo_sam_object_tracking_summary: {exc}")
            return None


class TopoWorker(threading.Thread):
    def __init__(
        self,
        *,
        input_queue: queue.Queue,
        backend_queue: queue.Queue,
        provider: TopologyProvider,
        pose_cache: PoseCache,
        topology_cache: TopologyCache,
        stats: Any,
        event_log: JsonlLog | None = None,
    ):
        super().__init__(name="line3_toposlam", daemon=True)
        self.input_queue = input_queue
        self.backend_queue = backend_queue
        self.provider = provider
        self.pose_cache = pose_cache
        self.topology_cache = topology_cache
        self.stats = stats
        self.event_log = event_log

    def run(self) -> None:
        try:
            while True:
                event = self.input_queue.get()
                if event is None:
                    break
                started = time.perf_counter()
                sequence_index = _sequence_index(event)
                if bool(getattr(self.provider, "requires_pose", False)):
                    pose = _wait_for_exact_pose(self.pose_cache, event, timeout_s=30.0)
                else:
                    pose = _wait_for_exact_pose(self.pose_cache, event, timeout_s=30.0) or self.pose_cache.get_latest()
                topo = self.provider.locate(event, pose=pose)
                self.topology_cache.put(sequence_index, topo)
                packet = {
                    "packet_type": "topo_packet",
                    "source_line": "toposlam",
                    "sequence_index": sequence_index,
                    "timestamp_ns": _timestamp_ns(event),
                    "topology": topo,
                    "topology_mode": getattr(self.provider, "mode", "unknown"),
                    "pose": pose,
                    "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3),
                }
                self.backend_queue.put(packet)
                self.stats.topo_packets += 1
                if self.event_log:
                    self.event_log.write({"line": "toposlam", "packet": packet})
        except Exception as exc:  # noqa: BLE001
            if self.event_log:
                self.event_log.write({"line": "toposlam", "event": "worker_error", "error": str(exc), "traceback": traceback.format_exc()})
            self.stats.worker_errors.append(f"toposlam: {exc}")
        finally:
            self.backend_queue.put({"packet_type": "source_done", "source_line": "toposlam"})


class OnlineNavGraphBuilder:
    def __init__(self, output_dir: Path):
        _ensure_slam_imports()
        import build_nav_graph_nx as nav
        from nav_graph_export_utils import export_graph_contents

        self.output_dir = output_dir.resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.nav = nav
        self.export_graph_contents = export_graph_contents
        self.nav.ensure_networkx()
        config_payload = self.nav.load_config_file(str(SLAM_ROOT / "third_party" / "nav_tools" / self.nav.DEFAULT_CONFIG_PATH))
        section = dict(self.nav.DEFAULT_CONFIG["build"])
        file_section = config_payload.get("build", {}) if isinstance(config_payload, dict) else {}
        if isinstance(file_section, dict):
            section.update(file_section)
        args = SimpleNamespace(command="build")
        for key, value in section.items():
            setattr(args, key, value)
        dynamic_classes = self.nav.build_dynamic_classes(args.extra_dynamic_classes)
        self.graph = self.nav.new_nav_graph(self.nav.build_config(args, dynamic_classes))
        self.topology_index, self.waypoint_index, self.object_index = self.nav.rebuild_spatial_indexes(self.graph)
        self.previous_waypoint = None
        self.graph_output = self.output_dir / "nav_graph.pkl"
        self.contents_output = self.output_dir / "nav_graph_contents.json"
        self.stats_output = self.output_dir / "nav_graph_stats.json"
        self.imported_waypoints = 0
        self.imported_observations = 0

    def append_frame(self, payload: dict[str, Any], frame_idx: int) -> dict[str, str]:
        source_path = str(self.output_dir / f"online_step_{frame_idx:08d}.json")
        self.previous_waypoint = self.nav.append_payload(
            graph=self.graph,
            payload=payload,
            source_path=source_path,
            previous_waypoint=self.previous_waypoint,
            topology_index=self.topology_index,
            waypoint_index=self.waypoint_index,
            object_index=self.object_index,
            sort_key_override=f"{frame_idx:08d}",
        )
        self.imported_waypoints += 1
        detections = payload.get("detections")
        if isinstance(detections, list):
            self.imported_observations += sum(1 for item in detections if isinstance(item, dict))
        return {
            "waypoint_id": str(self.previous_waypoint[0]),
            "topology_id": str(self.previous_waypoint[3]),
        }

    def export_snapshot(self, *, prune_min_waypoints: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
        if prune_min_waypoints > 0:
            pruning = self.nav.prune_topologies_below_waypoint_count(self.graph, min_waypoints=prune_min_waypoints)
        else:
            pruning = {"enabled": False, "min_waypoints": int(prune_min_waypoints)}
        self.nav.write_graph(self.graph, self.graph_output)
        content = self.export_graph_contents(self.graph, self.contents_output, self.graph_output)
        stats = {
            "graph_path": str(self.graph_output),
            "content_path": str(self.contents_output),
            "imported_waypoints": self.imported_waypoints,
            "imported_observations": self.imported_observations,
            "stats": self.nav.graph_stats(self.graph),
            "topology_pruning": pruning,
        }
        self.stats_output.write_text(_json_dumps(stats, indent=2), encoding="utf-8")
        return content, stats


class OnlineGraphBackend(threading.Thread):
    def __init__(
        self,
        *,
        backend_queue: queue.Queue,
        output_dir: Path,
        stats: Any,
        event_log: JsonlLog | None = None,
        flush_every: int = 10,
        waypoint_min_distance_m: float = 0.8,
        waypoint_min_yaw_deg: float = 25.0,
        keep_topology_change: bool = True,
        topology_min_waypoints: int = 0,
        enable_topology_hierarchy: bool = False,
        async_topology_hierarchy: bool = True,
        topology_hierarchy_every_n_fused: int = 60,
        topology_hierarchy_model: str = "gemma4:12b",
        topology_hierarchy_ollama_host: str | None = None,
        topology_hierarchy_timeout_s: float = 180.0,
        topology_hierarchy_max_images: int = 5,
        rerun_dataset_root: Path | None = None,
        rerun_cuvslam_dir: Path | None = None,
        rerun_output_path: Path | None = None,
        export_rerun_enabled: bool = True,
        rerun_max_frames: int = -1,
        object_min_consecutive_frames: int = 2,
        hfov: float = 91.0,
        vfov: float = 65.0,
        expected_semantic_frames: int = 0,
        final_drain_timeout_s: float = 120.0,
    ):
        super().__init__(name="line4_graph_backend", daemon=True)
        _ensure_slam_imports()
        from semantic_topomap.qa_dsg import QaDsgRecorder
        from semantic_topomap.visual_evidence import VisualEvidenceStore

        self.backend_queue = backend_queue
        self.output_dir = output_dir.resolve()
        self.semantic_dir = self.output_dir / "semantic_map"
        self.semantic_dir.mkdir(parents=True, exist_ok=True)
        self.stats = stats
        self.event_log = event_log
        self.flush_every = max(1, int(flush_every))
        self.waypoint_min_distance_m = max(0.0, float(waypoint_min_distance_m))
        self.waypoint_min_yaw_deg = max(0.0, float(waypoint_min_yaw_deg))
        self.keep_topology_change = bool(keep_topology_change)
        self.topology_min_waypoints = max(0, int(topology_min_waypoints))
        self.enable_topology_hierarchy = bool(enable_topology_hierarchy)
        self.async_topology_hierarchy = bool(async_topology_hierarchy)
        self.topology_hierarchy_every_n_fused = max(1, int(topology_hierarchy_every_n_fused))
        self.topology_hierarchy_model = str(topology_hierarchy_model or "gemma4:12b")
        self.topology_hierarchy_ollama_host = topology_hierarchy_ollama_host
        self.topology_hierarchy_timeout_s = float(topology_hierarchy_timeout_s)
        self.topology_hierarchy_max_images = int(topology_hierarchy_max_images)
        self.hfov = float(hfov)
        self.vfov = float(vfov)
        self.expected_semantic_frames = max(0, int(expected_semantic_frames))
        self.final_drain_timeout_s = max(1.0, float(final_drain_timeout_s))
        self.rerun_dataset_root = (rerun_dataset_root or output_dir).resolve()
        self.rerun_cuvslam_dir = rerun_cuvslam_dir.resolve() if rerun_cuvslam_dir is not None else (self.output_dir / "cuvslam")
        self.rerun_output_path = rerun_output_path.resolve() if rerun_output_path is not None else (self.output_dir / "rerun" / "semantic_topomap_replay.rrd")
        self.export_rerun_enabled = bool(export_rerun_enabled)
        self.rerun_max_frames = int(rerun_max_frames)
        self.nav_builder = BackendNavGraphBuilder(self.semantic_dir)
        self.visual_evidence = VisualEvidenceStore(self.semantic_dir / "visual_evidence")
        self.topology_caption_cache_dir = self.semantic_dir / "visual_evidence" / "topology_caption_cache"
        self.qa_dsg_output_dir = self.semantic_dir / "qa_dsg"
        self.qa_recorder = QaDsgRecorder(self.qa_dsg_output_dir, live_every_n_frames=self.flush_every, reset=True)
        self.object_state = OnlineObjectStateManager(
            output_path=self.semantic_dir / "object3d_tracking_summary.json",
            min_consecutive_frames=int(object_min_consecutive_frames),
        )
        self.waypoint_sampler = OnlineWaypointSampler(
            min_distance_m=self.waypoint_min_distance_m,
            min_yaw_deg=self.waypoint_min_yaw_deg,
            keep_topology_change=self.keep_topology_change,
        )
        self.final_exporter = FinalExporter(
            semantic_dir=self.semantic_dir,
            qa_dsg_output_dir=self.qa_dsg_output_dir,
            enable_topology_hierarchy=self.enable_topology_hierarchy,
            topology_hierarchy_model=self.topology_hierarchy_model,
            topology_hierarchy_ollama_host=self.topology_hierarchy_ollama_host,
            topology_hierarchy_timeout_s=self.topology_hierarchy_timeout_s,
            topology_hierarchy_max_images=self.topology_hierarchy_max_images,
            topology_hierarchy_caption_cache_dir=self.topology_caption_cache_dir,
        )
        self._remove_stale_final_visual_outputs()
        self.pending: dict[int, dict[str, Any]] = {}
        self.done_sources: set[str] = set()
        self.expected_sources = {"sensor_replay", "cuvslam_pose", "yolo_sam_object", "toposlam"}
        self.raw_payloads: list[tuple[int, dict[str, Any]]] = []
        self.kept_raw_payloads: list[tuple[int, dict[str, Any]]] = []
        self.provider_tracking_summary: dict[str, Any] | None = None
        self.final_summary: dict[str, Any] = {}
        self.semantic_sources = {"sensor_replay", "yolo_sam_object", "toposlam"}
        self._hierarchy_lock = threading.Lock()
        self._hierarchy_thread: threading.Thread | None = None
        self._hierarchy_pending = False
        self._latest_hierarchy_result: tuple[Any, dict[str, Any], dict[str, Any]] | None = None
        self._async_hierarchy_runs: list[dict[str, Any]] = []
        self.received_sensor_frames = 0
        self.received_object_packets = 0
        self.received_topo_packets = 0

    @staticmethod
    def _topology_signature(content: dict[str, Any]) -> tuple[tuple[str, int], ...]:
        topologies = content.get("topologies") if isinstance(content.get("topologies"), list) else []
        signature: list[tuple[str, int]] = []
        for item in topologies:
            if not isinstance(item, dict):
                continue
            topology_id = str(item.get("topology_id") or "")
            waypoint_ids = item.get("waypoint_ids") if isinstance(item.get("waypoint_ids"), list) else []
            if not topology_id:
                continue
            signature.append((topology_id, len(waypoint_ids)))
        signature.sort()
        return tuple(signature)

    def run(self) -> None:
        done_wait_started: float | None = None
        try:
            while True:
                try:
                    packet = self.backend_queue.get(timeout=0.1)
                    done_wait_started = None
                except queue.Empty:
                    semantic_done = self.semantic_sources.issubset(self.done_sources)
                    received_all_expected = (
                        self.expected_semantic_frames > 0 and self._received_all_expected_packets()
                    )
                    if semantic_done:
                        if self._received_all_expected_packets():
                            break
                        if done_wait_started is None:
                            done_wait_started = time.monotonic()
                        elif time.monotonic() - done_wait_started >= self.final_drain_timeout_s:
                            self.stats.worker_errors.append(
                                "graph_backend_final_drain_timeout: "
                                f"expected_semantic_frames={self.expected_semantic_frames}, "
                                f"received_sensor_frames={self.received_sensor_frames}, "
                                f"received_object_packets={self.received_object_packets}, "
                                f"received_topo_packets={self.received_topo_packets}, "
                                f"done_sources={sorted(self.done_sources)}"
                            )
                            break
                    elif received_all_expected:
                        if done_wait_started is None:
                            done_wait_started = time.monotonic()
                        elif time.monotonic() - done_wait_started >= min(5.0, self.final_drain_timeout_s):
                            self.stats.worker_warnings.append(
                                "graph_backend_missing_source_done_after_all_expected_packets: "
                                f"expected_semantic_frames={self.expected_semantic_frames}, "
                                f"received_sensor_frames={self.received_sensor_frames}, "
                                f"received_object_packets={self.received_object_packets}, "
                                f"received_topo_packets={self.received_topo_packets}, "
                                f"done_sources={sorted(self.done_sources)}"
                            )
                            break
                    continue
                packet_type = packet.get("packet_type")
                if packet_type == "runtime_stop":
                    self.done_sources = set(self.expected_sources)
                    continue
                if packet_type == "source_done":
                    self.done_sources.add(str(packet.get("source_line")))
                    continue
                self._record_packet(packet)
                self._try_fuse_completed()
        except Exception as exc:  # noqa: BLE001
            if self.event_log:
                self.event_log.write({"line": "graph_backend", "event": "worker_error", "error": str(exc), "traceback": traceback.format_exc()})
            self.stats.worker_errors.append(f"graph_backend: {exc}")
        finally:
            self._try_fuse_completed()
            self._mark_incomplete()
            try:
                self.final_summary = self.finalize_outputs()
            except Exception as exc:  # noqa: BLE001
                self.stats.worker_errors.append(f"graph_backend_finalize: {exc}")

    def _received_all_expected_packets(self) -> bool:
        if self.expected_semantic_frames <= 0:
            return True
        return (
            self.received_sensor_frames >= self.expected_semantic_frames
            and self.received_object_packets >= self.expected_semantic_frames
            and self.received_topo_packets >= self.expected_semantic_frames
        )

    def _record_packet(self, packet: dict[str, Any]) -> None:
        if self.event_log:
            self.event_log.write({"line": "graph_backend_input", "packet": packet})
        if packet.get("packet_type") == "sensor_frame":
            event = packet.get("event")
            if not isinstance(event, dict):
                return
            sequence_index = _sequence_index(event)
            self.pending.setdefault(sequence_index, {})["sensor"] = event
            self.received_sensor_frames += 1
            return
        if packet.get("packet_type") == "object_tracking_summary":
            summary = packet.get("tracking_summary")
            if isinstance(summary, dict):
                self.provider_tracking_summary = summary
            return
        sequence_index = _int_or_default(packet.get("sequence_index"), -1)
        if sequence_index < 0:
            return
        entry = self.pending.setdefault(sequence_index, {})
        if packet.get("packet_type") == "pose_packet":
            entry["pose"] = packet
        elif packet.get("packet_type") == "object_packet":
            entry["objects"] = packet
            self.received_object_packets += 1
        elif packet.get("packet_type") == "topo_packet":
            entry["topo"] = packet
            self.received_topo_packets += 1

    def _try_fuse_completed(self) -> None:
        ready = [
            sequence_index
            for sequence_index, entry in self.pending.items()
            if all(key in entry for key in ("sensor", "objects", "topo"))
        ]
        for sequence_index in sorted(ready):
            entry = self.pending.pop(sequence_index)
            self._fuse_one(sequence_index, entry)

    def _mark_incomplete(self) -> None:
        self.stats.incomplete_frames += len(self.pending)
        if self.pending and self.event_log:
            for sequence_index, entry in sorted(self.pending.items()):
                self.event_log.write(
                    {
                        "line": "graph_backend",
                        "event": "incomplete_frame",
                        "sequence_index": sequence_index,
                        "missing": [key for key in ("sensor", "objects", "topo") if key not in entry],
                    }
                )
        self.pending.clear()

    def _fuse_one(self, sequence_index: int, entry: dict[str, Any]) -> None:
        sensor = entry["sensor"]
        object_packet = entry["objects"]
        topo_packet = entry["topo"]
        payload = self._build_payload(sensor, object_packet, topo_packet)
        self.visual_evidence.record_object_candidates(sequence_index, payload)
        self.qa_recorder.record_frame(sequence_index, payload)
        semantic_index = _safe_int(sensor.get("semantic_frame_index"), sequence_index)
        self.object_state.update(sequence_index, payload, sample_index=semantic_index)
        self.raw_payloads.append((int(semantic_index), payload))
        self.stats.fused_payloads += 1

        keep, reasons = self.waypoint_sampler.should_keep(payload, sequence_index)
        payload["online_waypoint_keep"] = bool(keep)
        payload["online_waypoint_reasons"] = reasons
        if keep:
            tracking_snapshot = self.object_state.snapshot_tracking_summary()
            nav_payload = self.object_state.filter_payload_for_nav_graph(payload, sequence_index, tracking_snapshot)
            waypoint_info = self.nav_builder.append_frame(nav_payload, sequence_index)
            self.visual_evidence.record_waypoint_image(
                waypoint_id=waypoint_info["waypoint_id"],
                topology_id=waypoint_info["topology_id"],
                frame_index=sequence_index,
                payload=nav_payload,
            )
            self.stats.kept_waypoints += 1
            self.kept_raw_payloads.append((int(semantic_index), payload))
            self.waypoint_sampler.mark_kept(payload, sequence_index, reasons)
            self._maybe_schedule_async_hierarchy()
        else:
            self.stats.skipped_waypoints += 1

        if self.event_log:
            self.event_log.write(
                {
                    "line": "graph_backend",
                    "event": "fused_payload",
                    "sequence_index": sequence_index,
                    "kept_waypoint": keep,
                    "reasons": reasons,
                    "class_node": payload.get("class_node"),
                    "detection_count": len(payload.get("detections", [])) if isinstance(payload.get("detections"), list) else 0,
                }
            )
        if self.stats.fused_payloads % self.flush_every == 0:
            self.flush_live_outputs()

    def _build_payload(
        self,
        sensor: dict[str, Any],
        object_packet: dict[str, Any],
        topo_packet: dict[str, Any],
    ) -> dict[str, Any]:
        pose = object_packet.get("pose") if isinstance(object_packet.get("pose"), dict) else {}
        if not pose:
            pose = topo_packet.get("pose") if isinstance(topo_packet.get("pose"), dict) else {}
        position = _as_vec3(pose.get("position")) or [0.0, 0.0, 0.0]
        rotation = _as_vec4(pose.get("rotation")) or [1.0, 0.0, 0.0, 0.0]
        topology = topo_packet.get("topology") if isinstance(topo_packet.get("topology"), dict) else {}
        detections = [
            self._observation_to_detection(obs, position, sensor)
            for obs in object_packet.get("observations", [])
            if isinstance(obs, dict)
        ]
        return {
            "timestamp": str(_timestamp_ns(sensor)),
            "position": position,
            "rotation": rotation,
            "camera_view": {
                "frame": "front_camera_optical",
                "position": position,
                "rotation_wxyz": rotation,
                "hfov_deg": self.hfov,
                "vfov_deg": self.vfov,
                "camera_model": "front_zed_optical",
            },
            "image_path": _asset_path(sensor, "front_rgb"),
            "rear_image_path": _asset_path(sensor, "rear_rgb"),
            "depth_path": _asset_path(sensor, "depth"),
            "lidar_path": _asset_path(sensor, "lidar_scan"),
            "depth_source": "runtime_depth" if _asset_exists(sensor, "depth") else "missing_depth",
            "detections": detections,
            "class_node": str(topology.get("class_node") or "node_0"),
            "slam": {
                "slam_frame_id": _safe_int(
                    pose.get("matched_frame_id"),
                    _safe_int(sensor.get("frame_ids", {}).get("slam_frame_id") if isinstance(sensor.get("frame_ids"), dict) else None),
                ),
                "zed_frame_id": _safe_int(sensor.get("frame_ids", {}).get("zed_frame_id") if isinstance(sensor.get("frame_ids"), dict) else None),
                "jetson_timestamp_ns": _safe_int(
                    sensor.get("sync", {}).get("jetson_timestamp_ns") if isinstance(sensor.get("sync"), dict) else None,
                    _safe_int(sensor.get("jetson_timestamp_ns"), _timestamp_ns(sensor)),
                ),
                "zed_image_timestamp_ns": _safe_int(
                    sensor.get("sync", {}).get("zed_image_timestamp_ns") if isinstance(sensor.get("sync"), dict) else None,
                    _safe_int(sensor.get("zed_image_timestamp_ns")),
                ),
                "slam_timestamp_ns": _safe_int(
                    pose.get("track_timestamp_ns"),
                    _safe_int(sensor.get("sync", {}).get("slam_timestamp_ns") if isinstance(sensor.get("sync"), dict) else None),
                ),
                "pose_source": pose.get("pose_source"),
            },
            "online": {
                "sensor_sequence_index": _sequence_index(sensor),
                "sync_id": sensor.get("sync_id"),
                "pose_source": pose.get("pose_source"),
                "object_mode": object_packet.get("object_mode"),
                "topology_source": topology.get("topology_source"),
                "topology_state": topology.get("topology_state"),
                "topology_stable_min_waypoints": int(self.topology_min_waypoints),
                "slam_frame_id": _safe_int(
                    pose.get("matched_frame_id"),
                    _safe_int(sensor.get("frame_ids", {}).get("slam_frame_id") if isinstance(sensor.get("frame_ids"), dict) else None),
                ),
                "zed_frame_id": _safe_int(sensor.get("frame_ids", {}).get("zed_frame_id") if isinstance(sensor.get("frame_ids"), dict) else None),
                "recorded_frame_index": _safe_int(sensor.get("frame_ids", {}).get("recorded_frame_index") if isinstance(sensor.get("frame_ids"), dict) else None),
                "jetson_timestamp_ns": _safe_int(
                    sensor.get("sync", {}).get("jetson_timestamp_ns") if isinstance(sensor.get("sync"), dict) else None,
                    _safe_int(sensor.get("jetson_timestamp_ns"), _timestamp_ns(sensor)),
                ),
                "zed_image_timestamp_ns": _safe_int(
                    sensor.get("sync", {}).get("zed_image_timestamp_ns") if isinstance(sensor.get("sync"), dict) else None,
                    _safe_int(sensor.get("zed_image_timestamp_ns")),
                ),
                "alignment_timestamp_ns": _safe_int(
                    sensor.get("sync", {}).get("alignment_timestamp_ns") if isinstance(sensor.get("sync"), dict) else None
                ),
                "slam_timestamp_ns": _safe_int(pose.get("track_timestamp_ns")),
                "front_rgb": _asset_path(sensor, "front_rgb"),
                "rear_rgb": _asset_path(sensor, "rear_rgb"),
                "lidar_scan": _asset_path(sensor, "lidar_scan"),
                "asset_source_boundary": "runtime_replay_cache",
            },
        }

    @staticmethod
    def _observation_to_detection(obs: dict[str, Any], pose_position: list[float], sensor: dict[str, Any]) -> dict[str, Any]:
        relative = _as_vec3(obs.get("relative_position")) or [1.0, 0.0, 0.5]
        global_position = _as_vec3(obs.get("global_position"))
        if global_position is None:
            global_position = [
                float(pose_position[0]) + float(relative[0]),
                float(pose_position[1]) + float(relative[1]),
                float(pose_position[2]) + float(relative[2]),
            ]
        extent = _as_vec3(obs.get("bbox_3d_extent")) or [0.35, 0.35, 0.7]
        center = _as_vec3(obs.get("bbox_3d_center")) or global_position
        corners = obs.get("bbox_3d_corners")
        if not isinstance(corners, list) or not corners:
            corners = OnlineGraphBackend._bbox_corners(center, extent)
        return {
            "class_name": str(obs.get("class_name") or "object"),
            "bbox": obs.get("bbox") if isinstance(obs.get("bbox"), dict) else {},
            "confidence": _float_or_default(obs.get("confidence"), 0.5),
            "global_position": global_position,
            "depth": _safe_float(obs.get("depth")),
            "test_img_file": obs.get("source_image_path") or _asset_path(sensor, "front_rgb"),
            "global_position_method": obs.get("global_position_method") or "online_observation_fused_with_pose",
            "support_point_count": _int_or_default(obs.get("support_point_count"), 0),
            "mask_area": _int_or_default(obs.get("mask_area"), 0),
            "bbox_3d_center": center,
            "bbox_3d_extent": extent,
            "bbox_3d_corners": corners,
            "global_points_sample": obs.get("global_points_sample") if isinstance(obs.get("global_points_sample"), list) else [],
            "object3d_track_id": obs.get("object3d_track_id"),
            "estimation_metadata": obs.get("estimation_metadata") if isinstance(obs.get("estimation_metadata"), dict) else {},
        }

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

    def _should_keep_waypoint(self, payload: dict[str, Any], sequence_index: int) -> tuple[bool, list[str]]:
        reasons: list[str] = []
        position = _as_vec3(payload.get("position"))
        yaw = _yaw_deg_from_quat_wxyz(_as_vec4(payload.get("rotation")))
        topology = str(payload.get("class_node") or "")

        if self.last_kept_payload is None:
            reasons.append("first")
        if position is None:
            reasons.append("missing_position")
        elif self.last_kept_position is not None:
            distance = float(np.linalg.norm(np.asarray(position) - np.asarray(self.last_kept_position)))
            if distance >= self.waypoint_min_distance_m:
                reasons.append("distance")
        if yaw is not None and self.last_kept_yaw is not None:
            if _angle_delta_deg(yaw, self.last_kept_yaw) >= self.waypoint_min_yaw_deg:
                reasons.append("yaw")
        if self.keep_topology_change and topology and self.last_kept_topology and topology != self.last_kept_topology:
            reasons.append("topology_change")

        if not reasons and sequence_index == 0:
            reasons.append("first_index")
        return bool(reasons), sorted(set(reasons))

    def _update_last_kept(self, payload: dict[str, Any]) -> None:
        self.last_kept_payload = payload
        self.last_kept_position = _as_vec3(payload.get("position"))
        self.last_kept_yaw = _yaw_deg_from_quat_wxyz(_as_vec4(payload.get("rotation")))
        self.last_kept_topology = str(payload.get("class_node") or "")

    def _maybe_schedule_async_hierarchy(self, *, force: bool = False) -> None:
        if not (self.enable_topology_hierarchy and self.async_topology_hierarchy):
            return
        if self._hierarchy_thread is not None and self._hierarchy_thread.is_alive():
            return
        if not force and self.stats.fused_payloads % self.topology_hierarchy_every_n_fused != 0:
            return
        try:
            content, _stats = self.nav_builder.export_snapshot(prune_min_waypoints=self.topology_min_waypoints)
        except Exception as exc:  # noqa: BLE001
            self.stats.worker_errors.append(f"async_hierarchy_snapshot: {exc}")
            return
        if not content.get("topologies"):
            return
        graph_copy = copy.deepcopy(self.nav_builder.graph)
        content_copy = copy.deepcopy(content)
        run_index = len(self._async_hierarchy_runs) + 1
        output_dir = self.semantic_dir / "async_topology_hierarchy" / f"run_{run_index:04d}"
        self._hierarchy_pending = True

        def _run() -> None:
            started = time.perf_counter()
            run_summary: dict[str, Any] = {
                "run_index": run_index,
                "fused_payloads": self.stats.fused_payloads,
                "topology_count": len(content_copy.get("topologies", [])),
                "output_dir": str(output_dir),
            }
            try:
                hierarchy_graph, hierarchy_summary = self.final_exporter.attach_topology_hierarchy_to_graph(
                    graph=graph_copy,
                    nav_contents=content_copy,
                    output_dir=output_dir,
                )
                run_summary["ok"] = True
                run_summary["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
                run_summary["hierarchy_summary"] = hierarchy_summary
                with self._hierarchy_lock:
                    self._latest_hierarchy_result = (hierarchy_graph, content_copy, hierarchy_summary)
            except Exception as exc:  # noqa: BLE001
                run_summary["ok"] = False
                run_summary["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
                run_summary["error"] = str(exc)
                self.stats.worker_errors.append(f"async_topology_hierarchy: {exc}")
            finally:
                with self._hierarchy_lock:
                    self._async_hierarchy_runs.append(run_summary)
                    self._hierarchy_pending = False

        self._hierarchy_thread = threading.Thread(target=_run, name="line4_async_llm_topology_hierarchy", daemon=True)
        self._hierarchy_thread.start()

    def _join_async_hierarchy(self) -> None:
        thread = self._hierarchy_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(1.0, self.topology_hierarchy_timeout_s + 10.0))
            if thread.is_alive():
                self.stats.worker_errors.append("async_topology_hierarchy: did not finish before finalize timeout")

    def _remove_stale_final_visual_outputs(self) -> None:
        final_outputs = [
            self.semantic_dir / "nav_graph_visualization_3d.html",
            self.semantic_dir / "object3d_global_map.html",
            self.rerun_output_path,
            self.rerun_output_path.with_suffix(".summary.json"),
        ]
        for path in final_outputs:
            try:
                if path.exists() and path.is_file():
                    path.unlink()
            except Exception as exc:  # noqa: BLE001
                self.stats.worker_errors.append(f"remove_stale_final_visual_output:{path}: {exc}")

    def flush_live_outputs(self) -> dict[str, Any]:
        # Runtime flushes only keep machine-readable state fresh; HTML/RRD are final-only outputs.
        content, stats = self.nav_builder.export_snapshot(prune_min_waypoints=0)
        self.visual_evidence.attach_to_nav_contents(content)
        self.nav_builder.contents_output.write_text(_json_dumps(content, indent=2), encoding="utf-8")
        tracking_summary = self.object_state.write_summary()
        self.visual_evidence.finalize_objects(tracking_summary)
        self.final_exporter.export_qa(
            nav_contents_path=self.nav_builder.contents_output,
            tracking_summary_path=self.object_state.output_path,
            mapping_events_path=self.qa_recorder.events_path,
            write_live_snapshot=False,
        )
        return stats

    def finalize_outputs(self) -> dict[str, Any]:
        base_tracking_summary = (
            self.provider_tracking_summary
            if isinstance(self.provider_tracking_summary, dict)
            else self.object_state.snapshot_tracking_summary()
        )
        tracking_summary = self.object_state.apply_disappearance_filter(
            payloads=self.raw_payloads,
            tracking_summary=base_tracking_summary,
            enabled=True,
            max_observation_distance_m=3.0,
            position_tolerance_m=1.0,
            match_distance_m=1.0,
            min_visible_misses=2,
            fov_margin_deg=8.0,
            hfov=self.hfov,
            vfov=self.vfov,
        )
        tracking_summary = self.object_state.write_external_summary(tracking_summary)
        self.visual_evidence.finalize_objects(tracking_summary)
        filtered_kept_payloads = [
            (frame_idx, self.object_state.filter_payload_for_nav_graph(payload, frame_idx, tracking_summary))
            for frame_idx, payload in self.kept_raw_payloads
        ]
        self.nav_builder.reset()
        for frame_idx, payload in filtered_kept_payloads:
            original_frame_idx = _safe_int(
                payload.get("online", {}).get("sensor_sequence_index") if isinstance(payload.get("online"), dict) else None,
                frame_idx,
            )
            waypoint_info = self.nav_builder.append_frame(payload, int(original_frame_idx))
            self.visual_evidence.record_waypoint_image(
                waypoint_id=waypoint_info["waypoint_id"],
                topology_id=waypoint_info["topology_id"],
                frame_index=int(original_frame_idx),
                payload=payload,
            )
        content, stats = self.nav_builder.export_snapshot(prune_min_waypoints=self.topology_min_waypoints)
        self.visual_evidence.attach_to_nav_contents(content)
        self.nav_builder.contents_output.write_text(_json_dumps(content, indent=2), encoding="utf-8")
        current_topology_signature = self._topology_signature(content)
        hierarchy_summary: dict[str, Any]
        if self.enable_topology_hierarchy and self.async_topology_hierarchy:
            # Warm caption cache for the final filtered topology snapshot before
            # the synchronous final export runs. This keeps the final behavior
            # unchanged while avoiding a second full topology-caption pass when
            # earlier async results were produced from stale intermediate graphs.
            self._join_async_hierarchy()
            with self._hierarchy_lock:
                latest_async = self._latest_hierarchy_result
            latest_signature = (
                self._topology_signature(latest_async[1]) if latest_async is not None else ()
            )
            if latest_async is None or latest_signature != current_topology_signature:
                self._maybe_schedule_async_hierarchy(force=True)
                self._join_async_hierarchy()
        async_result = None
        async_result_matches_current = False
        with self._hierarchy_lock:
            async_result = self._latest_hierarchy_result
        if async_result is not None:
            _hierarchy_graph, source_content, _hierarchy_summary = async_result
            async_topology_signature = self._topology_signature(source_content)
            if async_topology_signature == current_topology_signature:
                async_result_matches_current = True
            else:
                self.stats.worker_warnings.append(
                    "async_topology_hierarchy_stale_result_ignored: "
                    f"async={list(async_topology_signature)} current={list(current_topology_signature)}"
                )
                async_result = None
        content, hierarchy_summary = self.final_exporter.maybe_attach_topology_hierarchy(
            nav_builder=self.nav_builder,
            nav_contents=content,
            visual_evidence=self.visual_evidence,
        )
        self.nav_builder.contents_output.write_text(_json_dumps(content, indent=2), encoding="utf-8")
        stats["stats"] = self.nav_builder.nav.graph_stats(self.nav_builder.graph)
        stats["llm_topology_hierarchy"] = hierarchy_summary
        stats["async_llm_topology_hierarchy"] = {
            "enabled": bool(self.enable_topology_hierarchy and self.async_topology_hierarchy),
            "runs": list(self._async_hierarchy_runs),
            "used_latest_result": False,
            "latest_result_matches_current_topology": async_result_matches_current,
            "role": "caption_cache_warmup",
            "warnings": [
                item
                for item in list(self.stats.worker_warnings)
                if str(item).startswith("async_topology_hierarchy_")
            ],
        }
        stats["object3d_tracking_summary_json"] = str(self.object_state.output_path)
        stats["object3d_raw_object_count"] = tracking_summary.get("raw_object_count")
        stats["object3d_stable_object_count"] = tracking_summary.get("object_count")
        stats["object3d_min_consecutive_frames"] = tracking_summary.get("postprocess", {}).get("min_consecutive_frames")
        stats["object3d_nav_graph_filter"] = self.object_state.nav_filter_summary(
            input_payloads=self.kept_raw_payloads,
            filtered_payloads=filtered_kept_payloads,
            tracking_summary=tracking_summary,
        )
        stats["waypoint_sampling"] = self.waypoint_sampler.summary(
            input_frames=len(self.raw_payloads),
            kept_waypoints=len(self.kept_raw_payloads),
        )
        # Browser HTML and Rerun RRD are intentionally generated once, after all frames finish.
        html_outputs = self.final_exporter.export_html(
            nav_contents=content,
            tracking_summary=tracking_summary,
        )
        stats.update(html_outputs)
        qa_summary = self.final_exporter.export_qa(
            nav_contents_path=self.nav_builder.contents_output,
            tracking_summary_path=self.object_state.output_path,
            mapping_events_path=self.qa_recorder.events_path,
            write_live_snapshot=False,
        )
        stats["visual_evidence"] = self.visual_evidence.summary()
        stats["qa_dsg"] = qa_summary
        stats["backend_packet_counts"] = {
            "expected_semantic_frames": self.expected_semantic_frames,
            "received_sensor_frames": self.received_sensor_frames,
            "received_object_packets": self.received_object_packets,
            "received_topo_packets": self.received_topo_packets,
        }
        if self.export_rerun_enabled:
            stats["rerun"] = self.final_exporter.export_rerun(
                dataset_root=self.rerun_dataset_root,
                cuvslam_dir=self.rerun_cuvslam_dir,
                output_path=self.rerun_output_path,
                max_frames=self.rerun_max_frames,
                show_hierarchy=bool(content.get("topologies") or content.get("semantic_regions")),
            )
        else:
            stats["rerun"] = {"enabled": False, "skipped": True}
        self.nav_builder.stats_output.write_text(_json_dumps(stats, indent=2), encoding="utf-8")
        return stats


def _process_event_log(path: str | None, lock: Any | None) -> JsonlLog | None:
    if not path:
        return None
    return JsonlLog(Path(path), mode="a", lock=lock)


def _process_ready(ready_queue: Any | None, name: str, *, status: str = "ready", error: str | None = None) -> None:
    if ready_queue is None:
        return
    payload: dict[str, Any] = {"process": name, "status": status, "timestamp": time.time()}
    if error:
        payload["error"] = error
    ready_queue.put(payload)


def _wait_for_process_ready(
    *,
    ready_queue: Any,
    expected: set[str],
    timeout_s: float,
    stats: Any,
) -> tuple[list[dict[str, Any]], set[str]]:
    pending = set(expected)
    ready_events: list[dict[str, Any]] = []
    deadline = time.monotonic() + max(1.0, float(timeout_s))
    while pending:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            stats.worker_errors.append(f"process_startup_timeout: waiting_for={sorted(pending)}")
            break
        try:
            raw_event = ready_queue.get(timeout=min(1.0, remaining))
        except queue.Empty:
            continue
        event = dict(raw_event) if isinstance(raw_event, dict) else {"process": "unknown", "status": str(raw_event)}
        ready_events.append(event)
        process_name = str(event.get("process") or "")
        status = str(event.get("status") or "")
        if process_name in pending:
            pending.remove(process_name)
        if status == "error":
            stats.worker_errors.append(f"{process_name}_startup: {event.get('error', 'unknown error')}")
    return ready_events, pending


def _process_sensor_producer(
    *,
    events: list[dict[str, Any]],
    pose_queue: Any,
    object_queue: Any,
    topo_queue: Any,
    backend_queue: Any,
    stats: Any,
    event_log_path: str | None,
    event_log_lock: Any | None,
    no_sleep: bool,
    speed: float,
    semantic_frame_stride: int,
) -> None:
    event_log = _process_event_log(event_log_path, event_log_lock)
    worker = SensorProducer(
        events=events,
        pose_queue=pose_queue,
        object_queue=object_queue,
        topo_queue=topo_queue,
        backend_queue=backend_queue,
        stats=stats,
        event_log=event_log,
        no_sleep=no_sleep,
        speed=speed,
        semantic_frame_stride=semantic_frame_stride,
    )
    worker.run()
    if event_log is not None:
        event_log.close()


def _process_pose_worker(
    *,
    input_queue: Any,
    backend_queue: Any,
    ready_queue: Any | None,
    runtime_cfg: OnlineRuntimeConfig,
    pose_store: Any,
    pose_lock: Any,
    stats: Any,
    event_log_path: str | None,
    event_log_lock: Any | None,
    summary_store: Any,
) -> None:
    event_log = None
    try:
        event_log = _process_event_log(event_log_path, event_log_lock)
        provider = _make_pose_provider(runtime_cfg)
        worker = PoseWorker(
            input_queue=input_queue,
            backend_queue=backend_queue,
            provider=provider,
            pose_cache=PoseCache(pose_store, pose_lock),
            stats=stats,
            event_log=event_log,
        )
        _process_ready(ready_queue, "cuvslam_pose")
        worker.run()
        summary_store["pose_backend"] = dict(worker.final_summary)
    except Exception as exc:  # noqa: BLE001
        _process_ready(ready_queue, "cuvslam_pose", status="error", error=str(exc))
        stats.worker_errors.append(f"cuvslam_pose_process_init: {exc}")
        backend_queue.put({"packet_type": "source_done", "source_line": "cuvslam_pose"})
    finally:
        if event_log is not None:
            event_log.close()


def _process_object_worker(
    *,
    input_queue: Any,
    backend_queue: Any,
    ready_queue: Any | None,
    runtime_cfg: OnlineRuntimeConfig,
    pose_store: Any,
    pose_lock: Any,
    topology_store: Any,
    topology_lock: Any,
    stats: Any,
    event_log_path: str | None,
    event_log_lock: Any | None,
    summary_store: Any,
) -> None:
    event_log = None
    try:
        event_log = _process_event_log(event_log_path, event_log_lock)
        provider = _make_object_provider(runtime_cfg)
        summary_store["object_provider_diagnostics"] = (
            provider.diagnostics() if callable(getattr(provider, "diagnostics", None)) else {}
        )
        worker = ObjectWorker(
            input_queue=input_queue,
            backend_queue=backend_queue,
            provider=provider,
            pose_cache=PoseCache(pose_store, pose_lock),
            topology_cache=TopologyCache(topology_store, topology_lock),
            stats=stats,
            event_log=event_log,
        )
        _process_ready(ready_queue, "yolo_sam_object")
        worker.run()
        summary_store["object_provider_diagnostics"] = (
            provider.diagnostics() if callable(getattr(provider, "diagnostics", None)) else {}
        )
    except Exception as exc:  # noqa: BLE001
        _process_ready(ready_queue, "yolo_sam_object", status="error", error=str(exc))
        stats.worker_errors.append(f"yolo_sam_object_process_init: {exc}")
        backend_queue.put({"packet_type": "source_done", "source_line": "yolo_sam_object"})
    finally:
        if event_log is not None:
            event_log.close()


def _process_topo_worker(
    *,
    input_queue: Any,
    backend_queue: Any,
    ready_queue: Any | None,
    runtime_cfg: OnlineRuntimeConfig,
    pose_store: Any,
    pose_lock: Any,
    topology_store: Any,
    topology_lock: Any,
    stats: Any,
    event_log_path: str | None,
    event_log_lock: Any | None,
    summary_store: Any,
) -> None:
    event_log = None
    try:
        event_log = _process_event_log(event_log_path, event_log_lock)
        provider = _make_topology_provider(runtime_cfg)
        summary_store["topology_provider_diagnostics"] = (
            provider.diagnostics() if callable(getattr(provider, "diagnostics", None)) else {}
        )
        worker = TopoWorker(
            input_queue=input_queue,
            backend_queue=backend_queue,
            provider=provider,
            pose_cache=PoseCache(pose_store, pose_lock),
            topology_cache=TopologyCache(topology_store, topology_lock),
            stats=stats,
            event_log=event_log,
        )
        _process_ready(ready_queue, "toposlam")
        worker.run()
        summary_store["topology_provider_diagnostics"] = (
            provider.diagnostics() if callable(getattr(provider, "diagnostics", None)) else {}
        )
    except Exception as exc:  # noqa: BLE001
        _process_ready(ready_queue, "toposlam", status="error", error=str(exc))
        stats.worker_errors.append(f"toposlam_process_init: {exc}")
        backend_queue.put({"packet_type": "source_done", "source_line": "toposlam"})
    finally:
        if event_log is not None:
            event_log.close()


def _process_graph_backend(
    *,
    backend_queue: Any,
    ready_queue: Any | None,
    output_dir: Path,
    stats: Any,
    event_log_path: str | None,
    event_log_lock: Any | None,
    flush_every: int,
    waypoint_min_distance_m: float,
    waypoint_min_yaw_deg: float,
    keep_topology_change: bool,
    topology_min_waypoints: int,
    enable_topology_hierarchy: bool,
    async_topology_hierarchy: bool,
    topology_hierarchy_every_n_fused: int,
    topology_hierarchy_model: str,
    topology_hierarchy_ollama_host: str | None,
    topology_hierarchy_timeout_s: float,
    topology_hierarchy_max_images: int,
    rerun_dataset_root: Path | None,
    rerun_cuvslam_dir: Path | None,
    rerun_output_path: Path | None,
    export_rerun_enabled: bool,
    rerun_max_frames: int,
    object_min_consecutive_frames: int,
    hfov: float,
    vfov: float,
    expected_semantic_frames: int,
    summary_store: Any,
) -> None:
    event_log = None
    try:
        event_log = _process_event_log(event_log_path, event_log_lock)
        worker = OnlineGraphBackend(
            backend_queue=backend_queue,
            output_dir=output_dir,
            stats=stats,
            event_log=event_log,
            flush_every=flush_every,
            waypoint_min_distance_m=waypoint_min_distance_m,
            waypoint_min_yaw_deg=waypoint_min_yaw_deg,
            keep_topology_change=keep_topology_change,
            topology_min_waypoints=topology_min_waypoints,
            enable_topology_hierarchy=enable_topology_hierarchy,
            async_topology_hierarchy=async_topology_hierarchy,
            topology_hierarchy_every_n_fused=topology_hierarchy_every_n_fused,
            topology_hierarchy_model=topology_hierarchy_model,
            topology_hierarchy_ollama_host=topology_hierarchy_ollama_host,
            topology_hierarchy_timeout_s=topology_hierarchy_timeout_s,
            topology_hierarchy_max_images=topology_hierarchy_max_images,
            rerun_dataset_root=rerun_dataset_root,
            rerun_cuvslam_dir=rerun_cuvslam_dir,
            rerun_output_path=rerun_output_path,
            export_rerun_enabled=export_rerun_enabled,
            rerun_max_frames=rerun_max_frames,
            object_min_consecutive_frames=object_min_consecutive_frames,
            hfov=hfov,
            vfov=vfov,
            expected_semantic_frames=expected_semantic_frames,
        )
        _process_ready(ready_queue, "graph_backend")
        worker.run()
        summary_store["graph_backend"] = dict(worker.final_summary)
    except Exception as exc:  # noqa: BLE001
        _process_ready(ready_queue, "graph_backend", status="error", error=str(exc))
        stats.worker_errors.append(f"graph_backend_process_init: {exc}")
    finally:
        if event_log is not None:
            event_log.close()


def run_online(args: argparse.Namespace) -> int:
    _ensure_runtime_environment()
    dataset = Path(args.dataset).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    replay_cache_dir = output_dir / "replay_cache"

    semantic_frame_hz = float(args.semantic_frame_hz)
    semantic_frame_stride = int(args.semantic_frame_stride)
    if semantic_frame_stride <= 0:
        semantic_frame_stride = max(1, int(round(2.0 / max(0.001, semantic_frame_hz))))
    effective_semantic_hz = 2.0 / float(semantic_frame_stride)
    semantic_period_s = 1.0 / effective_semantic_hz if effective_semantic_hz > 0 else None
    cuvslam_dir = Path(args.cuvslam_dir).resolve() if args.cuvslam_dir else None
    pose_mode = str(args.pose_mode)
    if pose_mode == "auto":
        dataset_svo = Path(args.svo_path).resolve() if args.svo_path else (dataset / "zed" / "zed.svo2")
        if dataset_svo.exists():
            pose_mode = "svo"
        else:
            raise FileNotFoundError(
                f"pose-mode=auto requires dataset SVO2 for online runtime pose: {dataset_svo}. "
                "Use --pose-mode trajectory only for explicit regression/debug runs."
            )
    source = DatasetReplaySource(
        ReplayConfig(
            dataset=dataset,
            mode="all",
            start_row=int(args.start_row),
            end_row=int(args.end_row),
            strict=bool(args.strict),
            cache_dir=replay_cache_dir,
            cuvslam_dir=Path(args.rerun_cuvslam_dir).resolve() if args.rerun_cuvslam_dir else cuvslam_dir,
            svo_path=Path(args.svo_path).resolve() if args.svo_path else None,
            materialize_svo=pose_mode == "svo",
            materialize_assets_on_demand=True,
        )
    )
    events = source.events()
    runtime_cuvslam_dir = source.runtime_cuvslam_dir
    runtime_svo_path = source.runtime_svo_path
    runtime_cfg = OnlineRuntimeConfig(
        output_dir=output_dir,
        pose_mode=pose_mode,
        cuvslam_dir=runtime_cuvslam_dir,
        svo_path=runtime_svo_path,
        cuvslam_snapshot_stride=int(args.cuvslam_snapshot_stride),
        cuvslam_max_snapshot_points=int(args.cuvslam_max_snapshot_points),
        cuvslam_enable_slam=bool(args.cuvslam_enable_slam),
        semantic_frame_stride=int(semantic_frame_stride),
        semantic_frame_hz=float(semantic_frame_hz),
        device=str(args.device),
        yolo_device=str(args.yolo_device or args.device),
        sam_device=str(args.sam_device or args.yolo_device or args.device),
        yolo_weights=_resolve_model_path(args.yolo_weights, "models/yolo/best.pt"),
        sam_checkpoint=_resolve_model_path(args.sam_checkpoint, "models/sam/sam_vit_b_01ec64.pth"),
        sam_model_type=str(args.sam_model_type),
        object3d_engine_root=_resolve_model_path(args.object3d_engine_root, "third_party"),
        feature_distance_threshold=float(args.feature_distance_threshold),
        coord_distance_threshold=float(args.coord_distance_threshold),
        new_node_distance_threshold=float(args.new_node_distance_threshold),
        hfov=float(args.hfov),
        vfov=float(args.vfov),
        opr_root=_resolve_model_path(args.opr_root, "third_party/OpenPlaceRecognition"),
        opr_config=_resolve_model_path(args.opr_config, "models/opr/multi-image_lidar_late-fusion.yaml"),
        opr_weights=_resolve_model_path(args.opr_weights, "models/opr/multi-image_lidar_late-fusion_itlp-finetune.pth"),
        replay_cache_dir=replay_cache_dir,
    )
    if int(args.max_frames) > 0:
        max_sensor_frames = int(args.max_frames)
        sensor_kept_timestamps: list[int] = []
        kept_events: list[dict[str, Any]] = []
        selected_sensor = 0
        for event in events:
            if str(event.get("event_type") or "") == "sensor_frame":
                if selected_sensor >= max_sensor_frames:
                    continue
                selected_sensor += 1
                sensor_kept_timestamps.append(_timestamp_ns(event))
            kept_events.append(event)
        if sensor_kept_timestamps:
            last_sensor_ts = max(sensor_kept_timestamps)
            kept_events = [
                event
                for event in kept_events
                if str(event.get("event_type") or "") != "cuvslam_frame" or _timestamp_ns(event) <= last_sensor_ts
            ]
        events = kept_events
    if not events:
        raise RuntimeError("no sensor_frame events selected")
    if pose_mode == "svo" and runtime_svo_path is None:
        raise FileNotFoundError("pose-mode=svo requires replay layer to materialize zed.svo2 into replay_cache")

    event_log_path = str(output_dir / "online_runtime_events.jsonl") if bool(args.event_log) else None
    topology_hierarchy_enabled = bool(args.enable_topology_hierarchy)
    async_topology_hierarchy_enabled = bool(args.enable_topology_hierarchy and args.async_topology_hierarchy)
    rerun_dataset_root = replay_cache_dir
    rerun_cuvslam_dir = runtime_cuvslam_dir or (output_dir / "cuvslam")
    rerun_output_path = Path(args.rerun_output).resolve() if args.rerun_output else (output_dir / "rerun" / "semantic_topomap_replay.rrd")
    if event_log_path:
        log_path = Path(event_log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("", encoding="utf-8")

    process_startup_ready: list[dict[str, Any]] = []
    process_startup_pending: list[str] = []
    ctx = mp.get_context("spawn")
    manager = ctx.Manager()
    stats = SharedRuntimeStats(ctx, manager)
    event_log_lock = ctx.Lock() if event_log_path else None
    pose_store = manager.dict()
    topology_store = manager.dict()
    pose_lock = manager.RLock()
    topology_lock = manager.RLock()
    summary_store = manager.dict()
    ready_queue = ctx.Queue()
    pose_queue = ctx.Queue(maxsize=int(args.queue_size))
    object_queue = ctx.Queue(maxsize=int(args.queue_size))
    topo_queue = ctx.Queue(maxsize=int(args.queue_size))
    backend_queue = ctx.Queue(maxsize=int(args.queue_size) * 4)
    service_workers = [
        ctx.Process(
            name="line4_graph_backend",
            target=_process_graph_backend,
            kwargs={
                "backend_queue": backend_queue,
                "ready_queue": ready_queue,
                "output_dir": output_dir,
                "stats": stats,
                "event_log_path": event_log_path,
                "event_log_lock": event_log_lock,
                "flush_every": int(args.flush_every),
                "waypoint_min_distance_m": float(args.waypoint_min_distance_m),
                "waypoint_min_yaw_deg": float(args.waypoint_min_yaw_deg),
                "keep_topology_change": True,
                "topology_min_waypoints": int(args.topology_min_waypoints),
                "enable_topology_hierarchy": topology_hierarchy_enabled,
                "async_topology_hierarchy": async_topology_hierarchy_enabled,
                "topology_hierarchy_every_n_fused": int(args.topology_hierarchy_every_n_fused),
                "topology_hierarchy_model": str(args.topology_hierarchy_model),
                "topology_hierarchy_ollama_host": args.topology_hierarchy_ollama_host,
                "topology_hierarchy_timeout_s": float(args.topology_hierarchy_timeout_s),
                "topology_hierarchy_max_images": int(args.topology_hierarchy_max_images),
                "rerun_dataset_root": rerun_dataset_root,
                "rerun_cuvslam_dir": rerun_cuvslam_dir,
                "rerun_output_path": rerun_output_path,
                "export_rerun_enabled": True,
                "rerun_max_frames": int(args.rerun_max_frames),
                "object_min_consecutive_frames": int(args.object_min_consecutive_frames),
                "hfov": float(args.hfov),
                "vfov": float(args.vfov),
                "expected_semantic_frames": sum(
                    1
                    for event in events
                    if str(event.get("event_type") or "") == "sensor_frame"
                    and _sequence_index(event) % int(semantic_frame_stride) == 0
                ),
                "summary_store": summary_store,
            },
        ),
        ctx.Process(
            name="line1_cuvslam_pose",
            target=_process_pose_worker,
            kwargs={
                "input_queue": pose_queue,
                "backend_queue": backend_queue,
                "ready_queue": ready_queue,
                "runtime_cfg": runtime_cfg,
                "pose_store": pose_store,
                "pose_lock": pose_lock,
                "stats": stats,
                "event_log_path": event_log_path,
                "event_log_lock": event_log_lock,
                "summary_store": summary_store,
            },
        ),
        ctx.Process(
            name="line3_toposlam",
            target=_process_topo_worker,
            kwargs={
                "input_queue": topo_queue,
                "backend_queue": backend_queue,
                "ready_queue": ready_queue,
                "runtime_cfg": runtime_cfg,
                "pose_store": pose_store,
                "pose_lock": pose_lock,
                "topology_store": topology_store,
                "topology_lock": topology_lock,
                "stats": stats,
                "event_log_path": event_log_path,
                "event_log_lock": event_log_lock,
                "summary_store": summary_store,
            },
        ),
        ctx.Process(
            name="line2_yolo_sam_object",
            target=_process_object_worker,
            kwargs={
                "input_queue": object_queue,
                "backend_queue": backend_queue,
                "ready_queue": ready_queue,
                "runtime_cfg": runtime_cfg,
                "pose_store": pose_store,
                "pose_lock": pose_lock,
                "topology_store": topology_store,
                "topology_lock": topology_lock,
                "stats": stats,
                "event_log_path": event_log_path,
                "event_log_lock": event_log_lock,
                "summary_store": summary_store,
            },
        ),
    ]
    sensor_worker = ctx.Process(
        name="line0_sensor_replay",
        target=_process_sensor_producer,
        kwargs={
            "events": events,
            "pose_queue": pose_queue,
            "object_queue": object_queue,
            "topo_queue": topo_queue,
            "backend_queue": backend_queue,
            "stats": stats,
            "event_log_path": event_log_path,
            "event_log_lock": event_log_lock,
            "no_sleep": bool(args.no_sleep),
            "speed": float(args.speed),
            "semantic_frame_stride": int(semantic_frame_stride),
        },
    )
    for worker in service_workers:
        worker.start()
    startup_ready, startup_pending = _wait_for_process_ready(
        ready_queue=ready_queue,
        expected={"graph_backend", "cuvslam_pose", "toposlam", "yolo_sam_object"},
        timeout_s=float(args.process_startup_timeout_s),
        stats=stats,
    )
    process_startup_ready = startup_ready
    process_startup_pending = sorted(startup_pending)
    startup_failed = bool(startup_pending or list(stats.worker_errors))
    summary_store["process_startup_ready"] = process_startup_ready
    summary_store["process_startup_pending"] = process_startup_pending
    if startup_failed:
        for target in (pose_queue, object_queue, topo_queue):
            target.put(None)
        backend_queue.put({"packet_type": "runtime_stop", "source_line": "main"})
        backend_queue.put({"packet_type": "source_done", "source_line": "sensor_replay"})
        workers = service_workers
    else:
        sensor_worker.start()
        workers = [*service_workers, sensor_worker]
    worker_shutdown_warnings: list[str] = []
    cleanup_terminated_workers: set[str] = set()
    for worker in workers:
        join_timeout = 5.0 if startup_failed else (None if worker.name == "line4_graph_backend" else 10.0)
        worker.join(timeout=join_timeout)
        if worker.is_alive():
            message = f"{worker.name}: did not exit before shutdown cleanup"
            if startup_failed:
                stats.worker_errors.append(message)
            else:
                worker_shutdown_warnings.append(message)
                cleanup_terminated_workers.add(worker.name)
            worker.terminate()
            worker.join(timeout=5.0)
        if worker.exitcode not in (0, None) and worker.name not in cleanup_terminated_workers:
            stats.worker_errors.append(f"{worker.name}: exitcode={worker.exitcode}")
    stats.finished_at = time.time()
    pose_provider_mode = str(runtime_cfg.pose_mode)
    object_provider_mode = "real"
    topology_provider_mode = "descriptor"
    provider_diagnostics = {
        "pose": {},
        "object": dict(summary_store.get("object_provider_diagnostics", {})),
        "topology": dict(summary_store.get("topology_provider_diagnostics", {})),
    }
    pose_backend_summary = dict(summary_store.get("pose_backend", {}))
    graph_backend_summary = dict(summary_store.get("graph_backend", {}))

    summary = {
        "schema_version": "online_slam_parallel_runtime_v1",
        "output_dir": str(output_dir),
        "slam_root": str(SLAM_ROOT),
        "input_boundary": {
            "owner": "DatasetReplaySource",
            "runtime_cache": str(replay_cache_dir),
            "runtime_cuvslam_dir": str(rerun_cuvslam_dir) if rerun_cuvslam_dir else None,
            "downstream_uses_original_dataset": False,
        },
        "mode": "four_line_parallel_dataset_replay",
        "runtime_backend": "process",
        "process_startup": {
            "ready": process_startup_ready,
            "pending": process_startup_pending,
            "timeout_s": float(args.process_startup_timeout_s),
        },
        "semantic_frame_policy": {
            "source_frame_hz_assumption": 2.0,
            "target_hz": float(semantic_frame_hz),
            "effective_hz": float(effective_semantic_hz),
            "semantic_period_s": float(semantic_period_s) if semantic_period_s is not None else None,
            "stride": int(semantic_frame_stride),
            "high_rate_pose_stream": True,
            "description": "Process 2/3 only consume one complete semantic frame every 1 second by default, while the pose line remains high rate.",
        },
        "provider_modes": {
            "pose_mode": pose_provider_mode,
            "object_mode": object_provider_mode,
            "topology_mode": topology_provider_mode,
        },
        "provider_config": {
            "device": runtime_cfg.device,
            "yolo_device": runtime_cfg.yolo_device,
            "sam_device": runtime_cfg.sam_device,
            "yolo_weights": str(runtime_cfg.yolo_weights),
            "sam_checkpoint": str(runtime_cfg.sam_checkpoint),
            "object3d_engine_root": str(runtime_cfg.object3d_engine_root),
            "opr_root": str(runtime_cfg.opr_root),
            "opr_config": str(runtime_cfg.opr_config),
            "opr_weights": str(runtime_cfg.opr_weights),
            "cuvslam_trajectory": str(rerun_cuvslam_dir / "trajectory.csv") if rerun_cuvslam_dir else None,
            "cuvslam_final_landmarks": str(rerun_cuvslam_dir / "final_landmarks.ply") if rerun_cuvslam_dir else None,
            "cuvslam_snapshots": str(rerun_cuvslam_dir / "replay_snapshots.json") if rerun_cuvslam_dir else None,
            "svo_path": str(runtime_cfg.svo_path) if runtime_cfg.svo_path else None,
            "enable_topology_hierarchy": topology_hierarchy_enabled,
            "async_topology_hierarchy": async_topology_hierarchy_enabled,
            "topology_hierarchy_every_n_fused": int(args.topology_hierarchy_every_n_fused),
            "topology_hierarchy_model": str(args.topology_hierarchy_model),
            "topology_hierarchy_ollama_host": args.topology_hierarchy_ollama_host,
            "export_rerun": True,
            "rerun_dataset_root": str(rerun_dataset_root),
            "rerun_cuvslam_dir": str(rerun_cuvslam_dir),
            "rerun_output": str(rerun_output_path),
        },
        "provider_diagnostics": provider_diagnostics,
        "lines": {
            "line1": "cuvslam_pose",
            "line2": "yolo_sam_object",
            "line3": "toposlam",
            "line4": "graph_backend_semantic_qa",
        },
        "events_selected": len(events),
        "semantic_events_selected": stats.produced_sensor_frames,
        "runtime": stats.as_dict(),
        "worker_shutdown_warnings": worker_shutdown_warnings,
        "pose_backend": pose_backend_summary,
        "graph_backend": graph_backend_summary,
        "outputs": {
            "event_log": str(output_dir / "online_runtime_events.jsonl") if bool(args.event_log) else None,
            "nav_graph": str(output_dir / "semantic_map" / "nav_graph.pkl"),
            "nav_graph_contents": str(output_dir / "semantic_map" / "nav_graph_contents.json"),
            "nav_graph_stats": str(output_dir / "semantic_map" / "nav_graph_stats.json"),
            "qa_live": str(output_dir / "semantic_map" / "qa_dsg" / "live_dsg.json"),
            "qa_final": str(output_dir / "semantic_map" / "qa_dsg" / "final_dsg.json"),
            "visual_index": str(output_dir / "semantic_map" / "visual_evidence" / "indexes" / "visual_index.json"),
            "rerun": str(rerun_output_path),
        },
    }
    summary_path = output_dir / "online_run_summary.json"
    summary_path.write_text(_json_dumps(summary, indent=2), encoding="utf-8")
    print(_json_dumps(summary, indent=2))
    if list(stats.worker_errors):
        return 2
    if stats.incomplete_frames > 0 or stats.fused_payloads != stats.produced_sensor_frames:
        return 3
    return 0


def add_run_online_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("run-online", help="Run the online SLAM pipeline")
    parser.add_argument("--dataset", default="/home/zyf/Desktop/dataset_test3")
    parser.add_argument("--output", default="/home/zyf/online_slam/outputs/four_line_online")
    parser.add_argument("--pose-mode", choices=["auto", "trajectory", "svo"], default="auto")
    parser.add_argument("--cuvslam-dir", default=None, help="Directory containing cuVSLAM trajectory.csv/final_landmarks.ply")
    parser.add_argument("--svo-path", default=None, help="ZED SVO/SVO2 path for pose-mode=svo")
    parser.add_argument("--cuvslam-snapshot-stride", type=int, default=30)
    parser.add_argument("--cuvslam-max-snapshot-points", type=int, default=2500)
    parser.add_argument("--cuvslam-enable-slam", action="store_true")
    parser.add_argument("--start-row", type=int, default=0)
    parser.add_argument("--end-row", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--no-sleep", action="store_true", help="Run without realtime sleeps")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--semantic-frame-hz", type=float, default=1.0, help="Target complete semantic mapping frame rate for dataset replay")
    parser.add_argument("--semantic-frame-stride", type=int, default=0, help="Override semantic frame sampling stride; 0 derives from --semantic-frame-hz")
    parser.add_argument("--queue-size", type=int, default=64)
    parser.add_argument("--flush-every", type=int, default=10)
    parser.add_argument("--event-log", action="store_true", help="Write every inter-line packet to JSONL")
    parser.add_argument("--process-startup-timeout-s", type=float, default=300.0, help="Maximum time to wait for process workers to load models before sensor replay starts")
    parser.add_argument("--object-min-consecutive-frames", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--yolo-device", default=None)
    parser.add_argument("--sam-device", default=None)
    parser.add_argument("--yolo-weights", default="models/yolo/best.pt")
    parser.add_argument("--sam-checkpoint", default="models/sam/sam_vit_b_01ec64.pth")
    parser.add_argument("--sam-model-type", default="vit_b")
    parser.add_argument("--object3d-engine-root", default="third_party")
    parser.add_argument("--opr-root", default="third_party/OpenPlaceRecognition")
    parser.add_argument("--opr-config", default="models/opr/multi-image_lidar_late-fusion.yaml")
    parser.add_argument("--opr-weights", default="models/opr/multi-image_lidar_late-fusion_itlp-finetune.pth")
    parser.add_argument("--feature-distance-threshold", type=float, default=1.8)
    parser.add_argument("--coord-distance-threshold", type=float, default=2.5)
    parser.add_argument("--new-node-distance-threshold", type=float, default=2.7)
    parser.add_argument("--hfov", type=float, default=91.0)
    parser.add_argument("--vfov", type=float, default=65.0)
    parser.add_argument("--waypoint-min-distance-m", type=float, default=0.8)
    parser.add_argument("--waypoint-min-yaw-deg", type=float, default=25.0)
    parser.add_argument("--topology-min-waypoints", type=int, default=5)
    parser.add_argument(
        "--enable-topology-hierarchy",
        action="store_true",
        help="Enable LLM topology captioning and semantic region hierarchy. Disabled by default to avoid runtime stalls.",
    )
    parser.add_argument(
        "--async-topology-hierarchy",
        action="store_true",
        help="When topology hierarchy is enabled, allow periodic async hierarchy refresh during runtime.",
    )
    parser.add_argument("--topology-hierarchy-every-n-fused", type=int, default=60, help="Async LLM topology hierarchy period in fused semantic frames")
    parser.add_argument("--topology-hierarchy-model", default="gemma4:12b")
    parser.add_argument("--topology-hierarchy-ollama-host", default=None)
    parser.add_argument("--topology-hierarchy-timeout-s", type=float, default=180.0)
    parser.add_argument("--topology-hierarchy-max-images", type=int, default=5)
    parser.add_argument("--rerun-cuvslam-dir", default=None, help="cuVSLAM directory containing trajectory.csv/final_landmarks.ply for Rerun export")
    parser.add_argument("--rerun-output", default=None, help="Output .rrd path")
    parser.add_argument("--rerun-max-frames", type=int, default=-1)
    parser.set_defaults(func=run_online)
