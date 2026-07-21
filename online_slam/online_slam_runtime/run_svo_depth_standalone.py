from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .parallel_runtime import (
    JsonlLog,
    OnlineGraphBackend,
    OnlineRuntimeConfig,
    ObjectWorker,
    PoseWorker,
    RealObjectObservationProvider,
    SLAM_ROOT,
    SensorProducer,
    SvoCuVslamPoseProvider,
    TopoWorker,
    TopologyCache,
    PoseCache,
    _as_vec3,
    _ensure_runtime_environment,
    _ensure_slam_imports,
    _float_or_default,
    _json_dumps,
    _resolve_model_path,
    _safe_float,
    _safe_int,
    _sequence_index,
    _timestamp_ns,
)


NS_PER_SECOND = 1_000_000_000
ONLION_ROOT = Path(__file__).resolve().parents[2]


def _first_existing_path(value: str | Path | None, candidates: list[Path], *, label: str) -> Path:
    if value:
        path = Path(value).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")
        return path
    for candidate in candidates:
        path = candidate.expanduser().resolve()
        if path.exists():
            return path
    searched = ", ".join(str(path.expanduser().resolve()) for path in candidates)
    raise FileNotFoundError(f"{label} not found; searched: {searched}")


def _safe_exact_int(value: object, default: int | None = None) -> int | None:
    if value is None:
        return default
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return default
        return int(round(value))
    text = str(value).strip()
    if not text:
        return default
    try:
        return int(text)
    except ValueError:
        try:
            number = float(text)
        except ValueError:
            return default
        if not math.isfinite(number):
            return default
        return int(round(number))


@dataclass(frozen=True)
class ZedFrameRow:
    frame_id: int
    recorded_frame_index: int
    jetson_timestamp_ns: int
    zed_image_timestamp_ns: int


@dataclass(frozen=True)
class SemanticFrameSpec:
    semantic_index: int
    runtime_timestamp_ns: int
    depth_source_timestamp_ns: int
    recorded_frame_index: int
    zed_frame_id: int
    jetson_timestamp_ns: int
    zed_image_timestamp_ns: int
    depth_source_path: Path
    front_output_path: Path
    depth_output_path: Path
    used_alignment_hint: bool


@dataclass(frozen=True)
class AutoPreparedDepthAssets:
    depth_dir: Path
    front_rgb_dir: Path
    camera_intrinsics_path: Path
    summary_path: Path
    used_zed_sdk: bool
    frame_count: int


class LocalRuntimeStats:
    def __init__(self) -> None:
        self.produced_sensor_frames = 0
        self.pose_packets = 0
        self.object_packets = 0
        self.topo_packets = 0
        self.fused_payloads = 0
        self.kept_waypoints = 0
        self.skipped_waypoints = 0
        self.incomplete_frames = 0
        self.worker_errors: list[str] = []
        self.worker_warnings: list[str] = []
        self.started_at = time.time()
        self.finished_at: float | None = None

    def as_dict(self) -> dict[str, Any]:
        finished = self.finished_at if self.finished_at is not None else time.time()
        return {
            "produced_sensor_frames": int(self.produced_sensor_frames),
            "pose_packets": int(self.pose_packets),
            "object_packets": int(self.object_packets),
            "topo_packets": int(self.topo_packets),
            "fused_payloads": int(self.fused_payloads),
            "kept_waypoints": int(self.kept_waypoints),
            "skipped_waypoints": int(self.skipped_waypoints),
            "incomplete_frames": int(self.incomplete_frames),
            "worker_errors": list(self.worker_errors),
            "worker_warnings": list(self.worker_warnings),
            "elapsed_seconds": round(float(finished - self.started_at), 3),
        }


class MinkLocDepthTopoProvider:
    mode = "minkloc_depth"
    requires_pose = True

    def __init__(
        self,
        cfg: OnlineRuntimeConfig,
        *,
        camera_intrinsics: dict[str, float],
        max_points: int = 6000,
        opr_config: Path,
        opr_weights: Path,
        descriptor_break_threshold: float = 0.45,
        node_max_travel_m: float = 3.0,
        node_min_frames: int = 4,
    ) -> None:
        _ensure_slam_imports()
        import cv2
        import torch
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from opr.utils import init_model
        from semantic_topomap.build_map_legacy import append_import_roots, resolve_opr_device
        from semantic_topomap.current_node import CurrentNode
        from semantic_topomap.topomap import Topomap

        self.cfg = cfg
        self.cv2 = cv2
        self.torch = torch
        self.camera_intrinsics = dict(camera_intrinsics)
        self.max_points = max(512, int(max_points))
        append_import_roots(str(cfg.opr_root), package_name="opr")
        self.device = resolve_opr_device(str(cfg.device))
        self.opr_config = opr_config.resolve()
        self.opr_weights = opr_weights.resolve()
        self.descriptor_break_threshold = float(descriptor_break_threshold)
        self.node_max_travel_m = float(node_max_travel_m)
        self.node_min_frames = max(1, int(node_min_frames))
        model_config = OmegaConf.load(str(self.opr_config))
        model = instantiate(model_config)
        self.model = init_model(model=model, weights_path=str(self.opr_weights), device=self.device)
        self.mink_quantization_size = 0.5
        self.topomap = Topomap()
        self._topomap_descriptor_dim: int | None = None
        self.current_node = CurrentNode(leaving_threshold=float(cfg.new_node_distance_threshold))
        self.creating_new_node = True
        self.descriptor_cache: dict[int, np.ndarray] = {}
        self.last_descriptor_elapsed_ms = 0.0
        self.last_descriptor_cache_hit = False

    def diagnostics(self) -> dict[str, Any]:
        return {
            "descriptor_backend": "minkloc_depth",
            "descriptor_cache_size": len(self.descriptor_cache),
            "max_points": int(self.max_points),
            "device": str(self.device),
            "opr_config": str(self.opr_config),
            "opr_weights": str(self.opr_weights),
            "descriptor_break_threshold": float(self.descriptor_break_threshold),
            "node_max_travel_m": float(self.node_max_travel_m),
            "node_min_frames": int(self.node_min_frames),
            "history_relocalization": "semantic_topomap_current_node",
            "descriptor_normalization": "raw_opr_output",
            "finalized_node_count": int(self.topomap.get_num_nodes()),
            "active_node_id": int(self.current_node.current_id),
            "active_feature_count": len(self.current_node.current_feature),
            "active_path_length_m": round(float(self._current_path_length_m()), 6),
            "topomap_descriptor_dim": int(self._topomap_descriptor_dim) if self._topomap_descriptor_dim is not None else None,
            "camera_intrinsics": dict(self.camera_intrinsics),
        }

    def locate(self, event: dict[str, Any], pose: dict[str, Any] | None = None) -> dict[str, Any]:
        if not isinstance(pose, dict):
            raise RuntimeError("depth topology provider requires exact pose from cuVSLAM")
        sequence_index = _sequence_index(event)
        query_descriptor = self._descriptor_for_event(sequence_index, event)
        self._ensure_topomap_descriptor_dim(query_descriptor)
        gt_location = np.asarray(_as_vec3(pose.get("position")) or [0.0, 0.0, 0.0], dtype=np.float32)
        current_feature_count = len(self.current_node.current_feature)
        current_descriptor_distance = self._distance_to_current_node(query_descriptor)
        current_travel_distance = self._current_path_length_m()

        nearest_node_indices, distances = self.topomap.locate_node(query_descriptor, gt_location, k=1)
        transition = "stay"
        feature_distance = float(distances[0]) if len(distances) else float("inf")
        coord_distance: float | None = None
        nearest_history_node_id: int | None = None
        break_reasons: list[str] = []
        if nearest_node_indices[0] != -1:
            nearest_index = nearest_node_indices[0]
            nearest_history_node_id = int(nearest_index)
            history_node_center = self.topomap.get_node_center(nearest_index)
            coord_distance = float(np.linalg.norm(gt_location - history_node_center))

        if nearest_node_indices[0] == -1 and current_feature_count == 0:
            self.creating_new_node = True
            transition = "init"
        elif nearest_node_indices[0] == -1:
            if self.current_node.leaving_current(query_descriptor, gt_location):
                break_reasons.append("leaving_current")
                self.current_node.current_to_graph(self.topomap)
                self.creating_new_node = True
                transition = "new_node_after_leave"
        else:
            nearest_index = int(nearest_node_indices[0])
            if (
                feature_distance <= float(self.cfg.feature_distance_threshold)
                and coord_distance is not None
                and coord_distance <= float(self.cfg.coord_distance_threshold)
            ):
                self.current_node.current_to_graph(self.topomap)
                self.current_node.load_history(nearest_index, self.topomap)
                transition = "load_history"
            elif (
                feature_distance > float(self.cfg.feature_distance_threshold)
                and coord_distance is not None
                and coord_distance > float(self.cfg.coord_distance_threshold)
            ):
                if self.current_node.leaving_current(query_descriptor, gt_location):
                    break_reasons.append("leaving_current")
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
            "topology_source": "svo_depth_minkloc_toposlam",
            "topology_state": "online",
            "transition": transition,
            "topomap_node_count": int(self.topomap.get_num_nodes()),
            "finalized_node_count": int(self.topomap.get_num_nodes()),
            "current_feature_count": len(self.current_node.current_feature),
            "descriptor_mode": "depth_pointcloud_minkloc3d",
            "current_descriptor_distance": round(float(current_descriptor_distance), 6) if math.isfinite(float(current_descriptor_distance)) else None,
            "current_travel_distance": round(float(current_travel_distance), 6),
            "history_feature_distance": round(float(feature_distance), 6) if math.isfinite(float(feature_distance)) else None,
            "history_coord_distance": round(float(coord_distance), 6) if coord_distance is not None else None,
            "nearest_history_node_id": nearest_history_node_id,
            "break_reasons": break_reasons,
            "descriptor_elapsed_ms": round(float(self.last_descriptor_elapsed_ms), 3),
            "descriptor_cache_hit": bool(self.last_descriptor_cache_hit),
        }

    def _descriptor_for_event(self, sequence_index: int, event: dict[str, Any]) -> np.ndarray:
        cached = self.descriptor_cache.get(int(sequence_index))
        if cached is not None:
            self.last_descriptor_elapsed_ms = 0.0
            self.last_descriptor_cache_hit = True
            return cached

        started = time.perf_counter()
        front_path = _event_asset_path(event, "front_rgb")
        depth_path = _event_asset_path(event, "depth")
        if front_path is None or depth_path is None:
            raise FileNotFoundError("minkloc depth topology provider requires front_rgb and depth assets")

        image_bgr = self.cv2.imread(str(front_path), self.cv2.IMREAD_COLOR)
        depth_raw = self.cv2.imread(str(depth_path), self.cv2.IMREAD_UNCHANGED)
        if image_bgr is None:
            raise FileNotFoundError(f"front_rgb unreadable: {front_path}")
        if depth_raw is None:
            raise FileNotFoundError(f"depth unreadable: {depth_path}")
        if getattr(depth_raw, "ndim", 0) == 3:
            depth_raw = depth_raw[:, :, 0]
        if np.issubdtype(depth_raw.dtype, np.integer):
            depth_m = depth_raw.astype(np.float32) / 1000.0
        else:
            depth_m = depth_raw.astype(np.float32)

        descriptor = self._build_minkloc_descriptor(image_bgr, depth_m)
        self.descriptor_cache[int(sequence_index)] = descriptor
        self.last_descriptor_elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.last_descriptor_cache_hit = False
        return descriptor

    def _build_minkloc_descriptor(self, image_bgr: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
        valid = np.isfinite(depth_m) & (depth_m > 0.2) & (depth_m < 20.0)
        points = self._depth_to_points(depth_m, valid)
        if len(points) == 0:
            points = np.zeros((1, 3), dtype=np.float32)
        feats = np.ones((points.shape[0], 1), dtype=np.float32)
        batch = self._build_mink_batch(points, feats)
        with self.torch.no_grad():
            batch = {key: value.to(self.device) for key, value in batch.items()}
            final_descriptor = self.model(batch)["final_descriptor"]
        descriptor = final_descriptor.detach().cpu().numpy()[0].astype(np.float32)
        return descriptor

    def _depth_to_points(self, depth_m: np.ndarray, valid: np.ndarray) -> np.ndarray:
        ys, xs = np.nonzero(valid)
        if ys.size == 0:
            return np.zeros((0, 3), dtype=np.float32)

        if ys.size > self.max_points:
            step = max(1, int(math.ceil(float(ys.size) / float(self.max_points))))
            ys = ys[::step]
            xs = xs[::step]

        z = depth_m[ys, xs].astype(np.float32)
        width = int(depth_m.shape[1])
        height = int(depth_m.shape[0])
        scale_x = float(width) / max(1.0, float(self.camera_intrinsics.get("width", width)))
        scale_y = float(height) / max(1.0, float(self.camera_intrinsics.get("height", height)))
        fx = max(1e-6, float(self.camera_intrinsics.get("fx", 1.0)) * scale_x)
        fy = max(1e-6, float(self.camera_intrinsics.get("fy", 1.0)) * scale_y)
        cx = float(self.camera_intrinsics.get("cx", width * 0.5)) * scale_x
        cy = float(self.camera_intrinsics.get("cy", height * 0.5)) * scale_y

        x = ((xs.astype(np.float32) - cx) * z) / fx
        y = ((ys.astype(np.float32) - cy) * z) / fy
        return np.stack([x, y, z], axis=1).astype(np.float32)

    def _build_mink_batch(self, coords: np.ndarray, feats: np.ndarray) -> dict[str, Any]:
        import MinkowskiEngine as ME

        coords_tensor = self.torch.tensor(coords, dtype=self.torch.float32)
        feats_tensor = self.torch.tensor(feats, dtype=self.torch.float32)
        q_coords, q_feats = ME.utils.sparse_quantize(
            coordinates=coords_tensor,
            features=feats_tensor,
            quantization_size=self.mink_quantization_size,
        )
        return {
            "pointclouds_lidar_coords": ME.utils.batched_coordinates([q_coords]),
            "pointclouds_lidar_feats": q_feats,
        }

    def _distance_to_current_node(self, query_descriptor: np.ndarray) -> float:
        if len(self.current_node.current_feature) == 0:
            return float("inf")
        features = np.asarray(self.current_node.current_feature, dtype=np.float32)
        dists = np.linalg.norm(features - query_descriptor.reshape(1, -1), axis=1)
        return float(np.max(dists))

    def _current_path_length_m(self) -> float:
        locations = self.current_node.current_location
        if len(locations) < 2:
            return 0.0
        total = 0.0
        for prev, curr in zip(locations[:-1], locations[1:]):
            total += float(np.linalg.norm(np.asarray(curr, dtype=np.float32) - np.asarray(prev, dtype=np.float32)))
        return total

    def _ensure_topomap_descriptor_dim(self, descriptor: np.ndarray) -> None:
        feature_dim = int(np.asarray(descriptor, dtype=np.float32).reshape(-1).shape[0])
        if feature_dim <= 0:
            raise RuntimeError("invalid MinkLoc descriptor dimension")
        if self._topomap_descriptor_dim == feature_dim:
            return
        import faiss

        self.topomap.topo_data = faiss.IndexFlatL2(feature_dim)
        self._topomap_descriptor_dim = feature_dim


class SvoDepthReplaySource:
    def __init__(
        self,
        *,
        dataset: Path,
        cache_dir: Path,
        semantic_frame_hz: float,
        max_frames: int = 0,
        svo_path: Path | None = None,
        depth_dir: Path | None = None,
    ) -> None:
        self.dataset = dataset.resolve()
        self.cache_dir = cache_dir.resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.svo_path = (svo_path.resolve() if svo_path is not None else (self.dataset / "zed" / "zed.svo2").resolve())
        self.semantic_frame_hz = float(semantic_frame_hz)
        self.max_frames = max(0, int(max_frames))
        requested_depth_dir = depth_dir.resolve() if depth_dir is not None else (self.dataset / "depth").resolve()
        self.auto_prepared_depth_assets = self._auto_prepare_depth_assets(requested_depth_dir)
        self.depth_dir = self.auto_prepared_depth_assets.depth_dir if self.auto_prepared_depth_assets is not None else requested_depth_dir
        self.runtime_svo_path = self._materialize_svo_reference()
        self.zed_rows = self._load_or_generate_zed_index()
        self.zed_by_recorded = {row.recorded_frame_index: row for row in self.zed_rows}
        self.alignment_rows = self._load_alignment_hints()
        self.semantic_specs = self._build_semantic_specs()
        self.camera_intrinsics = self._extract_front_rgb_assets(self.semantic_specs)
        self.summary_payload = self._build_summary()

    def summary(self) -> dict[str, Any]:
        return dict(self.summary_payload)

    def events(self) -> list[dict[str, Any]]:
        if not self.semantic_specs:
            raise RuntimeError("no semantic frames selected from depth directory")

        max_recorded = max(spec.recorded_frame_index for spec in self.semantic_specs)
        cuvslam_rows = [row for row in self.zed_rows if row.recorded_frame_index <= max_recorded]
        events: list[dict[str, Any]] = []
        events.extend(self._cuvslam_event(row) for row in cuvslam_rows)
        events.extend(self._sensor_event(spec) for spec in self.semantic_specs)
        events.sort(key=lambda item: (int(item["timestamp_ns"]), 0 if str(item["event_type"]) == "cuvslam_frame" else 1, int(item.get("sequence_index", 0))))

        first_ts = int(events[0]["timestamp_ns"]) if events else 0
        for replay_index, event in enumerate(events):
            event["replay_index"] = replay_index
            event["recording_elapsed_s"] = (int(event["timestamp_ns"]) - first_ts) / NS_PER_SECOND if first_ts else 0.0
        return events

    def _build_summary(self) -> dict[str, Any]:
        return {
            "dataset": str(self.dataset),
            "svo_path": str(self.svo_path),
            "runtime_svo_path": str(self.runtime_svo_path),
            "depth_dir": str(self.depth_dir),
            "semantic_frame_hz": float(self.semantic_frame_hz),
            "semantic_frames": len(self.semantic_specs),
            "zed_frames": len(self.zed_rows),
            "alignment_hints_used": sum(1 for spec in self.semantic_specs if spec.used_alignment_hint),
            "camera_intrinsics": dict(self.camera_intrinsics),
            "cache_dir": str(self.cache_dir),
            "auto_prepared_depth": (
                {
                    "depth_dir": str(self.auto_prepared_depth_assets.depth_dir),
                    "front_rgb_dir": str(self.auto_prepared_depth_assets.front_rgb_dir),
                    "camera_intrinsics_path": str(self.auto_prepared_depth_assets.camera_intrinsics_path),
                    "summary_path": str(self.auto_prepared_depth_assets.summary_path),
                    "used_zed_sdk": bool(self.auto_prepared_depth_assets.used_zed_sdk),
                    "frame_count": int(self.auto_prepared_depth_assets.frame_count),
                }
                if self.auto_prepared_depth_assets is not None
                else None
            ),
        }

    def _auto_prepare_depth_assets(self, requested_depth_dir: Path) -> AutoPreparedDepthAssets | None:
        if requested_depth_dir.exists():
            return None
        if not self.svo_path.exists():
            raise FileNotFoundError(f"SVO2 not found for auto depth preparation: {self.svo_path}")
        export_root = self.cache_dir / "auto_prepared_from_svo"
        report = _export_svo2_depth_and_rgb_from_path(
            svo_path=self.svo_path,
            output_dir=export_root,
            max_frames=self.max_frames,
        )
        front_rgb_dir = export_root / "front_rgb"
        front_depth_dir = export_root / "front_depth"
        summary_path = export_root / "svo2_export_summary.json"
        camera_intrinsics_path = export_root / "camera_intrinsics.json"
        return AutoPreparedDepthAssets(
            depth_dir=front_depth_dir,
            front_rgb_dir=front_rgb_dir,
            camera_intrinsics_path=camera_intrinsics_path,
            summary_path=summary_path,
            used_zed_sdk=bool(report.get("used_zed_sdk")),
            frame_count=int(report.get("frames") or 0),
        )

    def _materialize_svo_reference(self) -> Path:
        if not self.svo_path.exists():
            raise FileNotFoundError(f"SVO2 not found: {self.svo_path}")
        runtime_svo = self.cache_dir / "zed" / self.svo_path.name
        runtime_svo.parent.mkdir(parents=True, exist_ok=True)
        if runtime_svo.exists() or runtime_svo.is_symlink():
            return runtime_svo
        try:
            runtime_svo.symlink_to(self.svo_path)
        except Exception:
            return self.svo_path
        return runtime_svo

    def _load_or_generate_zed_index(self) -> list[ZedFrameRow]:
        index_csv = self.dataset / "zed" / "zed_svo_index.csv"
        if index_csv.exists():
            return self._read_zed_index_csv(index_csv)
        generated = self.cache_dir / "zed" / "zed_svo_index.runtime.csv"
        rows = self._generate_zed_index_runtime(generated)
        return rows

    def _read_zed_index_csv(self, path: Path) -> list[ZedFrameRow]:
        rows: list[ZedFrameRow] = []
        with path.open("r", newline="", encoding="utf-8") as handle:
            for raw in csv.DictReader(handle):
                frame_id = _safe_exact_int(raw.get("frame_id"))
                recorded = _safe_exact_int(raw.get("recorded_frame_index"), frame_id)
                jetson_ts = _safe_exact_int(raw.get("jetson_timestamp_ns"))
                zed_ts = _safe_exact_int(raw.get("zed_image_timestamp_ns"))
                if frame_id is None or recorded is None:
                    continue
                if jetson_ts is None:
                    jetson_ts = int(zed_ts or 0)
                if zed_ts is None:
                    zed_ts = int(jetson_ts or 0)
                rows.append(
                    ZedFrameRow(
                        frame_id=int(frame_id),
                        recorded_frame_index=int(recorded),
                        jetson_timestamp_ns=int(jetson_ts),
                        zed_image_timestamp_ns=int(zed_ts),
                    )
                )
        if not rows:
            raise RuntimeError(f"zed_svo_index.csv empty or unreadable: {path}")
        rows.sort(key=lambda item: item.recorded_frame_index)
        return rows

    def _generate_zed_index_runtime(self, output_csv: Path) -> list[ZedFrameRow]:
        try:
            import pyzed.sl as sl
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "pyzed.sl unavailable while generating runtime SVO index. "
                "Run through /home/zyf/imu/onlion/scripts/run_svo_depth_standalone.sh or set the onlion ZED LD_LIBRARY_PATH."
            ) from exc

        zed = sl.Camera()
        init = sl.InitParameters()
        init.depth_mode = sl.DEPTH_MODE.NONE
        init.set_from_svo_file(str(self.svo_path))
        settings_dir = Path(os.environ.get("ZED_SETTINGS_DIR", SLAM_ROOT / "runtime" / "zed_sdk" / "settings"))
        settings_dir.mkdir(parents=True, exist_ok=True)
        init.optional_settings_path = str(settings_dir.resolve()) + "/"
        err = zed.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"failed to open SVO2 for runtime index generation: {err}")
        runtime = sl.RuntimeParameters()
        rows: list[ZedFrameRow] = []
        try:
            while zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
                recorded = int(zed.get_svo_position())
                timestamp_ns = int(zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds())
                rows.append(
                    ZedFrameRow(
                        frame_id=recorded,
                        recorded_frame_index=recorded,
                        jetson_timestamp_ns=timestamp_ns,
                        zed_image_timestamp_ns=timestamp_ns,
                    )
                )
        finally:
            zed.close()

        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["frame_id", "jetson_timestamp_ns", "zed_image_timestamp_ns", "recorded_frame_index"],
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        "frame_id": row.frame_id,
                        "jetson_timestamp_ns": row.jetson_timestamp_ns,
                        "zed_image_timestamp_ns": row.zed_image_timestamp_ns,
                        "recorded_frame_index": row.recorded_frame_index,
                    }
                )
        if not rows:
            raise RuntimeError(f"failed to generate runtime zed index from {self.svo_path}")
        return rows

    def _load_alignment_hints(self) -> dict[int, dict[str, Any]]:
        path = self.dataset / "sync" / "alignment.csv"
        if not path.exists():
            return {}
        hints: dict[int, dict[str, Any]] = {}
        with path.open("r", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                timestamp_ns = _safe_exact_int(row.get("timestamp_ns"))
                if timestamp_ns is None:
                    continue
                hints[int(timestamp_ns)] = dict(row)
        return hints

    def _build_semantic_specs(self) -> list[SemanticFrameSpec]:
        if not self.depth_dir.exists():
            raise FileNotFoundError(f"depth directory not found: {self.depth_dir}")
        depth_files = sorted(path for path in self.depth_dir.glob("*.png") if _safe_exact_int(path.stem) is not None)
        if not depth_files:
            raise RuntimeError(f"no depth png files found in {self.depth_dir}")

        selected_depths = self._select_depth_frames(depth_files)
        specs: list[SemanticFrameSpec] = []
        for semantic_index, depth_path in enumerate(selected_depths):
            depth_timestamp_ns = int(_safe_exact_int(depth_path.stem, 0) or 0)
            hint = self.alignment_rows.get(depth_timestamp_ns)
            used_alignment = False
            zed_row: ZedFrameRow | None = None
            if isinstance(hint, dict):
                recorded = _safe_exact_int(hint.get("front_recorded_frame_index"))
                if recorded is not None:
                    zed_row = self.zed_by_recorded.get(int(recorded))
                    used_alignment = zed_row is not None
            if zed_row is None:
                zed_row = self._nearest_zed_row(depth_timestamp_ns)
            runtime_ts = int(zed_row.jetson_timestamp_ns or depth_timestamp_ns)
            front_output = self.cache_dir / "front_cam" / f"{runtime_ts}.png"
            depth_output = self.cache_dir / "depth" / f"{runtime_ts}.png"
            specs.append(
                SemanticFrameSpec(
                    semantic_index=int(semantic_index),
                    runtime_timestamp_ns=int(runtime_ts),
                    depth_source_timestamp_ns=int(depth_timestamp_ns),
                    recorded_frame_index=int(zed_row.recorded_frame_index),
                    zed_frame_id=int(zed_row.frame_id),
                    jetson_timestamp_ns=int(zed_row.jetson_timestamp_ns),
                    zed_image_timestamp_ns=int(zed_row.zed_image_timestamp_ns),
                    depth_source_path=depth_path,
                    front_output_path=front_output,
                    depth_output_path=depth_output,
                    used_alignment_hint=bool(used_alignment),
                )
            )
        return specs

    def _select_depth_frames(self, depth_files: list[Path]) -> list[Path]:
        if self.semantic_frame_hz <= 0.0:
            selected = list(depth_files)
        else:
            target_period_ns = int(NS_PER_SECOND / max(0.001, float(self.semantic_frame_hz)))
            selected = []
            last_selected_ts: int | None = None
            for path in depth_files:
                timestamp_ns = int(_safe_exact_int(path.stem, 0) or 0)
                if last_selected_ts is None or timestamp_ns - last_selected_ts >= target_period_ns:
                    selected.append(path)
                    last_selected_ts = timestamp_ns
        if self.max_frames > 0:
            selected = selected[: self.max_frames]
        return selected

    def _nearest_zed_row(self, timestamp_ns: int) -> ZedFrameRow:
        best = min(self.zed_rows, key=lambda item: abs(int(item.jetson_timestamp_ns) - int(timestamp_ns)))
        return best

    def _extract_front_rgb_assets(self, specs: list[SemanticFrameSpec]) -> dict[str, float]:
        import cv2
        try:
            import pyzed.sl as sl
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "pyzed.sl unavailable while extracting front RGB from SVO2. "
                "Run through /home/zyf/imu/onlion/scripts/run_svo_depth_standalone.sh or set the onlion ZED LD_LIBRARY_PATH."
            ) from exc

        if not specs:
            raise RuntimeError("no semantic specs available for SVO extraction")

        front_dir = self.cache_dir / "front_cam"
        front_dir.mkdir(parents=True, exist_ok=True)

        if self.auto_prepared_depth_assets is not None:
            intrinsics = json.loads(self.auto_prepared_depth_assets.camera_intrinsics_path.read_text(encoding="utf-8"))
            for spec in specs:
                src = self.auto_prepared_depth_assets.front_rgb_dir / f"{spec.depth_source_timestamp_ns}.png"
                if not src.exists():
                    raise FileNotFoundError(f"auto-prepared front RGB missing: {src}")
                spec.front_output_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, spec.front_output_path)
            return {key: float(value) for key, value in intrinsics.items()}

        zed = sl.Camera()
        init = sl.InitParameters(coordinate_units=sl.UNIT.METER)
        init.depth_mode = sl.DEPTH_MODE.NONE
        init.set_from_svo_file(str(self.svo_path))
        settings_dir = Path(os.environ.get("ZED_SETTINGS_DIR", SLAM_ROOT / "runtime" / "zed_sdk" / "settings"))
        settings_dir.mkdir(parents=True, exist_ok=True)
        init.optional_settings_path = str(settings_dir.resolve()) + "/"
        err = zed.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"failed to open SVO2 for front RGB extraction: {err}")

        calib = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
        intrinsics = {
            "width": float(calib.image_size.width),
            "height": float(calib.image_size.height),
            "fx": float(calib.fx),
            "fy": float(calib.fy),
            "cx": float(calib.cx),
            "cy": float(calib.cy),
        }

        targets: dict[int, list[Path]] = {}
        for spec in specs:
            targets.setdefault(int(spec.recorded_frame_index), []).append(spec.front_output_path)
        remaining = sorted(targets)
        image = sl.Mat()
        runtime = sl.RuntimeParameters()
        cursor = 0
        try:
            while cursor < len(remaining) and zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
                recorded = int(zed.get_svo_position())
                wanted = int(remaining[cursor])
                if recorded < wanted:
                    continue
                if recorded > wanted:
                    raise RuntimeError(f"SVO extraction skipped requested frame {wanted}, reached {recorded}")
                zed.retrieve_image(image, sl.VIEW.LEFT)
                bgr = image.get_data()
                if bgr.shape[-1] == 4:
                    bgr = cv2.cvtColor(bgr, cv2.COLOR_BGRA2BGR)
                for output_path in targets[wanted]:
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(output_path), bgr)
                cursor += 1
        finally:
            zed.close()

        if cursor != len(remaining):
            raise RuntimeError(f"failed to extract all semantic RGB frames from {self.svo_path}")
        return intrinsics

    def _cuvslam_event(self, row: ZedFrameRow) -> dict[str, Any]:
        return {
            "event_type": "cuvslam_frame",
            "source": "svo_depth_replay",
            "runtime_cache": str(self.cache_dir),
            "sequence_index": int(row.recorded_frame_index),
            "timestamp_ns": int(row.jetson_timestamp_ns),
            "timestamp_s": float(row.jetson_timestamp_ns) / NS_PER_SECOND,
            "timestamp_domain": "jetson_replay",
            "jetson_timestamp_ns": int(row.jetson_timestamp_ns),
            "zed_image_timestamp_ns": int(row.zed_image_timestamp_ns),
            "frame_ids": {
                "zed_frame_id": int(row.frame_id),
                "recorded_frame_index": int(row.recorded_frame_index),
                "front_recorded_frame_index": int(row.recorded_frame_index),
            },
            "sync": {
                "jetson_timestamp_ns": int(row.jetson_timestamp_ns),
                "zed_image_timestamp_ns": int(row.zed_image_timestamp_ns),
            },
            "cuvslam": {
                "input_kind": "zed_svo2_frame",
                "open_once": True,
                "frame_lookup": "recorded_frame_index",
                "recorded_frame_index": int(row.recorded_frame_index),
                "zed_frame_id": int(row.frame_id),
                "zed_image_timestamp_ns": int(row.zed_image_timestamp_ns),
                "track_timestamp_ns": int(row.zed_image_timestamp_ns),
                "pose_output_topic": "pose_packet",
            },
        }

    def _sensor_event(self, spec: SemanticFrameSpec) -> dict[str, Any]:
        return {
            "event_type": "sensor_frame",
            "source": "svo_depth_replay",
            "runtime_cache": str(self.cache_dir),
            "sync_id": int(spec.semantic_index),
            "sequence_index": int(spec.semantic_index),
            "timestamp_ns": int(spec.runtime_timestamp_ns),
            "timestamp_s": float(spec.runtime_timestamp_ns) / NS_PER_SECOND,
            "timestamp_domain": "jetson_replay",
            "jetson_timestamp_ns": int(spec.jetson_timestamp_ns),
            "zed_image_timestamp_ns": int(spec.zed_image_timestamp_ns),
            "frame_ids": {
                "recorded_frame_index": int(spec.recorded_frame_index),
                "front_recorded_frame_index": int(spec.recorded_frame_index),
                "zed_frame_id": int(spec.zed_frame_id),
            },
            "assets": {
                "front_rgb": _asset_entry(
                    path=spec.front_output_path,
                    source_path=spec.front_output_path,
                    relative_path=Path("front_cam") / spec.front_output_path.name,
                    materialized=True,
                ),
                "depth": _asset_entry(
                    path=spec.depth_output_path,
                    source_path=spec.depth_source_path,
                    relative_path=Path("depth") / spec.depth_output_path.name,
                    materialized=False,
                ),
            },
            "sync": {
                "jetson_timestamp_ns": int(spec.jetson_timestamp_ns),
                "zed_image_timestamp_ns": int(spec.zed_image_timestamp_ns),
                "alignment_timestamp_ns": int(spec.depth_source_timestamp_ns) if spec.used_alignment_hint else None,
                "depth_timestamp_ns": int(spec.depth_source_timestamp_ns),
                "used_alignment_hint": bool(spec.used_alignment_hint),
            },
        }


def _asset_entry(
    *,
    path: Path,
    source_path: Path,
    relative_path: Path,
    materialized: bool,
) -> dict[str, Any]:
    return {
        "path": str(path),
        "source_path": str(source_path),
        "relative_path": str(relative_path),
        "exists": bool((path if materialized else source_path).exists()),
        "materialized": bool(materialized),
    }


def _event_asset_path(event: dict[str, Any], key: str) -> str | None:
    assets = event.get("assets") if isinstance(event.get("assets"), dict) else {}
    asset = assets.get(key) if isinstance(assets, dict) else None
    if not isinstance(asset, dict):
        return None
    path = asset.get("path")
    return str(path) if path else None


def _export_svo2_depth_and_rgb_from_path(*, svo_path: Path, output_dir: Path, max_frames: int = 0) -> dict[str, Any]:
    try:
        import cv2
        import pyzed.sl as sl
    except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "pyzed.sl unavailable while auto-preparing depth from SVO2. "
                "Run through /home/zyf/imu/onlion/scripts/run_svo_depth_standalone.sh or set the onlion ZED LD_LIBRARY_PATH."
            ) from exc

    svo_path = svo_path.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    front_dir = output_dir / "front_rgb"
    depth_dir = output_dir / "front_depth"
    front_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    zed = sl.Camera()
    init = sl.InitParameters(coordinate_units=sl.UNIT.METER, depth_mode=sl.DEPTH_MODE.ULTRA)
    init.set_from_svo_file(str(svo_path))
    settings_dir = Path(os.environ.get("ZED_SETTINGS_DIR", SLAM_ROOT / "runtime" / "zed_sdk" / "settings"))
    settings_dir.mkdir(parents=True, exist_ok=True)
    init.optional_settings_path = str(settings_dir.resolve()) + "/"
    err = zed.open(init)
    if err != sl.ERROR_CODE.SUCCESS:
        raise RuntimeError(f"failed to open SVO2 {svo_path}: {err}")

    calib = zed.get_camera_information().camera_configuration.calibration_parameters.left_cam
    intrinsics = {
        "width": int(calib.image_size.width),
        "height": int(calib.image_size.height),
        "fx": float(calib.fx),
        "fy": float(calib.fy),
        "cx": float(calib.cx),
        "cy": float(calib.cy),
    }
    camera_intrinsics_path = output_dir / "camera_intrinsics.json"
    camera_intrinsics_path.write_text(_json_dumps(intrinsics, indent=2), encoding="utf-8")

    image = sl.Mat()
    depth = sl.Mat()
    runtime = sl.RuntimeParameters()
    count = 0
    try:
        while zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
            if max_frames > 0 and count >= max_frames:
                break
            ts = int(zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds())
            rgb_path = front_dir / f"{ts}.png"
            depth_path = depth_dir / f"{ts}.png"
            zed.retrieve_image(image, sl.VIEW.LEFT)
            zed.retrieve_measure(depth, sl.MEASURE.DEPTH)
            rgb = image.get_data()
            if rgb.shape[-1] == 4:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGRA2BGR)
            depth_m = depth.get_data().astype(np.float32)
            depth_mm = np.nan_to_num(depth_m, nan=0.0, posinf=0.0, neginf=0.0)
            depth_mm = np.clip(depth_mm * 1000.0, 0, 65535).astype(np.uint16)
            if not cv2.imwrite(str(rgb_path), rgb):
                raise RuntimeError(f"failed to write front RGB png: {rgb_path}")
            if not cv2.imwrite(str(depth_path), depth_mm):
                raise RuntimeError(f"failed to write front depth png: {depth_path}")
            count += 1
    finally:
        zed.close()

    report = {
        "svo2": str(svo_path),
        "output": str(output_dir),
        "front_rgb_dir": str(front_dir),
        "front_depth_dir": str(depth_dir),
        "camera_intrinsics": str(camera_intrinsics_path),
        "used_zed_sdk": True,
        "frames": int(count),
    }
    (output_dir / "svo2_export_summary.json").write_text(_json_dumps(report, indent=2), encoding="utf-8")
    return report


def _join_thread(thread: threading.Thread, *, timeout_s: float | None = None) -> None:
    thread.join(timeout=timeout_s)
    if thread.is_alive():
        raise RuntimeError(f"worker did not exit: {thread.name}")


def _write_summary(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_json_dumps(payload, indent=2), encoding="utf-8")


def run_svo_depth_standalone(args: argparse.Namespace) -> int:
    _ensure_runtime_environment()

    dataset = Path(args.dataset).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    replay_cache_dir = output_dir / "replay_cache"

    source = SvoDepthReplaySource(
        dataset=dataset,
        cache_dir=replay_cache_dir,
        semantic_frame_hz=float(args.semantic_frame_hz),
        max_frames=int(args.max_frames),
        svo_path=Path(args.svo_path).resolve() if args.svo_path else None,
        depth_dir=Path(args.depth_dir).resolve() if args.depth_dir else None,
    )
    replay_summary_path = output_dir / "svo_depth_replay_summary.json"
    _write_summary(replay_summary_path, source.summary())

    if bool(args.prepare_only):
        print(_json_dumps({"prepare_only": True, "replay": source.summary()}, indent=2))
        return 0

    events = source.events()
    if not events:
        raise RuntimeError("no events generated from SVO2 + depth input")

    cuvslam_dir = output_dir / "cuvslam"
    runtime_cfg = OnlineRuntimeConfig(
        output_dir=output_dir,
        pose_mode="svo",
        cuvslam_dir=cuvslam_dir,
        svo_path=source.runtime_svo_path,
        cuvslam_snapshot_stride=int(args.cuvslam_snapshot_stride),
        cuvslam_max_snapshot_points=int(args.cuvslam_max_snapshot_points),
        cuvslam_enable_slam=bool(args.cuvslam_enable_slam),
        semantic_frame_stride=1,
        semantic_frame_hz=float(args.semantic_frame_hz),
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

    event_log = JsonlLog(output_dir / "online_runtime_events.jsonl") if bool(args.event_log) else None
    stats = LocalRuntimeStats()
    pose_cache = PoseCache()
    topology_cache = TopologyCache()

    pose_queue: queue.Queue[Any] = queue.Queue(maxsize=int(args.queue_size))
    object_queue: queue.Queue[Any] = queue.Queue(maxsize=int(args.queue_size))
    topo_queue: queue.Queue[Any] = queue.Queue(maxsize=int(args.queue_size))
    backend_queue: queue.Queue[Any] = queue.Queue(maxsize=max(32, int(args.queue_size) * 4))

    pose_provider = SvoCuVslamPoseProvider(runtime_cfg)
    object_provider = RealObjectObservationProvider(runtime_cfg)
    topology_opr_config = _first_existing_path(
        args.topology_opr_config,
        [
            SLAM_ROOT / "models" / "opr" / "minkloc3d.yaml",
            ONLION_ROOT / "models" / "opr" / "minkloc3d.yaml",
            Path("/home/zyf/Downloads/minkloc3d.yaml"),
        ],
        label="MinkLoc3D config",
    )
    topology_opr_weights = _first_existing_path(
        args.topology_opr_weights,
        [
            SLAM_ROOT / "models" / "opr" / "minkloc3d_nclt.pth",
            ONLION_ROOT / "models" / "opr" / "minkloc3d_nclt.pth",
            Path("/home/zyf/Downloads/minkloc3d_nclt.pth"),
        ],
        label="MinkLoc3D weights",
    )
    topo_provider = MinkLocDepthTopoProvider(
        runtime_cfg,
        camera_intrinsics=source.camera_intrinsics,
        max_points=int(args.topology_max_points),
        opr_config=topology_opr_config,
        opr_weights=topology_opr_weights,
        descriptor_break_threshold=float(args.topology_descriptor_break_threshold),
        node_max_travel_m=float(args.topology_node_max_travel_m),
        node_min_frames=int(args.topology_node_min_frames),
    )

    sensor_worker = SensorProducer(
        events=events,
        pose_queue=pose_queue,
        object_queue=object_queue,
        topo_queue=topo_queue,
        backend_queue=backend_queue,
        stats=stats,
        event_log=event_log,
        no_sleep=bool(args.no_sleep),
        speed=float(args.speed),
        semantic_frame_stride=1,
    )
    pose_worker = PoseWorker(
        input_queue=pose_queue,
        backend_queue=backend_queue,
        provider=pose_provider,
        pose_cache=pose_cache,
        stats=stats,
        event_log=event_log,
    )
    object_worker = ObjectWorker(
        input_queue=object_queue,
        backend_queue=backend_queue,
        provider=object_provider,
        pose_cache=pose_cache,
        topology_cache=topology_cache,
        stats=stats,
        event_log=event_log,
    )
    topo_worker = TopoWorker(
        input_queue=topo_queue,
        backend_queue=backend_queue,
        provider=topo_provider,
        pose_cache=pose_cache,
        topology_cache=topology_cache,
        stats=stats,
        event_log=event_log,
    )
    backend_worker = OnlineGraphBackend(
        backend_queue=backend_queue,
        output_dir=output_dir,
        stats=stats,
        event_log=event_log,
        flush_every=int(args.flush_every),
        waypoint_min_distance_m=float(args.waypoint_min_distance_m),
        waypoint_min_yaw_deg=float(args.waypoint_min_yaw_deg),
        keep_topology_change=True,
        topology_min_waypoints=int(args.topology_min_waypoints),
        enable_topology_hierarchy=bool(args.enable_topology_hierarchy),
        async_topology_hierarchy=bool(args.enable_topology_hierarchy and args.async_topology_hierarchy),
        topology_hierarchy_every_n_fused=int(args.topology_hierarchy_every_n_fused),
        topology_hierarchy_model=str(args.topology_hierarchy_model),
        topology_hierarchy_ollama_host=args.topology_hierarchy_ollama_host,
        topology_hierarchy_timeout_s=float(args.topology_hierarchy_timeout_s),
        topology_hierarchy_max_images=int(args.topology_hierarchy_max_images),
        rerun_dataset_root=replay_cache_dir,
        rerun_cuvslam_dir=cuvslam_dir,
        rerun_output_path=Path(args.rerun_output).resolve() if args.rerun_output else (output_dir / "rerun" / "semantic_topomap_replay.rrd"),
        export_rerun_enabled=not bool(args.disable_rerun),
        rerun_max_frames=int(args.rerun_max_frames),
        object_min_consecutive_frames=int(args.object_min_consecutive_frames),
        hfov=float(args.hfov),
        vfov=float(args.vfov),
        expected_semantic_frames=len(source.semantic_specs),
    )

    for worker in (backend_worker, pose_worker, topo_worker, object_worker, sensor_worker):
        worker.start()

    _join_thread(sensor_worker)
    _join_thread(pose_worker)
    _join_thread(topo_worker)
    _join_thread(object_worker)
    _join_thread(backend_worker)
    stats.finished_at = time.time()

    summary = {
        "schema_version": "onlion_svo_depth_standalone_v1",
        "dataset": str(dataset),
        "output_dir": str(output_dir),
        "mode": "onlion_svo2_depth_only_standalone",
        "provider_modes": {
            "pose_mode": "svo",
            "object_mode": "real",
            "topology_mode": topo_provider.mode,
        },
        "provider_config": {
            "device": runtime_cfg.device,
            "yolo_device": runtime_cfg.yolo_device,
            "sam_device": runtime_cfg.sam_device,
            "svo_path": str(runtime_cfg.svo_path) if runtime_cfg.svo_path else None,
            "depth_dir": str(source.depth_dir),
            "semantic_frame_hz": float(args.semantic_frame_hz),
            "topology_max_points": int(args.topology_max_points),
            "topology_opr_config": str(topology_opr_config),
            "topology_opr_weights": str(topology_opr_weights),
            "topology_descriptor_break_threshold": float(args.topology_descriptor_break_threshold),
            "topology_node_max_travel_m": float(args.topology_node_max_travel_m),
            "topology_node_min_frames": int(args.topology_node_min_frames),
            "enable_topology_hierarchy": bool(args.enable_topology_hierarchy),
            "async_topology_hierarchy": bool(args.enable_topology_hierarchy and args.async_topology_hierarchy),
            "topology_hierarchy_every_n_fused": int(args.topology_hierarchy_every_n_fused),
            "topology_hierarchy_model": str(args.topology_hierarchy_model),
            "topology_hierarchy_ollama_host": args.topology_hierarchy_ollama_host,
            "topology_hierarchy_timeout_s": float(args.topology_hierarchy_timeout_s),
            "topology_hierarchy_max_images": int(args.topology_hierarchy_max_images),
            "cuvslam_snapshot_stride": int(args.cuvslam_snapshot_stride),
            "cuvslam_max_snapshot_points": int(args.cuvslam_max_snapshot_points),
            "export_rerun_enabled": not bool(args.disable_rerun),
        },
        "replay": source.summary(),
        "provider_diagnostics": {
            "object": object_provider.diagnostics(),
            "topology": topo_provider.diagnostics(),
            "pose_backend": dict(pose_worker.final_summary),
            "graph_backend": dict(getattr(backend_worker, "final_summary", {})),
        },
        "runtime": stats.as_dict(),
        "outputs": {
            "replay_summary": str(replay_summary_path),
            "event_log": str(output_dir / "online_runtime_events.jsonl") if event_log is not None else None,
            "nav_graph_contents": str(output_dir / "semantic_map" / "nav_graph_contents.json"),
            "nav_graph_stats": str(output_dir / "semantic_map" / "nav_graph_stats.json"),
            "qa_final": str(output_dir / "semantic_map" / "qa_dsg" / "final_dsg.json"),
            "rerun": str((Path(args.rerun_output).resolve() if args.rerun_output else (output_dir / "rerun" / "semantic_topomap_replay.rrd"))),
        },
    }
    summary_path = output_dir / "svo_depth_run_summary.json"
    _write_summary(summary_path, summary)
    if event_log is not None:
        event_log.close()
    print(_json_dumps(summary, indent=2))

    if stats.worker_errors:
        return 2
    if stats.incomplete_frames > 0 or stats.fused_payloads != stats.produced_sensor_frames:
        return 3
    return 0


def add_parser(subparsers: argparse._SubParsersAction[Any]) -> None:
    parser = subparsers.add_parser(
        "run-svo-depth-standalone",
        help="Run the onlion SVO2 + depth standalone line, without prepared-dir or trajectory.csv input",
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--svo-path", default=None, help="Optional explicit SVO2 path; defaults to <dataset>/zed/zed.svo2")
    parser.add_argument("--depth-dir", default=None, help="Optional explicit depth directory; defaults to <dataset>/depth")
    parser.add_argument("--semantic-frame-hz", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--prepare-only", action="store_true", help="Only build replay summary and extract semantic RGB frames")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--no-sleep", action="store_true")
    parser.add_argument("--event-log", action="store_true")
    parser.add_argument("--queue-size", type=int, default=64)
    parser.add_argument("--flush-every", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--yolo-device", default=None)
    parser.add_argument("--sam-device", default=None)
    parser.add_argument("--yolo-weights", default="models/yolo/best.pt")
    parser.add_argument("--sam-checkpoint", default="models/sam/sam_vit_b_01ec64.pth")
    parser.add_argument("--sam-model-type", default="vit_b")
    parser.add_argument("--object3d-engine-root", default="third_party")
    parser.add_argument("--feature-distance-threshold", type=float, default=1.8)
    parser.add_argument("--coord-distance-threshold", type=float, default=2.5)
    parser.add_argument("--new-node-distance-threshold", type=float, default=2.7)
    parser.add_argument("--hfov", type=float, default=91.0)
    parser.add_argument("--vfov", type=float, default=65.0)
    parser.add_argument("--opr-root", default="third_party/OpenPlaceRecognition")
    parser.add_argument("--opr-config", default="models/opr/multi-image_lidar_late-fusion.yaml")
    parser.add_argument("--opr-weights", default="models/opr/multi-image_lidar_late-fusion_itlp-finetune.pth")
    parser.add_argument("--topology-max-points", type=int, default=6000)
    parser.add_argument(
        "--topology-opr-config",
        default=None,
        help="Path to OPR MinkLoc3D yaml; defaults to onlion models/opr, then /home/zyf/Downloads",
    )
    parser.add_argument(
        "--topology-opr-weights",
        default=None,
        help="Path to OPR MinkLoc3D weights; defaults to onlion models/opr, then /home/zyf/Downloads",
    )
    parser.add_argument("--topology-descriptor-break-threshold", type=float, default=0.45)
    parser.add_argument("--topology-node-max-travel-m", type=float, default=3.0)
    parser.add_argument("--topology-node-min-frames", type=int, default=4)
    parser.add_argument("--cuvslam-snapshot-stride", type=int, default=5)
    parser.add_argument("--cuvslam-max-snapshot-points", type=int, default=5000)
    parser.add_argument("--cuvslam-enable-slam", action="store_true")
    parser.add_argument(
        "--enable-topology-hierarchy",
        action="store_true",
        help="Enable LLM topology captioning and semantic region hierarchy.",
    )
    parser.add_argument(
        "--async-topology-hierarchy",
        action="store_true",
        help="When topology hierarchy is enabled, allow periodic async hierarchy refresh during runtime.",
    )
    parser.add_argument("--topology-hierarchy-every-n-fused", type=int, default=60)
    parser.add_argument("--topology-hierarchy-model", default="gemma4:12b")
    parser.add_argument("--topology-hierarchy-ollama-host", default=None)
    parser.add_argument("--topology-hierarchy-timeout-s", type=float, default=180.0)
    parser.add_argument("--topology-hierarchy-max-images", type=int, default=5)
    parser.add_argument("--disable-rerun", action="store_true")
    parser.add_argument("--rerun-output", default=None)
    parser.add_argument("--rerun-max-frames", type=int, default=-1)
    parser.add_argument("--waypoint-min-distance-m", type=float, default=0.8)
    parser.add_argument("--waypoint-min-yaw-deg", type=float, default=25.0)
    parser.add_argument("--topology-min-waypoints", type=int, default=4)
    parser.add_argument("--object-min-consecutive-frames", type=int, default=2)
    parser.set_defaults(func=run_svo_depth_standalone)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Onlion standalone SVO2 + depth online SLAM runtime")
    subparsers = parser.add_subparsers(dest="command")
    add_parser(subparsers)
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if not callable(func):
        parser.print_help()
        return 1
    return int(func(args))


if __name__ == "__main__":
    raise SystemExit(main())
