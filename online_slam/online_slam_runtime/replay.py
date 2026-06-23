from __future__ import annotations

import argparse
import base64
import copy
import csv
import json
import shutil
import socket
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


NS_PER_SECOND = 1_000_000_000
NS_PER_MS = 1_000_000


def _as_int(value: Any, default: int | None = None) -> int | None:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def _as_float(value: Any, default: float | None = None) -> float | None:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        return default


def _ns_from_ms(value: Any) -> int | None:
    parsed = _as_float(value)
    if parsed is None:
        return None
    return int(round(parsed * NS_PER_MS))


def _json_dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _relative_or_absolute(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _resolve_csv_path(sync_dir: Path, value: Any) -> Path | None:
    text = str(value or "").strip()
    if not text:
        return None
    path = Path(text)
    if not path.is_absolute():
        path = sync_dir / path
    return path.resolve()


def _host_port(value: str) -> tuple[str, int]:
    if ":" not in value:
        raise argparse.ArgumentTypeError("expected HOST:PORT")
    host, port_text = value.rsplit(":", 1)
    if not host:
        raise argparse.ArgumentTypeError("missing host")
    try:
        port = int(port_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("invalid port") from exc
    return host, port


@dataclass(frozen=True)
class ReplayConfig:
    dataset: Path
    mode: str = "frame"
    start_row: int = 0
    end_row: int = 0
    strict: bool = False
    prepared_dir: Path | None = None
    cache_dir: Path | None = None
    cuvslam_dir: Path | None = None
    svo_path: Path | None = None
    materialize_svo: bool = False
    materialize_assets_on_demand: bool = False


class DatasetReplaySource:
    """Builds timestamped replay events from a dataset_test3-style dataset."""

    def __init__(self, config: ReplayConfig):
        self.config = config
        self.dataset = config.dataset.resolve()
        self.sync_dir = self.dataset / "sync"
        self.alignment_path = self.sync_dir / "alignment.csv"
        self.timeline_path = self.sync_dir / "timeline.json"
        self.zed_index_path = self.dataset / "zed" / "zed_svo_index.csv"
        self.svo_path = (config.svo_path.resolve() if config.svo_path is not None else self.dataset / "zed" / "zed.svo2")
        self.prepared_dir = config.prepared_dir.resolve() if config.prepared_dir is not None else None
        self.prepared_track_path = self.prepared_dir / "track.csv" if self.prepared_dir is not None else None
        self.extracted_dir = self.prepared_dir.parent / "extracted" if self.prepared_dir is not None else None
        self.cache_dir = config.cache_dir.resolve() if config.cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.runtime_pose_track_path = self._materialize_pose_track_csv()
        self.runtime_semantic_track_path = self._initialize_semantic_track_csv()
        self.runtime_track_path = self.runtime_pose_track_path
        self.runtime_cuvslam_dir = self._materialize_cuvslam_dir(config.cuvslam_dir)
        self.runtime_svo_path = self._materialize_svo_path() if bool(config.materialize_svo) else None
        self.timeline = self._load_timeline()
        self.prepared_rows = self._load_prepared_rows()
        self.rows = self.prepared_rows if self.prepared_rows else self._load_rows()
        self.zed_rows = self._load_zed_rows()
        self.zed_rows_by_recorded_index = self._index_zed_rows_by_recorded_index()
        self._missing_assets: list[dict[str, Any]] = []

    def _load_timeline(self) -> dict[str, Any]:
        if not self.timeline_path.exists():
            return {}
        with self.timeline_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    def _load_rows(self) -> list[dict[str, Any]]:
        if not self.alignment_path.exists():
            if self.config.mode in {"frame", "stream", "both", "all"}:
                raise FileNotFoundError(f"alignment.csv not found: {self.alignment_path}")
            return []
        with self.alignment_path.open("r", newline="", encoding="utf-8") as handle:
            rows = [dict(row) for row in csv.DictReader(handle)]
        start = max(0, int(self.config.start_row))
        end = int(self.config.end_row)
        if end > 0:
            rows = rows[start:end]
        elif start > 0:
            rows = rows[start:]
        return rows

    def _materialize_pose_track_csv(self) -> Path | None:
        if self.cache_dir is None or self.prepared_track_path is None or not self.prepared_track_path.exists():
            return None
        dst = self.cache_dir / "pose_track.csv"
        shutil.copy2(self.prepared_track_path, dst)
        return dst

    def _initialize_semantic_track_csv(self) -> Path | None:
        if self.cache_dir is None or self.prepared_track_path is None or not self.prepared_track_path.exists():
            return None
        dst = self.cache_dir / "track.csv"
        with self.prepared_track_path.open("r", newline="", encoding="utf-8") as src_handle:
            reader = csv.reader(src_handle)
            header = next(reader, None)
        if not header:
            return None
        semantic_header = list(header)
        for field in ("sequence_index", "semantic_frame_index"):
            if field not in semantic_header:
                semantic_header.append(field)
        with dst.open("w", newline="", encoding="utf-8") as dst_handle:
            writer = csv.writer(dst_handle)
            writer.writerow(semantic_header)
        return dst

    def _materialize_cuvslam_dir(self, source_dir: Path | None) -> Path | None:
        if self.cache_dir is None or source_dir is None:
            return None
        source = source_dir.resolve()
        if not source.exists():
            return None
        dst_dir = self.cache_dir / "cuvslam"
        dst_dir.mkdir(parents=True, exist_ok=True)
        for name in ("trajectory.csv", "final_landmarks.ply", "replay_snapshots.json", "summary.json"):
            src = source / name
            if src.exists():
                dst = dst_dir / name
                if src.suffix.lower() == ".json":
                    self._copy_sanitized_json(src, dst, hidden_roots=[self.dataset, self.prepared_dir, source])
                else:
                    shutil.copy2(src, dst)
        return dst_dir

    def _materialize_svo_path(self) -> Path | None:
        if self.cache_dir is None:
            return self.svo_path if self.svo_path.exists() else None
        if not self.svo_path.exists():
            return None
        dst = self.cache_dir / "zed" / self.svo_path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size != self.svo_path.stat().st_size:
            shutil.copy2(self.svo_path, dst)
        return dst

    def _copy_sanitized_json(self, src: Path, dst: Path, *, hidden_roots: Iterable[Path | None]) -> None:
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
        except Exception:
            shutil.copy2(src, dst)
            return
        roots = [str(root.resolve()) for root in hidden_roots if root is not None and root.exists()]

        def sanitize(value: Any) -> Any:
            if isinstance(value, dict):
                return {str(key): sanitize(item) for key, item in value.items()}
            if isinstance(value, list):
                return [sanitize(item) for item in value]
            if isinstance(value, str):
                for root in roots:
                    if value.startswith(root):
                        return "replay_input_hidden"
                return value
            return value

        dst.write_text(json.dumps(sanitize(data), ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_prepared_rows(self) -> list[dict[str, Any]]:
        if self.prepared_track_path is None or not self.prepared_track_path.exists():
            return []
        with self.prepared_track_path.open("r", newline="", encoding="utf-8") as handle:
            rows = [dict(row) for row in csv.DictReader(handle)]
        start = max(0, int(self.config.start_row))
        end = int(self.config.end_row)
        if end > 0:
            rows = rows[start:end]
        elif start > 0:
            rows = rows[start:]
        return rows

    def _index_zed_rows_by_recorded_index(self) -> dict[int, dict[str, Any]]:
        indexed: dict[int, dict[str, Any]] = {}
        for row in self.zed_rows:
            recorded = _as_int(row.get("recorded_frame_index"))
            if recorded is not None:
                indexed[int(recorded)] = row
        return indexed

    def _load_zed_rows(self) -> list[dict[str, Any]]:
        if not self.zed_index_path.exists():
            if self.config.mode in {"cuvslam", "all"}:
                raise FileNotFoundError(f"zed_svo_index.csv not found: {self.zed_index_path}")
            return []
        with self.zed_index_path.open("r", newline="", encoding="utf-8") as handle:
            rows = [dict(row) for row in csv.DictReader(handle)]
        start = max(0, int(self.config.start_row))
        end = int(self.config.end_row)
        if end > 0:
            rows = rows[start:end]
        elif start > 0:
            rows = rows[start:]
        return rows

    def summary(self) -> dict[str, Any]:
        events = self.events()
        timestamps = [int(item["timestamp_ns"]) for item in events if item.get("timestamp_ns") is not None]
        period_ns = _as_int(self.timeline.get("period_ns"))
        return {
            "dataset": str(self.dataset),
            "alignment": str(self.alignment_path),
            "prepared_track": str(self.prepared_track_path) if self.prepared_track_path else None,
            "runtime_cache": str(self.cache_dir) if self.cache_dir else None,
            "runtime_pose_track": str(self.runtime_pose_track_path) if self.runtime_pose_track_path else None,
            "runtime_semantic_track": str(self.runtime_semantic_track_path) if self.runtime_semantic_track_path else None,
            "runtime_cuvslam_dir": str(self.runtime_cuvslam_dir) if self.runtime_cuvslam_dir else None,
            "runtime_svo_path": str(self.runtime_svo_path) if self.runtime_svo_path else None,
            "uses_prepared_track_rows": bool(self.prepared_rows),
            "timeline": self.timeline,
            "mode": self.config.mode,
            "rows": len(self.rows),
            "zed_rows": len(self.zed_rows),
            "events": len(events),
            "start_ns": min(timestamps) if timestamps else None,
            "end_ns": max(timestamps) if timestamps else None,
            "duration_s": ((max(timestamps) - min(timestamps)) / NS_PER_SECOND) if len(timestamps) >= 2 else 0.0,
            "nominal_period_s": (period_ns / NS_PER_SECOND) if period_ns else None,
            "missing_assets": self._missing_assets,
            "missing_asset_count": len(self._missing_assets),
        }

    def events(self) -> list[dict[str, Any]]:
        self._missing_assets = []
        if self.config.mode == "frame":
            events = [self._frame_event(index, row) for index, row in enumerate(self.rows)]
        elif self.config.mode == "stream":
            events = []
            for index, row in enumerate(self.rows):
                events.extend(self._stream_events(index, row))
        elif self.config.mode == "both":
            events = []
            for index, row in enumerate(self.rows):
                events.extend(self._stream_events(index, row))
                events.append(self._frame_event(index, row))
        elif self.config.mode == "cuvslam":
            events = [self._cuvslam_event(index, row) for index, row in enumerate(self.zed_rows)]
        elif self.config.mode == "all":
            events = [self._cuvslam_event(index, row) for index, row in enumerate(self.zed_rows)]
            events.extend(self._frame_event(index, row) for index, row in enumerate(self.rows))
        else:
            raise ValueError(f"unsupported replay mode: {self.config.mode}")

        events.sort(key=lambda item: (int(item["timestamp_ns"]), int(item.get("sequence_index", 0)), str(item["event_type"])))
        if events:
            first_ts = int(events[0]["timestamp_ns"])
            for replay_index, event in enumerate(events):
                event["replay_index"] = replay_index
                event["recording_elapsed_s"] = (int(event["timestamp_ns"]) - first_ts) / NS_PER_SECOND

        if self.config.strict and self._missing_assets:
            first = self._missing_assets[0]
            raise FileNotFoundError(
                f"missing replay asset {first['asset']} for sync_id={first['sync_id']}: {first['path']}"
            )
        return events

    def _cuvslam_event(self, sequence_index: int, row: dict[str, Any]) -> dict[str, Any]:
        zed_timestamp_ns = int(_as_int(row.get("zed_image_timestamp_ns"), 0) or 0)
        jetson_timestamp_ns = int(_as_int(row.get("jetson_timestamp_ns"), 0) or 0)
        frame_id = int(_as_int(row.get("frame_id"), sequence_index) or sequence_index)
        recorded_frame_index = int(_as_int(row.get("recorded_frame_index"), frame_id) or frame_id)
        return {
            "event_type": "cuvslam_frame",
            "source": "dataset_replay",
            "runtime_cache": str(self.cache_dir) if self.cache_dir else None,
            "sequence_index": sequence_index,
            "timestamp_ns": jetson_timestamp_ns,
            "timestamp_s": jetson_timestamp_ns / NS_PER_SECOND,
            "timestamp_domain": "jetson_replay",
            "jetson_timestamp_ns": jetson_timestamp_ns,
            "jetson_timestamp_s": jetson_timestamp_ns / NS_PER_SECOND,
            "zed_image_timestamp_ns": zed_timestamp_ns,
            "zed_image_timestamp_s": zed_timestamp_ns / NS_PER_SECOND,
            "frame_ids": {
                "zed_frame_id": frame_id,
                "recorded_frame_index": recorded_frame_index,
            },
            "svo": self._asset(sequence_index, "zed_svo2", self.svo_path, jetson_timestamp_ns),
            "cuvslam": {
                "input_kind": "zed_svo2_frame",
                "open_once": True,
                "frame_lookup": "recorded_frame_index",
                "recorded_frame_index": recorded_frame_index,
                "zed_frame_id": frame_id,
                "zed_image_timestamp_ns": zed_timestamp_ns,
                "track_timestamp_ns": zed_timestamp_ns,
                "pose_output_topic": "pose_packet",
            },
            "sync": {
                "jetson_timestamp_ns": jetson_timestamp_ns,
                "zed_image_timestamp_ns": zed_timestamp_ns,
                "delta_jetson_ms": _as_float(row.get("delta_jetson_ms")),
                "delta_zed_ms": _as_float(row.get("delta_zed_ms")),
            },
        }

    def _frame_event(self, sequence_index: int, row: dict[str, Any]) -> dict[str, Any]:
        if self.prepared_rows and self.prepared_dir is not None:
            return self._prepared_frame_event(sequence_index, row)
        timestamp_ns = int(_as_int(row.get("timestamp_ns"), 0) or 0)
        sync_id = int(_as_int(row.get("sync_id"), sequence_index) or sequence_index)
        depth_path = self._depth_path(row, timestamp_ns)
        return {
            "event_type": "sensor_frame",
            "source": "dataset_replay",
            "runtime_cache": str(self.cache_dir) if self.cache_dir else None,
            "sync_id": sync_id,
            "sequence_index": sequence_index,
            "timestamp_ns": timestamp_ns,
            "timestamp_s": timestamp_ns / NS_PER_SECOND,
            "frame_ids": self._frame_ids(row),
            "assets": {
                "front_rgb": self._asset(sync_id, "front_rgb", _resolve_csv_path(self.sync_dir, row.get("front_image_path")), timestamp_ns),
                "rear_rgb": self._asset(sync_id, "rear_rgb", _resolve_csv_path(self.sync_dir, row.get("rear_rgb_path")), timestamp_ns),
                "depth": self._asset(sync_id, "depth", depth_path, timestamp_ns),
                "lidar_scan": self._asset(sync_id, "lidar_scan", _resolve_csv_path(self.sync_dir, row.get("lidar_scan_path")), timestamp_ns),
            },
            "sync": self._sync_payload(row),
            "lidar": self._lidar_payload(row),
        }

    def _prepared_frame_event(self, sequence_index: int, row: dict[str, Any]) -> dict[str, Any]:
        assert self.prepared_dir is not None
        timestamp_ns = int(
            _as_int(row.get("timestamp"))
            or _as_int(row.get("front_cam_ts"))
            or _as_int(row.get("jetson_timestamp_ns"))
            or 0
        )
        front_ts = int(_as_int(row.get("front_cam_ts"), timestamp_ns) or timestamp_ns)
        rear_ts = int(_as_int(row.get("back_cam_ts"), timestamp_ns) or timestamp_ns)
        lidar_ts = int(_as_int(row.get("lidar_ts"), timestamp_ns) or timestamp_ns)
        depth_ts = int(_as_int(row.get("depth_ts"), front_ts) or front_ts)
        zed_frame_id = _as_int(row.get("zed_frame_id"))
        slam_frame_id = _as_int(row.get("slam_frame_id"))
        zed_timestamp_ns = _as_int(row.get("zed_image_timestamp_ns"))
        return {
            "event_type": "sensor_frame",
            "source": "prepared_track_replay",
            "runtime_cache": str(self.cache_dir) if self.cache_dir else None,
            "sync_id": sequence_index,
            "sequence_index": sequence_index,
            "timestamp_ns": timestamp_ns,
            "timestamp_s": timestamp_ns / NS_PER_SECOND,
            "timestamp_domain": "prepared_track_jetson",
            "jetson_timestamp_ns": _as_int(row.get("jetson_timestamp_ns"), timestamp_ns),
            "zed_image_timestamp_ns": zed_timestamp_ns,
            "frame_ids": {
                "front_frame_id": zed_frame_id,
                "front_recorded_frame_index": zed_frame_id,
                "zed_frame_id": zed_frame_id,
                "slam_frame_id": slam_frame_id,
            },
            "assets": {
                "front_rgb": self._asset(sequence_index, "front_rgb", self.prepared_dir / "front_cam" / f"{front_ts}.png", timestamp_ns),
                "rear_rgb": self._asset(sequence_index, "rear_rgb", self.prepared_dir / "back_cam" / f"{rear_ts}.png", timestamp_ns),
                "depth": self._asset(sequence_index, "depth", self.prepared_dir / "depth" / f"{depth_ts}.png", timestamp_ns),
                "lidar_scan": self._asset(sequence_index, "lidar_scan", self.prepared_dir / "lidar" / f"{lidar_ts}.bin", timestamp_ns),
            },
            "sync": {
                "sync_timestamp_ns": timestamp_ns,
                "front_dt_ms": 0.0,
                "rear_dt_ms": None,
                "jetson_timestamp_ns": _as_int(row.get("jetson_timestamp_ns"), timestamp_ns),
                "zed_image_timestamp_ns": zed_timestamp_ns,
                "slam_timestamp_ns": _as_int(row.get("slam_timestamp_ns")),
                "slam_match_dt_ns": _as_int(row.get("slam_match_dt_ns")),
            },
            "lidar": {
                "packet_start": None,
                "packet_end": None,
                "packet_count": None,
                "time_start_ns": None,
                "time_end_ns": None,
            },
            "prepared": {
                "track_csv": str(self.runtime_semantic_track_path) if self.runtime_semantic_track_path else None,
                "track_row_index": sequence_index,
                "pose_source": row.get("pose_source"),
                "slam_axis_map": row.get("slam_axis_map"),
            },
            "runtime_track_row": self._runtime_track_row_from_prepared_row(row, sequence_index),
        }

    def _stream_events(self, sequence_index: int, row: dict[str, Any]) -> list[dict[str, Any]]:
        base_ts = int(_as_int(row.get("timestamp_ns"), 0) or 0)
        sync_id = int(_as_int(row.get("sync_id"), sequence_index) or sequence_index)
        frame_ids = self._frame_ids(row)
        sync_payload = self._sync_payload(row)
        lidar_payload = self._lidar_payload(row)

        front_ts = base_ts + (_ns_from_ms(row.get("front_dt_ms")) or 0)
        rear_ts = base_ts + (_ns_from_ms(row.get("rear_dt_ms")) or 0)
        lidar_ts = _as_int(row.get("lidar_time_start_ns"), base_ts) or base_ts
        depth_path = self._depth_path(row, base_ts)

        return [
            self._stream_event(
                sync_id,
                sequence_index,
                "front_rgb",
                front_ts,
                self._asset(sync_id, "front_rgb", _resolve_csv_path(self.sync_dir, row.get("front_image_path")), front_ts),
                frame_ids,
                sync_payload,
            ),
            self._stream_event(
                sync_id,
                sequence_index,
                "rear_rgb",
                rear_ts,
                self._asset(sync_id, "rear_rgb", _resolve_csv_path(self.sync_dir, row.get("rear_rgb_path")), rear_ts),
                frame_ids,
                sync_payload,
            ),
            self._stream_event(
                sync_id,
                sequence_index,
                "depth",
                base_ts,
                self._asset(sync_id, "depth", depth_path, base_ts),
                frame_ids,
                sync_payload,
            ),
            self._stream_event(
                sync_id,
                sequence_index,
                "lidar_scan",
                lidar_ts,
                self._asset(sync_id, "lidar_scan", _resolve_csv_path(self.sync_dir, row.get("lidar_scan_path")), lidar_ts),
                frame_ids,
                sync_payload,
                lidar_payload,
            ),
        ]

    def _stream_event(
        self,
        sync_id: int,
        sequence_index: int,
        stream: str,
        timestamp_ns: int,
        asset: dict[str, Any],
        frame_ids: dict[str, Any],
        sync_payload: dict[str, Any],
        lidar_payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        event = {
            "event_type": "sensor_stream",
            "source": "dataset_replay",
            "runtime_cache": str(self.cache_dir) if self.cache_dir else None,
            "sync_id": sync_id,
            "sequence_index": sequence_index,
            "stream": stream,
            "timestamp_ns": int(timestamp_ns),
            "timestamp_s": int(timestamp_ns) / NS_PER_SECOND,
            "frame_ids": frame_ids,
            "asset": asset,
            "sync": sync_payload,
        }
        if lidar_payload is not None:
            event["lidar"] = lidar_payload
        return event

    def _depth_path(self, row: dict[str, Any], timestamp_ns: int) -> Path:
        dataset_depth = self.dataset / "depth" / f"{int(timestamp_ns)}.png"
        if dataset_depth.exists():
            return dataset_depth
        extracted_depth_dir = self.extracted_dir / "front_depth" if self.extracted_dir is not None else None
        if extracted_depth_dir is not None and extracted_depth_dir.exists():
            recorded = _as_int(row.get("front_recorded_frame_index"))
            zed_row = self.zed_rows_by_recorded_index.get(int(recorded)) if recorded is not None else None
            zed_ts = _as_int(zed_row.get("zed_image_timestamp_ns")) if isinstance(zed_row, dict) else None
            if zed_ts is not None:
                rounded_ns = int(zed_ts // 1000 * 1000)
                extracted_depth = extracted_depth_dir / f"{rounded_ns}.png"
                if extracted_depth.exists():
                    return extracted_depth
        return dataset_depth

    def _asset(self, sync_id: int, name: str, path: Path | None, timestamp_ns: int | None) -> dict[str, Any]:
        if path is None:
            payload = {"path": None, "relative_path": None, "exists": False, "timestamp_ns": timestamp_ns}
            self._missing_assets.append({"sync_id": sync_id, "asset": name, "path": None})
            return payload
        source_path = path.expanduser()
        exists = source_path.exists()
        if not exists:
            self._missing_assets.append({"sync_id": sync_id, "asset": name, "path": str(source_path)})
        if name == "zed_svo2" and self.cache_dir is not None:
            return {
                "path": None,
                "relative_path": "zed/zed.svo2",
                "exists": exists,
                "timestamp_ns": timestamp_ns,
                "dataset_asset_hidden": True,
            }
        if self.config.materialize_assets_on_demand and self.cache_dir is not None:
            runtime_path = self._runtime_asset_target(name, source_path) if exists else source_path
            return {
                "path": str(runtime_path),
                "relative_path": _relative_or_absolute(runtime_path, self.cache_dir or self.dataset),
                "exists": exists,
                "timestamp_ns": timestamp_ns,
                "source_path": str(source_path),
                "materialized": False,
            }
        runtime_path = self._runtime_asset_path(name, source_path) if exists else source_path
        return {
            "path": str(runtime_path),
            "relative_path": _relative_or_absolute(runtime_path, self.cache_dir or self.dataset),
            "exists": exists,
            "timestamp_ns": timestamp_ns,
        }

    def _runtime_asset_target(self, name: str, source: Path) -> Path:
        if self.cache_dir is None:
            return source
        subdir = {
            "front_rgb": "front_cam",
            "rear_rgb": "back_cam",
            "depth": "depth",
            "lidar_scan": "lidar",
        }.get(name)
        if subdir is None:
            return source
        return self.cache_dir / subdir / source.name

    def _runtime_asset_path(self, name: str, source: Path) -> Path:
        dst = self._runtime_asset_target(name, source)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(source, dst)
        return dst

    @staticmethod
    def _runtime_track_row_from_prepared_row(row: dict[str, Any], sequence_index: int) -> dict[str, Any]:
        track_row = dict(row)
        track_row["sequence_index"] = int(sequence_index)
        track_row["semantic_frame_index"] = None
        return track_row

    @staticmethod
    def _frame_ids(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "front_frame_id": _as_int(row.get("front_frame_id")),
            "front_recorded_frame_index": _as_int(row.get("front_recorded_frame_index")),
            "rear_frame_id": _as_int(row.get("rear_frame_id")),
        }

    @staticmethod
    def _sync_payload(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "sync_timestamp_ns": _as_int(row.get("timestamp_ns")),
            "front_dt_ms": _as_float(row.get("front_dt_ms")),
            "rear_dt_ms": _as_float(row.get("rear_dt_ms")),
        }

    @staticmethod
    def _lidar_payload(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "packet_start": _as_int(row.get("lidar_packet_start")),
            "packet_end": _as_int(row.get("lidar_packet_end")),
            "packet_count": _as_int(row.get("lidar_packet_count")),
            "time_start_ns": _as_int(row.get("lidar_time_start_ns")),
            "time_end_ns": _as_int(row.get("lidar_time_end_ns")),
        }


class RealtimeReplayClock:
    def __init__(self, *, speed: float = 1.0, no_sleep: bool = False):
        if speed <= 0:
            raise ValueError("--speed must be > 0")
        self.speed = float(speed)
        self.no_sleep = bool(no_sleep)
        self._wall_start = time.monotonic()
        self._recording_start_ns = 0

    def reset(self, recording_start_ns: int) -> None:
        self._wall_start = time.monotonic()
        self._recording_start_ns = int(recording_start_ns)

    def wait_until(self, timestamp_ns: int) -> float:
        if self.no_sleep:
            return 0.0
        recording_elapsed_s = (int(timestamp_ns) - self._recording_start_ns) / NS_PER_SECOND
        target_elapsed_s = recording_elapsed_s / self.speed
        deadline = self._wall_start + max(0.0, target_elapsed_s)
        sleep_s = deadline - time.monotonic()
        if sleep_s > 0:
            time.sleep(sleep_s)
        return max(0.0, sleep_s)


class Publisher:
    def publish(self, event: dict[str, Any]) -> None:
        raise NotImplementedError

    def close(self) -> None:
        return None


class StdoutPublisher(Publisher):
    def publish(self, event: dict[str, Any]) -> None:
        print(_json_dumps(event), flush=True)


class JsonlPublisher(Publisher):
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("w", encoding="utf-8")

    def publish(self, event: dict[str, Any]) -> None:
        self.handle.write(_json_dumps(event) + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


class TcpJsonlPublisher(Publisher):
    def __init__(self, host: str, port: int, timeout_s: float = 10.0):
        self.host = host
        self.port = int(port)
        self.sock = socket.create_connection((self.host, self.port), timeout=timeout_s)

    def publish(self, event: dict[str, Any]) -> None:
        self.sock.sendall((_json_dumps(event) + "\n").encode("utf-8"))

    def close(self) -> None:
        self.sock.close()


class UdpJsonPublisher(Publisher):
    def __init__(self, host: str, port: int):
        self.addr = (host, int(port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def publish(self, event: dict[str, Any]) -> None:
        payload = _json_dumps(event).encode("utf-8")
        if len(payload) > 65000:
            raise ValueError("UDP payload is too large; use refs mode or TCP/HTTP")
        self.sock.sendto(payload, self.addr)

    def close(self) -> None:
        self.sock.close()


class HttpJsonPublisher(Publisher):
    def __init__(self, url: str, timeout_s: float = 10.0):
        self.url = url
        self.timeout_s = float(timeout_s)

    def publish(self, event: dict[str, Any]) -> None:
        request = urllib.request.Request(
            self.url,
            data=_json_dumps(event).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            response.read()


class MultiPublisher(Publisher):
    def __init__(self, publishers: Iterable[Publisher]):
        self.publishers = list(publishers)

    def publish(self, event: dict[str, Any]) -> None:
        for publisher in self.publishers:
            publisher.publish(event)

    def close(self) -> None:
        for publisher in reversed(self.publishers):
            publisher.close()


def _inline_asset(asset: dict[str, Any], max_bytes: int) -> None:
    path_text = asset.get("path")
    if not path_text or not asset.get("exists"):
        return
    path = Path(str(path_text))
    try:
        size = path.stat().st_size
    except OSError as exc:
        asset["inline_error"] = str(exc)
        return
    asset["size_bytes"] = int(size)
    if size > max_bytes:
        asset["inline_skipped"] = f"asset exceeds inline max bytes ({max_bytes})"
        return
    try:
        asset["bytes_b64"] = base64.b64encode(path.read_bytes()).decode("ascii")
        asset["encoding"] = "base64"
    except OSError as exc:
        asset["inline_error"] = str(exc)


def inline_media(event: dict[str, Any], max_bytes: int) -> dict[str, Any]:
    event = copy.deepcopy(event)
    if "asset" in event and isinstance(event["asset"], dict):
        _inline_asset(event["asset"], max_bytes)
    assets = event.get("assets")
    if isinstance(assets, dict):
        for asset in assets.values():
            if isinstance(asset, dict):
                _inline_asset(asset, max_bytes)
    return event


def build_publishers(args: argparse.Namespace) -> MultiPublisher:
    publishers: list[Publisher] = []
    if args.stdout:
        publishers.append(StdoutPublisher())
    if args.jsonl:
        publishers.append(JsonlPublisher(Path(args.jsonl)))
    if args.tcp:
        host, port = _host_port(args.tcp)
        publishers.append(TcpJsonlPublisher(host, port))
    if args.udp:
        host, port = _host_port(args.udp)
        publishers.append(UdpJsonPublisher(host, port))
    if args.http:
        publishers.append(HttpJsonPublisher(args.http))
    if not publishers:
        publishers.append(StdoutPublisher())
    return MultiPublisher(publishers)


def run_replay(args: argparse.Namespace) -> int:
    source = DatasetReplaySource(
        ReplayConfig(
            dataset=Path(args.dataset),
            mode=args.mode,
            start_row=args.start_row,
            end_row=args.end_row,
            strict=args.strict,
            prepared_dir=Path(args.prepared_dir).resolve() if args.prepared_dir else None,
        )
    )
    events = source.events()
    if args.max_events > 0:
        events = events[: args.max_events]
    if not events:
        print("no replay events selected", file=sys.stderr)
        return 1

    loops = int(args.loop)
    if loops < 0:
        raise ValueError("--loop must be >= 0")
    loop_forever = loops == 0
    loop_count = 0
    sent = 0

    publisher = build_publishers(args)
    try:
        while loop_forever or loop_count < loops:
            first_ts = int(events[0]["timestamp_ns"])
            clock = RealtimeReplayClock(speed=args.speed, no_sleep=args.no_sleep)
            clock.reset(first_ts)
            for event in events:
                clock.wait_until(int(event["timestamp_ns"]))
                outgoing = event
                if args.inline_media:
                    outgoing = inline_media(event, max_bytes=int(args.inline_max_bytes))
                outgoing = copy.deepcopy(outgoing)
                outgoing["replay"] = {
                    "loop_index": loop_count,
                    "sent_index": sent,
                    "wall_time_unix_s": time.time(),
                    "speed": float(args.speed),
                }
                publisher.publish(outgoing)
                sent += 1
                if args.progress_every > 0 and sent % args.progress_every == 0:
                    print(f"[replay] sent={sent} event_ts={event['timestamp_ns']}", file=sys.stderr, flush=True)
            loop_count += 1
    finally:
        publisher.close()

    print(f"[replay] finished sent={sent} loops={loop_count}", file=sys.stderr)
    return 0


def run_summary(args: argparse.Namespace) -> int:
    source = DatasetReplaySource(
        ReplayConfig(
            dataset=Path(args.dataset),
            mode=args.mode,
            start_row=args.start_row,
            end_row=args.end_row,
            strict=False,
            prepared_dir=Path(args.prepared_dir).resolve() if args.prepared_dir else None,
        )
    )
    print(json.dumps(source.summary(), ensure_ascii=False, indent=2))
    return 0


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dataset", default="/home/zyf/Desktop/dataset_test3", help="Dataset root with sync/alignment.csv")
    parser.add_argument("--mode", choices=["frame", "stream", "both", "cuvslam", "all"], default="frame")
    parser.add_argument("--start-row", type=int, default=0, help="First alignment/ZED index row to replay")
    parser.add_argument("--end-row", type=int, default=0, help="Stop before this alignment/ZED index row; 0 means no limit")
    parser.add_argument("--prepared-dir", default=None, help="Prepared output directory used to resolve extracted depth assets")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m online_slam_runtime")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("summary", help="Inspect replay schedule and missing assets")
    add_common_args(p)
    p.set_defaults(func=run_summary)

    p = sub.add_parser("replay", help="Replay dataset messages using recording timestamps")
    add_common_args(p)
    p.add_argument("--speed", type=float, default=1.0, help="1.0 is real time, 2.0 is twice as fast")
    p.add_argument("--no-sleep", action="store_true", help="Send immediately while preserving event timestamps")
    p.add_argument("--max-events", type=int, default=0, help="Limit events after schedule construction")
    p.add_argument("--loop", type=int, default=1, help="Replay loops; 0 means forever")
    p.add_argument("--strict", action="store_true", help="Fail if any referenced sensor file is missing")
    p.add_argument("--stdout", action="store_true", help="Publish newline-delimited JSON to stdout")
    p.add_argument("--jsonl", default=None, help="Publish newline-delimited JSON to a file")
    p.add_argument("--tcp", default=None, help="Publish newline-delimited JSON to HOST:PORT")
    p.add_argument("--udp", default=None, help="Publish one JSON datagram per event to HOST:PORT")
    p.add_argument("--http", default=None, help="POST every event as JSON to URL")
    p.add_argument("--inline-media", action="store_true", help="Embed asset bytes as base64 instead of sending paths only")
    p.add_argument("--inline-max-bytes", type=int, default=10_000_000)
    p.add_argument("--progress-every", type=int, default=25)
    p.set_defaults(func=run_replay)

    from .parallel_runtime import add_run_online_parser

    add_run_online_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
