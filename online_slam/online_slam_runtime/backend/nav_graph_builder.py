from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .common import SLAM_ROOT, ensure_slam_imports, json_dumps


class OnlineNavGraphBuilder:
    """Small wrapper around the existing NetworkX nav graph importer."""

    def __init__(self, output_dir: Path):
        ensure_slam_imports()
        import build_nav_graph_nx as nav
        from nav_graph_export_utils import export_graph_contents

        self.output_dir = output_dir.resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.nav = nav
        self.export_graph_contents = export_graph_contents
        self.nav.ensure_networkx()
        self.graph_output = self.output_dir / "nav_graph.pkl"
        self.contents_output = self.output_dir / "nav_graph_contents.json"
        self.stats_output = self.output_dir / "nav_graph_stats.json"
        self._init_graph()

    def _init_graph(self) -> None:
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
        self.imported_waypoints = 0
        self.imported_observations = 0

    def reset(self) -> None:
        self._init_graph()

    def append_frame(self, payload: dict[str, Any], frame_idx: int) -> dict[str, str]:
        source_path = str(self.output_dir / f"online_step_{frame_idx:08d}.json")
        # The graph may be pruned/rebuilt between live updates and final replay.
        # Rebuild transient indexes before each append so stale object ids cannot
        # leak back into append_payload after nodes have been removed.
        self.topology_index, self.waypoint_index, self.object_index = self.nav.rebuild_spatial_indexes(self.graph)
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
        self.stats_output.write_text(json_dumps(stats, indent=2), encoding="utf-8")
        return content, stats
