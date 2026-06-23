from __future__ import annotations

from pathlib import Path
from typing import Any
import copy
import json
import subprocess
import sys

from .common import ensure_slam_imports
from .common import SLAM_ROOT


class FinalExporter:
    """Final export bridge to the existing offline semantic_topomap utilities."""

    def __init__(
        self,
        *,
        semantic_dir: Path,
        qa_dsg_output_dir: Path,
        enable_topology_hierarchy: bool = False,
        topology_hierarchy_model: str = "gemma4:12b",
        topology_hierarchy_ollama_host: str | None = None,
        topology_hierarchy_timeout_s: float = 180.0,
        topology_hierarchy_max_images: int = 5,
        topology_hierarchy_caption_cache_dir: Path | None = None,
        track_csv_path: Path | None = None,
    ) -> None:
        ensure_slam_imports()
        from nav_graph_export_utils import export_graph_visualization_3d, export_object3d_tracking_visualization
        from semantic_topomap.llm_topology_hierarchy import attach_llm_topology_hierarchy
        from semantic_topomap.qa_dsg import export_qa_dsg_from_paths

        self.semantic_dir = semantic_dir.resolve()
        self.qa_dsg_output_dir = qa_dsg_output_dir.resolve()
        self.enable_topology_hierarchy = bool(enable_topology_hierarchy)
        self.topology_hierarchy_model = str(topology_hierarchy_model or "gemma4:12b")
        self.topology_hierarchy_ollama_host = topology_hierarchy_ollama_host
        self.topology_hierarchy_timeout_s = float(topology_hierarchy_timeout_s)
        self.topology_hierarchy_max_images = int(topology_hierarchy_max_images)
        self.topology_hierarchy_caption_cache_dir = (
            topology_hierarchy_caption_cache_dir.resolve()
            if topology_hierarchy_caption_cache_dir is not None
            else None
        )
        self.track_csv_path = track_csv_path
        self.attach_llm_topology_hierarchy = attach_llm_topology_hierarchy
        self.export_qa_dsg_from_paths = export_qa_dsg_from_paths
        self.export_graph_visualization_3d = export_graph_visualization_3d
        self.export_object3d_tracking_visualization = export_object3d_tracking_visualization

    def maybe_attach_topology_hierarchy(
        self,
        *,
        nav_builder: Any,
        nav_contents: dict[str, Any],
        visual_evidence: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.enable_topology_hierarchy and nav_contents.get("topologies"):
            hierarchy_summary = self.attach_llm_topology_hierarchy(
                graph=nav_builder.graph,
                nav_contents=nav_contents,
                output_dir=self.semantic_dir,
                model=self.topology_hierarchy_model,
                ollama_host=self.topology_hierarchy_ollama_host,
                timeout_s=self.topology_hierarchy_timeout_s,
                max_images_per_topology=self.topology_hierarchy_max_images,
                caption_cache_dir=self.topology_hierarchy_caption_cache_dir,
                enable_region_naming=True,
            )
            nav_builder.nav.write_graph(nav_builder.graph, nav_builder.graph_output)
            nav_contents = nav_builder.export_graph_contents(
                nav_builder.graph,
                nav_builder.contents_output,
                nav_builder.graph_output,
            )
            visual_evidence.attach_to_nav_contents(nav_contents)
            return nav_contents, hierarchy_summary
        return nav_contents, {
            "enabled": bool(self.enable_topology_hierarchy),
            "skipped": True,
            "reason": "disabled_or_no_topologies",
        }

    def attach_topology_hierarchy_to_graph(
        self,
        *,
        graph: Any,
        nav_contents: dict[str, Any],
        output_dir: Path | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if not self.enable_topology_hierarchy or not nav_contents.get("topologies"):
            return graph, {
                "enabled": bool(self.enable_topology_hierarchy),
                "skipped": True,
                "reason": "disabled_or_no_topologies",
            }
        target_dir = (output_dir or self.semantic_dir).resolve()
        hierarchy_summary = self.attach_llm_topology_hierarchy(
            graph=graph,
            nav_contents=copy.deepcopy(nav_contents),
            output_dir=target_dir,
            model=self.topology_hierarchy_model,
            ollama_host=self.topology_hierarchy_ollama_host,
            timeout_s=self.topology_hierarchy_timeout_s,
            max_images_per_topology=self.topology_hierarchy_max_images,
            caption_cache_dir=self.topology_hierarchy_caption_cache_dir,
            enable_region_naming=False,
        )
        return graph, hierarchy_summary

    def export_html(
        self,
        *,
        nav_contents: dict[str, Any],
        tracking_summary: dict[str, Any],
    ) -> dict[str, str]:
        nav_html = self.semantic_dir / "nav_graph_visualization_3d.html"
        object_html = self.semantic_dir / "object3d_global_map.html"
        nav_html.parent.mkdir(parents=True, exist_ok=True)
        self.export_graph_visualization_3d(nav_contents, nav_html)
        self.export_object3d_tracking_visualization(tracking_summary, object_html)
        return {
            "nav_visualization_3d_html": str(nav_html),
            "object3d_global_map_html": str(object_html),
        }

    def export_rerun(
        self,
        *,
        dataset_root: Path,
        cuvslam_dir: Path | None,
        output_path: Path | None = None,
        max_frames: int = -1,
        show_hierarchy: bool = True,
    ) -> dict[str, Any]:
        script = SLAM_ROOT / "semantic_topomap" / "visualization" / "export_rerun_legacy.py"
        if not script.exists():
            return {"enabled": False, "skipped": True, "reason": f"missing_exporter:{script}"}
        output = (output_path or (self.semantic_dir.parent / "rerun" / "semantic_topomap_replay.rrd")).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        cuvslam_root = (cuvslam_dir or (self.semantic_dir.parent / "cuvslam")).resolve()
        track_csv_exists = (dataset_root / "track.csv").exists()
        nav_contents_path = self.semantic_dir / "nav_graph_contents.json"
        nav_contents_payload: dict[str, Any] = {}
        if nav_contents_path.exists():
            try:
                nav_contents_payload = json.loads(nav_contents_path.read_text(encoding="utf-8"))
            except Exception:
                nav_contents_payload = {}
        waypoint_image_fallback = False
        if isinstance(nav_contents_payload.get("waypoints"), list):
            for waypoint in nav_contents_payload.get("waypoints", []):
                if not isinstance(waypoint, dict):
                    continue
                image_path = str(
                    waypoint.get("image_path")
                    or (waypoint.get("image") or {}).get("source_image_path")
                    or (waypoint.get("image") or {}).get("path")
                    or ""
                )
                if image_path:
                    waypoint_image_fallback = True
                    break
        required = [
            nav_contents_path,
            self.semantic_dir / "object3d_tracking_summary.json",
            self.semantic_dir / "nav_graph_stats.json",
            cuvslam_root / "trajectory.csv",
            cuvslam_root / "final_landmarks.ply",
        ]
        if not track_csv_exists and not waypoint_image_fallback:
            required.append(dataset_root / "track.csv")
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            return {
                "enabled": True,
                "skipped": True,
                "reason": "missing_required_inputs",
                "missing": missing,
                "output": str(output),
            }
        cmd = [
            sys.executable,
            str(script),
            "--result-dir",
            str(self.semantic_dir),
            "--dataset-root",
            str(dataset_root),
            "--cuvslam-dir",
            str(cuvslam_root),
            "--output",
            str(output),
            "--max-frames",
            str(int(max_frames)),
            "--cloud-points",
            "12000",
            "--image-width",
            "640",
            "--grow-pointcloud",
            "--show-full-cuvslam-trajectory",
            "--object-label-mode",
            "none",
            "--black-background",
        ]
        if show_hierarchy:
            cmd.append("--show-hierarchy")
        try:
            completed = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=180)
        except Exception as exc:  # noqa: BLE001
            return {"enabled": True, "output": str(output), "ok": False, "error": str(exc)}
        summary_path = output.with_suffix(".summary.json")
        return {
            "enabled": True,
            "ok": completed.returncode == 0,
            "output": str(output),
            "summary": str(summary_path) if summary_path.exists() else None,
            "returncode": int(completed.returncode),
            "stderr_tail": completed.stderr[-2000:] if completed.stderr else "",
        }

    def export_qa(
        self,
        *,
        nav_contents_path: Path,
        tracking_summary_path: Path | None,
        mapping_events_path: Path | None,
        write_live_snapshot: bool = False,
    ) -> dict[str, Any]:
        return self.export_qa_dsg_from_paths(
            nav_contents_path=nav_contents_path,
            tracking_summary_path=tracking_summary_path,
            track_csv_path=self.track_csv_path,
            output_dir=self.qa_dsg_output_dir,
            mapping_events_path=mapping_events_path,
            write_live_snapshot=write_live_snapshot,
        )
