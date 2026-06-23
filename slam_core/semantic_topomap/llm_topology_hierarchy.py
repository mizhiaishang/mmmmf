from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

try:
    import networkx as nx
except ImportError:  # pragma: no cover
    nx = None


SCHEMA_VERSION = "llm_topology_hierarchy_v1"
CAPTION_PROMPT_VERSION = "multi_image_scene_description_v8"
REGION_NAMING_PROMPT_VERSION = "evidence_region_naming_v4"


def normalize_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def sanitize_id(value: object) -> str:
    text = normalize_text(value)
    if not text:
        return "unknown"
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text.strip("_") or "unknown"


def safe_float(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def as_vec3(value: object) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    result = [safe_float(value[0]), safe_float(value[1]), safe_float(value[2])]
    if any(item is None for item in result):
        return None
    return [float(result[0]), float(result[1]), float(result[2])]  # type: ignore[arg-type]


def unique_ordered(values: Sequence[object]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = normalize_text(value)
        if not text or text in seen:
            continue
        seen.add(text)
        result.append(text)
    return result


def truncate_text(value: object, max_chars: int) -> str:
    text = normalize_text(value)
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 1)].rstrip("，。；、 ") + "…"


def first_sentence(value: object, max_chars: int) -> str:
    text = normalize_text(value)
    if not text:
        return ""
    parts = re.split(r"[。；;!！?？\n]+", text)
    sentence = normalize_text(parts[0]) if parts else text
    return truncate_text(sentence, max_chars)


def scene_description_text(value: object, max_chars: int = 220) -> str:
    text = neutralize_over_specific_terms(value)
    text = re.sub(r"\s+", " ", text).strip()
    return truncate_text(text, max_chars)


def neutralize_over_specific_terms(value: object) -> str:
    text = normalize_text(value)
    replacements = {
        "候客": "等待休息",
        "候厅": "等待休息区",
        "候梯": "等待",
        "电梯等待": "等待",
        "候车": "等待休息",
        "车站": "公共",
        "站台": "公共",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    for source, target in {
        "等待休息休息": "等待休息",
        "休息休息": "休息",
        "公共公共": "公共",
        "等待等待": "等待",
        "区区": "区",
    }.items():
        while source in text:
            text = text.replace(source, target)
    return text


def merge_name_counts(items: Sequence[dict[str, Any]]) -> dict[str, int]:
    merged: dict[str, int] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        for key, value in item.items():
            name = normalize_text(key)
            if not name:
                continue
            try:
                count = int(value)
            except (TypeError, ValueError):
                count = 1
            merged[name] = merged.get(name, 0) + max(0, count)
    return dict(sorted(merged.items(), key=lambda pair: (-pair[1], pair[0])))


def weighted_centroid(cards: Sequence[dict[str, Any]]) -> list[float]:
    total = 0.0
    sums = [0.0, 0.0, 0.0]
    for card in cards:
        centroid = as_vec3(card.get("centroid"))
        if centroid is None:
            continue
        weight = max(1.0, float(card.get("topology_count", 1) or 1))
        for idx in range(3):
            sums[idx] += centroid[idx] * weight
        total += weight
    if total <= 0:
        return [0.0, 0.0, 0.0]
    return [value / total for value in sums]


def resolve_path(path_value: object, roots: Sequence[Path]) -> Path | None:
    text = normalize_text(path_value)
    if not text:
        return None
    path = Path(text)
    if path.is_absolute() and path.exists():
        return path
    for root in roots:
        candidate = (root / path).resolve()
        if candidate.exists():
            return candidate
    return None


def rel_to_output(path: Path | None, output_dir: Path) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve().relative_to(output_dir.resolve()))
    except ValueError:
        return str(path)


def topology_caption_evidence_ids(card: dict[str, Any], *, max_images: int) -> list[dict[str, Any]]:
    images = card.get("images") if isinstance(card.get("images"), dict) else {}
    items = images.get("items") if isinstance(images.get("items"), list) else []
    evidence: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add_item(item: dict[str, Any] | None, fallback: object = None) -> None:
        if len(evidence) >= max(1, int(max_images)):
            return
        item = item if isinstance(item, dict) else {}
        key_parts = [
            normalize_text(item.get("source_image_path")),
            normalize_text(item.get("timestamp")),
            normalize_text(item.get("frame_index")),
            normalize_text(item.get("waypoint_id")),
            normalize_text(item.get("path") or fallback),
        ]
        key = "|".join(part for part in key_parts if part)
        if not key or key in seen:
            return
        seen.add(key)
        evidence.append(
            {
                "source_image_path": normalize_text(item.get("source_image_path")),
                "timestamp": normalize_text(item.get("timestamp")),
                "frame_index": normalize_text(item.get("frame_index")),
                "waypoint_id": normalize_text(item.get("waypoint_id")),
                "roles": unique_ordered(item.get("roles") if isinstance(item.get("roles"), list) else []),
                "path": normalize_text(item.get("path") or fallback),
            }
        )

    representative = normalize_text(images.get("representative")) if isinstance(images, dict) else ""
    if representative:
        matched = None
        for item in items:
            if isinstance(item, dict) and normalize_text(item.get("path")) == representative:
                matched = item
                break
        add_item(matched, representative)
    for item in items:
        if isinstance(item, dict):
            add_item(item)
    return evidence


def topology_caption_cache_key(card: dict[str, Any], *, model: str, max_images: int) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "prompt_version": CAPTION_PROMPT_VERSION,
        "model": normalize_text(model),
        "topology_id": normalize_text(card.get("topology_id")),
        "max_images": max(1, int(max_images)),
        "evidence": topology_caption_evidence_ids(card, max_images=max_images),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def topology_stable_caption_cache_key(card: dict[str, Any], *, model: str) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "prompt_version": CAPTION_PROMPT_VERSION,
        "model": normalize_text(model),
        "topology_id": normalize_text(card.get("topology_id")),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def is_reusable_caption(caption: object, *, expected_cache_key: str | None = None) -> bool:
    if not isinstance(caption, dict):
        return False
    if not normalize_text(caption.get("visual_summary_zh")):
        return False
    if normalize_text(caption.get("caption_source")) == "fallback":
        return False
    if normalize_text(caption.get("prompt_version")) != CAPTION_PROMPT_VERSION:
        return False
    cached_key = normalize_text(caption.get("caption_cache_key"))
    if expected_cache_key and cached_key and cached_key != expected_cache_key:
        return False
    return True


def is_reusable_stable_caption(caption: object, *, expected_stable_key: str | None = None) -> bool:
    if not is_reusable_caption(caption):
        return False
    cached_key = normalize_text(caption.get("stable_caption_cache_key"))
    if expected_stable_key and cached_key and cached_key != expected_stable_key:
        return False
    return True


def read_caption_cache(path: Path, *, expected_cache_key: str | None = None) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not is_reusable_caption(cached, expected_cache_key=expected_cache_key):
        return None
    return dict(cached)


def read_stable_caption_cache(path: Path, *, expected_stable_key: str | None = None) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        cached = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not is_reusable_stable_caption(cached, expected_stable_key=expected_stable_key):
        return None
    return dict(cached)


def write_caption_cache(path: Path, caption: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(caption, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(path)


def extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped, flags=re.IGNORECASE).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    try:
        parsed = json.loads(stripped)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        pass

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        try:
            parsed = json.loads(stripped[start : end + 1])
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def encode_image_for_ollama(path: Path, max_width: int = 768) -> str | None:
    image = cv2.imread(str(path))
    if image is None or image.size == 0:
        return None
    height, width = image.shape[:2]
    if width > max_width:
        scale = max_width / float(width)
        image = cv2.resize(image, (max_width, max(1, int(round(height * scale)))))
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        return None
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def call_ollama_json(
    *,
    host: str,
    model: str,
    messages: list[dict[str, Any]],
    timeout_s: float,
    num_predict: int = 512,
) -> dict[str, Any]:
    base = host.rstrip("/")
    if not base.startswith("http://") and not base.startswith("https://"):
        base = f"http://{base}"
    request = urllib.request.Request(
        f"{base}/api/chat",
        data=json.dumps(
            {
                "model": model,
                "messages": messages,
                "stream": False,
                "format": "json",
                "think": False,
                "options": {
                    "temperature": 0.1,
                    "top_p": 0.8,
                    "num_predict": int(num_predict),
                },
            },
            ensure_ascii=False,
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        payload = json.loads(response.read().decode("utf-8"))
    content = payload.get("message", {}).get("content")
    if not isinstance(content, str):
        content = payload.get("response", "")
    return extract_json_object(str(content))


def topology_image_paths(topology: dict[str, Any], output_dir: Path) -> list[Path]:
    roots = [output_dir, Path.cwd()]
    images = topology.get("images") if isinstance(topology.get("images"), dict) else {}
    candidates: list[object] = []
    representative = images.get("representative") if isinstance(images, dict) else None
    if representative:
        candidates.append(representative)
    for item in images.get("items", []) if isinstance(images.get("items"), list) else []:
        if not isinstance(item, dict):
            continue
        candidates.extend([item.get("path"), item.get("source_waypoint_image"), item.get("source_image_path")])
    resolved: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        path = resolve_path(candidate, roots)
        if path is None:
            continue
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        resolved.append(path)
    return resolved


def build_topology_cards(nav_contents: dict[str, Any], output_dir: Path) -> list[dict[str, Any]]:
    topologies = nav_contents.get("topologies") if isinstance(nav_contents.get("topologies"), list) else []
    waypoints = nav_contents.get("waypoints") if isinstance(nav_contents.get("waypoints"), list) else []
    edges = nav_contents.get("edges") if isinstance(nav_contents.get("edges"), dict) else {}
    topology_links = edges.get("topology_topology_inferred") if isinstance(edges.get("topology_topology_inferred"), list) else []

    waypoint_order: dict[str, int] = {}
    for index, waypoint in enumerate(waypoints):
        if isinstance(waypoint, dict) and normalize_text(waypoint.get("waypoint_id")):
            waypoint_order[normalize_text(waypoint.get("waypoint_id"))] = index

    neighbors: dict[str, list[str]] = {}
    for link in topology_links:
        if not isinstance(link, dict):
            continue
        a = normalize_text(link.get("source_topology_id"))
        b = normalize_text(link.get("target_topology_id"))
        if not a or not b or a == b:
            continue
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)

    cards: list[dict[str, Any]] = []
    for topology in topologies:
        if not isinstance(topology, dict):
            continue
        topology_id = normalize_text(topology.get("topology_id"))
        if not topology_id:
            continue
        waypoint_ids = unique_ordered(topology.get("waypoint_ids") if isinstance(topology.get("waypoint_ids"), list) else [])
        orders = [waypoint_order[item] for item in waypoint_ids if item in waypoint_order]
        image_paths = topology_image_paths(topology, output_dir)
        cards.append(
            {
                "topology_id": topology_id,
                "label": normalize_text(topology.get("label")) or normalize_text(topology.get("topology_key")) or topology_id,
                "topology_key": normalize_text(topology.get("topology_key")) or None,
                "centroid": as_vec3(topology.get("centroid")) or [0.0, 0.0, 0.0],
                "waypoint_count": int(topology.get("waypoint_count", len(waypoint_ids)) or 0),
                "object_count": int(topology.get("object_count", 0) or 0),
                "object_ids": unique_ordered(topology.get("object_ids") if isinstance(topology.get("object_ids"), list) else []),
                "object_name_counts": topology.get("object_name_counts") if isinstance(topology.get("object_name_counts"), dict) else {},
                "object_names": unique_ordered(topology.get("object_names") if isinstance(topology.get("object_names"), list) else []),
                "nav_object_names": unique_ordered(topology.get("nav_object_names") if isinstance(topology.get("nav_object_names"), list) else []),
                "waypoint_ids": waypoint_ids,
                "route_order": {
                    "first": min(orders) if orders else None,
                    "last": max(orders) if orders else None,
                },
                "neighbor_topology_ids": sorted(unique_ordered(neighbors.get(topology_id, []))),
                "image_paths": image_paths,
                "image_paths_relative": [rel_to_output(path, output_dir) for path in image_paths],
                "images": topology.get("images") if isinstance(topology.get("images"), dict) else {"items": []},
            }
        )
    cards.sort(key=lambda item: normalize_text(item.get("topology_id")))
    return cards


def fallback_topology_caption(card: dict[str, Any], *, reason: str) -> dict[str, Any]:
    object_counts = card.get("object_name_counts") if isinstance(card.get("object_name_counts"), dict) else {}
    object_names = [name for name, _count in merge_name_counts([object_counts]).items()][:4]
    place_type = "物体稀疏区域"
    if object_names:
        place_type = f"{object_names[0]}相关区域"
    visual_summary = "图片描述未生成，使用物体统计和路径邻接辅助聚类。"
    if object_names:
        visual_summary = f"主要观测到{', '.join(object_names)}，结合路径邻接辅助聚类。"
    return {
        "topology_id": card.get("topology_id"),
        "place_type": place_type,
        "visual_summary_zh": visual_summary,
        "main_objects": object_names,
        "spatial_function": "待确认",
        "scene_keywords": object_names or [normalize_text(card.get("label")) or "拓扑区域"],
        "uncertainty": reason,
        "caption_source": "fallback",
        "caption_error": reason,
        "prompt_version": CAPTION_PROMPT_VERSION,
    }


def normalize_topology_caption(caption: dict[str, Any]) -> dict[str, Any]:
    caption["place_type"] = truncate_text(neutralize_over_specific_terms(caption.get("place_type")), 12) or "未知区域"
    caption["visual_summary_zh"] = scene_description_text(caption.get("visual_summary_zh"), 220)
    caption["spatial_function"] = truncate_text(neutralize_over_specific_terms(caption.get("spatial_function")), 12) or "待确认"
    caption["uncertainty"] = truncate_text(neutralize_over_specific_terms(caption.get("uncertainty")), 40)
    caption["main_objects"] = unique_ordered(
        neutralize_over_specific_terms(item)
        for item in (caption.get("main_objects") if isinstance(caption.get("main_objects"), list) else [])
    )[:4]
    caption["scene_keywords"] = unique_ordered(
        neutralize_over_specific_terms(item)
        for item in (caption.get("scene_keywords") if isinstance(caption.get("scene_keywords"), list) else [])
    )[:6]
    caption["prompt_version"] = CAPTION_PROMPT_VERSION
    return caption


def describe_one_topology(
    card: dict[str, Any],
    *,
    output_dir: Path,
    model: str,
    host: str,
    timeout_s: float,
    max_images: int,
    shared_cache_dir: Path | None = None,
) -> dict[str, Any]:
    safe_topology = sanitize_id(card.get("topology_id"))
    cache_path = output_dir / "visual_evidence" / "topologies" / safe_topology / "caption_zh.json"
    cache_key = topology_caption_cache_key(card, model=model, max_images=max_images)
    stable_cache_key = topology_stable_caption_cache_key(card, model=model)
    shared_cache_path = None
    shared_stable_cache_path = None
    if shared_cache_dir is not None:
        shared_cache_path = shared_cache_dir.resolve() / f"{cache_key}.json"
        shared_stable_cache_path = shared_cache_dir.resolve() / "by_topology" / f"{safe_topology}.json"
        cached = read_caption_cache(shared_cache_path, expected_cache_key=cache_key)
        if cached is not None:
            cached["caption_source"] = "shared_cache"
            cached["caption_cache_key"] = cache_key
            cached["stable_caption_cache_key"] = stable_cache_key
            cached["caption_cache_path"] = rel_to_output(cache_path, output_dir)
            cached["shared_caption_cache_path"] = str(shared_cache_path)
            cached["shared_stable_caption_cache_path"] = str(shared_stable_cache_path)
            write_caption_cache(shared_stable_cache_path, cached)
            write_caption_cache(cache_path, cached)
            return cached

    cached = read_caption_cache(cache_path, expected_cache_key=cache_key)
    if cached is not None:
        cached["caption_source"] = "cache"
        cached["caption_cache_key"] = cache_key
        cached["stable_caption_cache_key"] = stable_cache_key
        cached["caption_cache_path"] = rel_to_output(cache_path, output_dir)
        if shared_stable_cache_path is not None:
            cached["shared_stable_caption_cache_path"] = str(shared_stable_cache_path)
            write_caption_cache(shared_stable_cache_path, cached)
        return cached

    if shared_stable_cache_path is not None:
        cached = read_stable_caption_cache(shared_stable_cache_path, expected_stable_key=stable_cache_key)
        if cached is not None:
            cached["caption_source"] = "stable_topology_cache"
            cached["caption_cache_key"] = cache_key
            cached["stable_caption_cache_key"] = stable_cache_key
            cached["caption_cache_path"] = rel_to_output(cache_path, output_dir)
            cached["shared_stable_caption_cache_path"] = str(shared_stable_cache_path)
            if shared_cache_path is not None:
                cached["shared_caption_cache_path"] = str(shared_cache_path)
                write_caption_cache(shared_cache_path, cached)
            write_caption_cache(cache_path, cached)
            return cached

    encoded_images: list[str] = []
    for image_path in card.get("image_paths", [])[: max(1, max_images)]:
        if not isinstance(image_path, Path):
            continue
        encoded = encode_image_for_ollama(image_path)
        if encoded:
            encoded_images.append(encoded)

    metadata = {
        "topology_id": card.get("topology_id"),
        "label": card.get("label"),
        "centroid": card.get("centroid"),
        "waypoint_count": card.get("waypoint_count"),
        "object_count": card.get("object_count"),
        "object_name_counts": card.get("object_name_counts"),
        "neighbor_topology_ids": card.get("neighbor_topology_ids"),
        "route_order": card.get("route_order"),
        "image_roles": [
            {
                "roles": item.get("roles", []),
                "selection_reasons": item.get("selection_reasons", []),
            }
            for item in card.get("images", {}).get("items", [])
            if isinstance(item, dict)
        ],
    }
    prompt = (
        "不要输出思考过程。你是机器人场景图的局部场景描述器。"
        "你将看到同一个拓扑节点的多张代表图片，这些图片来自机器人在同一局部区域内不同位置或朝向的观测。"
        "请综合所有图片，对这个局部区域做完整但不过度发散的场景描述，不要只描述单张图片。\n\n"
        "只输出严格 JSON，不要输出 Markdown。JSON 字段必须包含："
        "topology_id, place_type, visual_summary_zh, main_objects, spatial_function, scene_keywords, uncertainty。\n\n"
        "硬性要求：\n"
        "1. place_type 写 2-8 个汉字的保守功能类别；证据不足时不要强行命名。\n"
        "2. visual_summary_zh 写 2-4 句自然中文，综合说明主要物体、空间布局、通行关系、可能功能和不确定信息。\n"
        "3. visual_summary_zh 应该像人在阅读多张现场照片后的场景说明，不要写成关键词摘要。\n"
        "4. 描述可以包含可见的门、窗、屏幕、座椅、桌子、走廊、墙面等稳定空间线索，但不要罗列无关细节。\n"
        "5. 如果能判断区域功能，请说明判断依据；如果无法确认，请在最后一句保守说明不确定性。\n"
        "6. 不要编造图片中没有出现的内容；不要因为单个显著物体直接推断整个区域用途。\n"
        "7. main_objects 最多 4 个，只写多图中稳定可见或对场景功能有帮助的物体/结构。\n"
        "8. spatial_function 写 2-8 个字；scene_keywords 写 3-5 个稳定短词，用于后续聚类。\n"
        "9. 不要描述画面构图、拍摄角度、光照质量，除非它们直接影响空间功能判断。\n"
        "10. 避免使用候车、候客、候梯、候厅、站台、车站等交通或候场词，除非图片中有明确文字或设施证据。\n"
        "11. uncertainty 字段只写额外不确定性；如果 visual_summary_zh 最后一句已经说明不确定性，uncertainty 可写空字符串。\n\n"
        f"拓扑节点结构信息：{json.dumps(metadata, ensure_ascii=False)}"
    )
    messages = [
        {
            "role": "system",
            "content": "你只输出一个合法 JSON 对象，所有说明都放进 JSON 字段里。",
        },
        {
            "role": "user",
            "content": prompt,
            "images": encoded_images,
        },
    ]

    started = time.perf_counter()
    try:
        caption = call_ollama_json(
            host=host,
            model=model,
            messages=messages,
            timeout_s=timeout_s,
            num_predict=760,
        )
        if not normalize_text(caption.get("visual_summary_zh")):
            raise ValueError("model returned empty visual_summary_zh")
        caption["topology_id"] = normalize_text(caption.get("topology_id")) or card.get("topology_id")
        caption = normalize_topology_caption(caption)
        caption["caption_source"] = "ollama"
        caption["caption_model"] = model
        caption["caption_elapsed_seconds"] = round(time.perf_counter() - started, 3)
    except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError, OSError) as exc:
        caption = fallback_topology_caption(card, reason=str(exc))
        caption = normalize_topology_caption(caption)
        caption["caption_elapsed_seconds"] = round(time.perf_counter() - started, 3)

    caption["caption_cache_key"] = cache_key
    caption["stable_caption_cache_key"] = stable_cache_key
    if shared_cache_path is not None and normalize_text(caption.get("caption_source")) != "fallback":
        caption["shared_caption_cache_path"] = str(shared_cache_path)
        write_caption_cache(shared_cache_path, caption)
    if shared_stable_cache_path is not None and normalize_text(caption.get("caption_source")) != "fallback":
        caption["shared_stable_caption_cache_path"] = str(shared_stable_cache_path)
        write_caption_cache(shared_stable_cache_path, caption)
    write_caption_cache(cache_path, caption)
    caption["caption_cache_path"] = rel_to_output(cache_path, output_dir)
    return caption


def describe_topologies(
    cards: list[dict[str, Any]],
    *,
    output_dir: Path,
    model: str,
    host: str,
    timeout_s: float,
    max_images: int,
    shared_cache_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    started = time.perf_counter()
    described: list[dict[str, Any]] = []
    for card in cards:
        caption = describe_one_topology(
            card,
            output_dir=output_dir,
            model=model,
            host=host,
            timeout_s=timeout_s,
            max_images=max_images,
            shared_cache_dir=shared_cache_dir,
        )
        merged = dict(card)
        merged["caption"] = caption
        described.append(merged)
    failures = [
        item["topology_id"]
        for item in described
        if isinstance(item.get("caption"), dict) and item["caption"].get("caption_source") == "fallback"
    ]
    return described, {
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "caption_count": len(described),
        "fallback_count": len(failures),
        "fallback_topology_ids": failures,
        "shared_cache_hits": sum(
            1
            for item in described
            if isinstance(item.get("caption"), dict) and item["caption"].get("caption_source") == "shared_cache"
        ),
        "stable_cache_hits": sum(
            1
            for item in described
            if isinstance(item.get("caption"), dict) and item["caption"].get("caption_source") == "stable_topology_cache"
        ),
        "local_cache_hits": sum(
            1
            for item in described
            if isinstance(item.get("caption"), dict) and item["caption"].get("caption_source") == "cache"
        ),
        "ollama_caption_count": sum(
            1
            for item in described
            if isinstance(item.get("caption"), dict) and item["caption"].get("caption_source") == "ollama"
        ),
        "prompt_version": CAPTION_PROMPT_VERSION,
    }


def text_for_card(card: dict[str, Any]) -> str:
    caption = card.get("caption") if isinstance(card.get("caption"), dict) else {}
    pieces: list[str] = [
        normalize_text(card.get("label")),
        normalize_text(caption.get("place_type")),
        first_sentence(caption.get("visual_summary_zh"), 60),
        normalize_text(caption.get("spatial_function")),
    ]
    for key in ["main_objects", "scene_keywords"]:
        values = caption.get(key)
        if isinstance(values, list):
            pieces.extend(normalize_text(value) for value in values)
    object_counts = card.get("object_name_counts") if isinstance(card.get("object_name_counts"), dict) else {}
    pieces.extend(str(key) for key in object_counts.keys())
    return " ".join(item for item in pieces if item)


def text_tokens(text: str) -> dict[str, float]:
    lowered = text.lower()
    tokens: dict[str, float] = {}
    for token in re.findall(r"[a-z0-9_]+", lowered):
        if token:
            tokens[token] = tokens.get(token, 0.0) + 1.0
    cjk = re.findall(r"[\u4e00-\u9fff]", lowered)
    for index, char in enumerate(cjk):
        tokens[char] = tokens.get(char, 0.0) + 0.4
        if index + 1 < len(cjk):
            bigram = char + cjk[index + 1]
            tokens[bigram] = tokens.get(bigram, 0.0) + 1.0
    return tokens


def sparse_cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(value * b.get(key, 0.0) for key, value in a.items())
    norm_a = math.sqrt(sum(value * value for value in a.values()))
    norm_b = math.sqrt(sum(value * value for value in b.values()))
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


def image_feature(paths: Sequence[Path]) -> np.ndarray:
    features: list[np.ndarray] = []
    for path in paths[:3]:
        image = cv2.imread(str(path))
        if image is None or image.size == 0:
            continue
        image = cv2.resize(image, (160, 96))
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).astype(np.float32)
        hist = hist.flatten()
        norm = float(np.linalg.norm(hist))
        if norm > 0:
            hist = hist / norm
        features.append(hist)
    if not features:
        return np.zeros((128,), dtype=np.float32)
    feature = np.mean(features, axis=0)
    norm = float(np.linalg.norm(feature))
    if norm > 0:
        feature = feature / norm
    return feature.astype(np.float32)


def vector_cosine(a: np.ndarray, b: np.ndarray) -> float:
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm <= 0:
        return 0.0
    return max(0.0, min(1.0, float(np.dot(a, b) / norm)))


def median_pair_distance(cards: Sequence[dict[str, Any]]) -> float:
    distances: list[float] = []
    for idx, left in enumerate(cards):
        a = as_vec3(left.get("centroid")) or [0.0, 0.0, 0.0]
        for right in cards[idx + 1 :]:
            b = as_vec3(right.get("centroid")) or [0.0, 0.0, 0.0]
            distances.append(math.hypot(a[0] - b[0], a[1] - b[1]))
    if not distances:
        return 1.0
    distances.sort()
    return max(1.0, distances[len(distances) // 2])


def split_by_route_or_position(cards: list[dict[str, Any]], target_count: int) -> list[list[dict[str, Any]]]:
    if target_count <= 1 or len(cards) <= 1:
        return [cards]

    def key(card: dict[str, Any]) -> tuple[float, float, float, str]:
        route = card.get("route_order") if isinstance(card.get("route_order"), dict) else {}
        first = route.get("first")
        centroid = as_vec3(card.get("centroid")) or [0.0, 0.0, 0.0]
        return (
            float(first) if first is not None else float("inf"),
            float(centroid[0]),
            float(centroid[1]),
            normalize_text(card.get("topology_id")),
        )

    ordered = sorted(cards, key=key)
    groups: list[list[dict[str, Any]]] = [[] for _ in range(min(target_count, len(ordered)))]
    for index, card in enumerate(ordered):
        group_index = min(len(groups) - 1, (index * len(groups)) // max(1, len(ordered)))
        groups[group_index].append(card)
    return [group for group in groups if group]


def graph_communities(cards: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    if not cards:
        return []
    if len(cards) <= 2 or nx is None:
        return [cards]

    tokens = {card["topology_id"]: text_tokens(text_for_card(card)) for card in cards}
    images = {card["topology_id"]: image_feature(card.get("image_paths", [])) for card in cards}
    scale = median_pair_distance(cards)
    card_by_id = {card["topology_id"]: card for card in cards}

    graph = nx.Graph()
    for card in cards:
        graph.add_node(card["topology_id"])

    for idx, left in enumerate(cards):
        left_id = left["topology_id"]
        left_centroid = as_vec3(left.get("centroid")) or [0.0, 0.0, 0.0]
        left_neighbors = set(left.get("neighbor_topology_ids", []) if isinstance(left.get("neighbor_topology_ids"), list) else [])
        for right in cards[idx + 1 :]:
            right_id = right["topology_id"]
            right_centroid = as_vec3(right.get("centroid")) or [0.0, 0.0, 0.0]
            text_sim = sparse_cosine(tokens[left_id], tokens[right_id])
            image_sim = vector_cosine(images[left_id], images[right_id])
            distance = math.hypot(left_centroid[0] - right_centroid[0], left_centroid[1] - right_centroid[1])
            position_sim = math.exp(-distance / scale)
            adjacent = 1.0 if right_id in left_neighbors else 0.0
            weight = 0.42 * text_sim + 0.18 * image_sim + 0.28 * position_sim + 0.12 * adjacent
            if weight >= 0.36 or adjacent:
                graph.add_edge(left_id, right_id, weight=float(weight))

    if graph.number_of_edges() == 0:
        return split_by_route_or_position(cards, max(2, int(round(math.sqrt(len(cards))))))

    communities = list(nx.community.greedy_modularity_communities(graph, weight="weight"))
    groups = [[card_by_id[topology_id] for topology_id in sorted(group)] for group in communities if group]
    groups.sort(
        key=lambda group: (
            min((card.get("route_order", {}).get("first") for card in group if isinstance(card.get("route_order"), dict) and card.get("route_order", {}).get("first") is not None), default=10**9),
            min(normalize_text(card.get("topology_id")) for card in group),
        )
    )
    return groups


def normalize_region_count(groups: list[list[dict[str, Any]]], cards: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    n = len(cards)
    if n <= 3:
        return groups if groups else ([cards] if cards else [])

    min_count = 2
    max_count = min(6, n)
    if len(groups) < min_count:
        return split_by_route_or_position(cards, max(2, int(math.ceil(math.sqrt(n)))))
    if len(groups) <= max_count:
        return groups

    # Merge the smallest neighboring groups by route order until the upper bound is met.
    merged = [list(group) for group in groups]
    while len(merged) > max_count:
        smallest_index = min(range(len(merged)), key=lambda index: len(merged[index]))
        if smallest_index == 0:
            target = 1
        elif smallest_index == len(merged) - 1:
            target = len(merged) - 2
        else:
            left_size = len(merged[smallest_index - 1])
            right_size = len(merged[smallest_index + 1])
            target = smallest_index - 1 if left_size <= right_size else smallest_index + 1
        merged[target].extend(merged[smallest_index])
        del merged[smallest_index]
    return merged


def region_candidate_from_group(index: int, group: list[dict[str, Any]]) -> dict[str, Any]:
    object_counts = merge_name_counts(
        [card.get("object_name_counts") if isinstance(card.get("object_name_counts"), dict) else {} for card in group]
    )
    captions = [card.get("caption") for card in group if isinstance(card.get("caption"), dict)]
    caption_summaries = [
        first_sentence(caption.get("visual_summary_zh"), 52)
        for caption in captions
        if normalize_text(caption.get("visual_summary_zh"))
    ]
    place_types = unique_ordered(caption.get("place_type") for caption in captions if isinstance(caption, dict))
    keywords = unique_ordered(
        keyword
        for caption in captions
        if isinstance(caption, dict)
        for keyword in (caption.get("scene_keywords") if isinstance(caption.get("scene_keywords"), list) else [])
    )
    topology_evidence = []
    for card in group:
        caption = card.get("caption") if isinstance(card.get("caption"), dict) else {}
        topology_evidence.append(
            {
                "topology_id": card.get("topology_id"),
                "place_type": caption.get("place_type"),
                "summary": first_sentence(caption.get("visual_summary_zh"), 52),
                "spatial_function": caption.get("spatial_function"),
                "keywords": unique_ordered(
                    caption.get("scene_keywords") if isinstance(caption.get("scene_keywords"), list) else []
                )[:6],
                "main_objects": unique_ordered(
                    caption.get("main_objects") if isinstance(caption.get("main_objects"), list) else []
                )[:4],
                "route_order": card.get("route_order"),
                "neighbor_topology_ids": card.get("neighbor_topology_ids"),
            }
        )
    return {
        "region_index": index,
        "region_id": f"semantic_region:L2:{index}",
        "topology_ids": [card["topology_id"] for card in group],
        "child_ids": [card["topology_id"] for card in group],
        "centroid": weighted_centroid(group),
        "topology_count": len(group),
        "waypoint_count": sum(int(card.get("waypoint_count", 0) or 0) for card in group),
        "object_count": sum(int(card.get("object_count", 0) or 0) for card in group),
        "object_name_counts": object_counts,
        "object_names": list(object_counts.keys()),
        "caption_summaries": caption_summaries[:6],
        "topology_evidence": topology_evidence,
        "place_types": place_types,
        "scene_keywords": keywords[:12],
        "clustering_method": "topology_caption_image_position_graph_community",
    }


def cluster_topologies(cards: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    started = time.perf_counter()
    raw_groups = graph_communities(cards)
    groups = normalize_region_count(raw_groups, cards)
    candidates = [region_candidate_from_group(index + 1, group) for index, group in enumerate(groups)]
    return candidates, {
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "input_topology_count": len(cards),
        "raw_region_count": len(raw_groups),
        "region_count": len(candidates),
        "method": "graph_community_over_caption_image_position_adjacency",
    }


def fallback_region_name(region: dict[str, Any]) -> tuple[str, str]:
    place_types = region.get("place_types") if isinstance(region.get("place_types"), list) else []
    object_counts = region.get("object_name_counts") if isinstance(region.get("object_name_counts"), dict) else {}
    if place_types:
        name = normalize_text(place_types[0])
    elif object_counts:
        name = f"{next(iter(object_counts.keys()))}相关区域"
    else:
        name = f"拓扑语义区域{region.get('region_index')}"
    summary = (
        f"该区域包含 {region.get('topology_count', 0)} 个拓扑节点、"
        f"{region.get('waypoint_count', 0)} 个途径点，主要依据拓扑图片描述、图片特征、位置和邻接关系聚合。"
    )
    return name, summary


def name_regions_with_llm(
    regions: list[dict[str, Any]],
    *,
    model: str,
    host: str,
    timeout_s: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    started = time.perf_counter()
    if not regions:
        return [], {"elapsed_seconds": 0.0, "source": "empty"}

    llm_input = [
        {
            "region_index": region.get("region_index"),
            "topology_ids": region.get("topology_ids"),
            "place_types": region.get("place_types"),
            "scene_keywords": region.get("scene_keywords"),
            "object_name_counts": region.get("object_name_counts"),
            "caption_summaries": region.get("caption_summaries"),
            "topology_evidence": region.get("topology_evidence"),
            "waypoint_count": region.get("waypoint_count"),
        }
        for region in regions
    ]
    prompt = (
        "你是场景图语义区域命名器。下面每个候选区域已经由算法根据拓扑节点短语义、"
        "图片特征、位置和拓扑邻接聚好类。不要改变 topology_ids，只给每个区域中文命名和摘要。\n"
        "命名原则：\n"
        "1. 必须基于该区域内多数 topology 的共同功能，不要被单张图片的颜色、材质、光线、装饰细节带偏。\n"
        "2. region_name_zh 用 4-10 个汉字，优先功能名或空间类型，例如：会议区、等待休息区、公共座椅区、开放走廊、入口过渡区。\n"
        "3. region_summary_zh 只写一句 18-38 个汉字，概括共同功能和稳定布局，不罗列所有细节。\n"
        "4. reasoning_brief_zh 只写一句 10-24 个汉字，说明主要依据，例如：多数节点为座椅等待功能。\n"
        "5. 如果同一区域内部证据混合，名称使用“复合/过渡/公共”这类保守词，不要过度具体。\n"
        "6. 禁止引入候梯、候车、车站、站台等交通/电梯功能词，除非 topology_evidence 中明确出现电梯、车辆、站台、导视文字等证据；"
        "证据不足时使用等待区、休息区、公共座椅区。\n"
        "7. root 名称应概括所有二级区域，4-12 个汉字；root 摘要 18-45 个汉字。\n"
        "输出严格 JSON：{\"regions\":[{\"region_index\":1,\"region_name_zh\":\"...\","
        "\"region_summary_zh\":\"...\",\"reasoning_brief_zh\":\"...\"}],"
        "\"root\":{\"region_name_zh\":\"...\",\"region_summary_zh\":\"...\"}}。\n\n"
        f"候选区域：{json.dumps(llm_input, ensure_ascii=False)}"
    )
    source = "ollama"
    parsed: dict[str, Any] = {}
    try:
        parsed = call_ollama_json(
            host=host,
            model=model,
            messages=[
                {"role": "system", "content": "你只输出合法 JSON，不要输出 Markdown。"},
                {"role": "user", "content": prompt},
            ],
            timeout_s=timeout_s,
            num_predict=640,
        )
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        source = f"fallback:{exc}"

    named_by_index: dict[int, dict[str, Any]] = {}
    for item in parsed.get("regions", []) if isinstance(parsed.get("regions"), list) else []:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("region_index"))
        except (TypeError, ValueError):
            continue
        named_by_index[index] = item

    named_regions: list[dict[str, Any]] = []
    for region in regions:
        index = int(region.get("region_index", len(named_regions) + 1))
        llm_name = named_by_index.get(index, {})
        fallback_name, fallback_summary = fallback_region_name(region)
        named = dict(region)
        named["region_name"] = truncate_text(
            neutralize_over_specific_terms(normalize_text(llm_name.get("region_name_zh")) or fallback_name),
            14,
        )
        named["region_summary"] = first_sentence(
            neutralize_over_specific_terms(normalize_text(llm_name.get("region_summary_zh")) or fallback_summary),
            46,
        )
        named["llm_reasoning_brief"] = first_sentence(
            neutralize_over_specific_terms(
                normalize_text(llm_name.get("reasoning_brief_zh")) or "依据拓扑短语义、图片特征、位置和邻接关系聚类。"
            ),
            34,
        )
        named["naming_prompt_version"] = REGION_NAMING_PROMPT_VERSION
        named_regions.append(named)

    root = parsed.get("root") if isinstance(parsed.get("root"), dict) else {}
    root_name = truncate_text(neutralize_over_specific_terms(normalize_text(root.get("region_name_zh")) or "整体场景"), 14)
    root_summary = first_sentence(
        neutralize_over_specific_terms(
            normalize_text(root.get("region_summary_zh")) or "该根区域包含全部二级拓扑语义区域，用于问答时从整体场景进入局部区域。"
        ),
        50,
    )
    return named_regions, {
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "source": source,
        "prompt_version": REGION_NAMING_PROMPT_VERSION,
        "root_name": root_name,
        "root_summary": root_summary,
    }


def clear_semantic_hierarchy(graph: Any) -> None:
    semantic_ids = [
        node_id
        for node_id, attrs in graph.nodes(data=True)
        if isinstance(attrs, dict) and attrs.get("node_type") == "semantic_region"
    ]
    if semantic_ids:
        graph.remove_nodes_from(semantic_ids)
    for _node_id, attrs in graph.nodes(data=True):
        if not isinstance(attrs, dict) or attrs.get("node_type") != "topology":
            continue
        attrs.pop("semantic_region_path", None)
        for level in range(1, 6):
            attrs.pop(f"semantic_region_level_{level}_id", None)
        attrs.pop("region_name", None)
        attrs.pop("region_summary", None)


def apply_topology_captions_to_graph(graph: Any, cards: Sequence[dict[str, Any]]) -> None:
    for card in cards:
        topology_id = normalize_text(card.get("topology_id"))
        if not topology_id or not graph.has_node(topology_id):
            continue
        caption = card.get("caption") if isinstance(card.get("caption"), dict) else {}
        attrs = graph.nodes[topology_id]
        attrs["semantic_region_level_1_id"] = topology_id
        attrs["topology_caption"] = caption
        attrs["topology_place_type"] = normalize_text(caption.get("place_type")) or None
        attrs["topology_visual_summary_zh"] = normalize_text(caption.get("visual_summary_zh")) or None
        attrs["topology_scene_keywords"] = unique_ordered(caption.get("scene_keywords") if isinstance(caption.get("scene_keywords"), list) else [])
        attrs["topology_caption_images"] = unique_ordered(card.get("image_paths_relative") if isinstance(card.get("image_paths_relative"), list) else [])


def add_semantic_region_node(graph: Any, region_id: str, attrs: dict[str, Any]) -> None:
    graph.add_node(
        region_id,
        node_type="semantic_region",
        semantic_level=attrs["semantic_level"],
        label=attrs["region_name"],
        region_name=attrs["region_name"],
        region_summary=attrs["region_summary"],
        centroid=attrs["centroid"],
        topology_ids=attrs["topology_ids"],
        topology_count=len(attrs["topology_ids"]),
        child_ids=attrs["child_ids"],
        child_count=len(attrs["child_ids"]),
        object_names=attrs["object_names"],
        object_name_counts=attrs["object_name_counts"],
        waypoint_count=attrs["waypoint_count"],
        object_count=attrs["object_count"],
        llm_reasoning_brief=attrs.get("llm_reasoning_brief"),
        clustering_method=attrs.get("clustering_method"),
        source_caption_summaries=attrs.get("caption_summaries", []),
        scene_keywords=attrs.get("scene_keywords", []),
    )


def attach_regions_to_graph(
    graph: Any,
    regions: list[dict[str, Any]],
    *,
    root_name: str,
    root_summary: str,
) -> dict[str, Any]:
    clear_semantic_hierarchy(graph)

    created_region_ids: list[str] = []
    for region in regions:
        region_id = normalize_text(region.get("region_id"))
        if not region_id:
            continue
        add_semantic_region_node(
            graph,
            region_id,
            {
                **region,
                "semantic_level": 2,
                "region_name": region.get("region_name") or f"语义区域{region.get('region_index')}",
                "region_summary": region.get("region_summary") or "",
                "child_ids": list(region.get("topology_ids", [])),
            },
        )
        created_region_ids.append(region_id)
        for topology_id in region.get("topology_ids", []):
            topology_id = normalize_text(topology_id)
            if not topology_id or not graph.has_node(topology_id):
                continue
            graph.add_edge(
                region_id,
                topology_id,
                edge_type="contains_topology_semantic",
                relation="semantic_topology_attachment",
                semantic_level=2,
                traversable=False,
            )
            graph.nodes[topology_id]["semantic_region_level_1_id"] = topology_id
            graph.nodes[topology_id]["semantic_region_level_2_id"] = region_id

    root_id = "semantic_region:L3:1"
    root_topology_ids = sorted(
        {
            topology_id
            for region in regions
            for topology_id in region.get("topology_ids", [])
            if normalize_text(topology_id)
        }
    )
    root_cards = [
        {
            "centroid": region.get("centroid"),
            "topology_count": len(region.get("topology_ids", [])),
        }
        for region in regions
    ]
    root_counts = merge_name_counts(
        [region.get("object_name_counts") if isinstance(region.get("object_name_counts"), dict) else {} for region in regions]
    )
    root_attrs = {
        "semantic_level": 3,
        "region_name": root_name,
        "region_summary": root_summary,
        "centroid": weighted_centroid(root_cards),
        "topology_ids": root_topology_ids,
        "child_ids": list(created_region_ids),
        "object_names": list(root_counts.keys()),
        "object_name_counts": root_counts,
        "waypoint_count": sum(int(region.get("waypoint_count", 0) or 0) for region in regions),
        "object_count": sum(int(region.get("object_count", 0) or 0) for region in regions),
        "llm_reasoning_brief": "根节点包含全部二级拓扑语义区域。",
        "clustering_method": "scene_root_over_llm_topology_regions",
        "caption_summaries": [],
        "scene_keywords": [],
    }
    add_semantic_region_node(graph, root_id, root_attrs)
    created_region_ids.append(root_id)

    for region_id in root_attrs["child_ids"]:
        if not graph.has_node(region_id):
            continue
        graph.add_edge(
            root_id,
            region_id,
            edge_type="contains_semantic_region",
            relation="semantic_region_attachment",
            semantic_level=3,
            traversable=False,
        )
        graph.nodes[region_id]["parent_semantic_region_id"] = root_id
        for topology_id in graph.nodes[region_id].get("topology_ids", []):
            if graph.has_node(topology_id):
                graph.nodes[topology_id]["semantic_region_level_3_id"] = root_id

    for node_id, attrs in graph.nodes(data=True):
        if not isinstance(attrs, dict) or attrs.get("node_type") != "topology":
            continue
        attrs["semantic_region_path"] = [
            attrs.get("semantic_region_level_1_id"),
            attrs.get("semantic_region_level_2_id"),
            attrs.get("semantic_region_level_3_id"),
        ]

    level_counts = {
        "level_1": len(root_topology_ids),
        "level_2": len(regions),
        "level_3": 1 if regions else 0,
    }
    graph.graph["semantic_hierarchy"] = {
        "schema_version": SCHEMA_VERSION,
        "levels": 3 if regions else 0,
        "includes_topology_level": True,
        "method": "vlm_caption_image_position_topology_clustering",
        "semantic_region_nodes": len(created_region_ids),
        "root_region_ids": [root_id] if regions else [],
        "level_counts": level_counts,
        "cluster_inputs": [
            "topology_vlm_caption",
            "topology_representative_image_feature",
            "topology_centroid_xy",
            "topology_adjacency",
        ],
    }
    return graph.graph["semantic_hierarchy"]


def write_hierarchy_debug(output_dir: Path, payload: dict[str, Any]) -> Path:
    path = output_dir / "visual_evidence" / "indexes" / "topology_hierarchy_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def attach_llm_topology_hierarchy(
    *,
    graph: Any,
    nav_contents: dict[str, Any],
    output_dir: str | Path,
    model: str = "gemma4:12b",
    ollama_host: str | None = None,
    timeout_s: float = 180.0,
    max_images_per_topology: int = 5,
    caption_cache_dir: str | Path | None = None,
    enable_region_naming: bool = True,
) -> dict[str, Any]:
    started = time.perf_counter()
    output_path = Path(output_dir).resolve()
    cache_path = Path(caption_cache_dir).resolve() if caption_cache_dir is not None else None
    host = normalize_text(ollama_host) or normalize_text(os.environ.get("OLLAMA_HOST")) or "http://127.0.0.1:11434"

    graph_topology_ids = {
        node_id
        for node_id, attrs in graph.nodes(data=True)
        if isinstance(attrs, dict) and attrs.get("node_type") == "topology"
    }
    cards = [
        card
        for card in build_topology_cards(nav_contents, output_path)
        if normalize_text(card.get("topology_id")) in graph_topology_ids
    ]
    cards, caption_stats = describe_topologies(
        cards,
        output_dir=output_path,
        model=model,
        host=host,
        timeout_s=float(timeout_s),
        max_images=int(max_images_per_topology),
        shared_cache_dir=cache_path,
    )
    apply_topology_captions_to_graph(graph, cards)
    regions, cluster_stats = cluster_topologies(cards)
    if enable_region_naming:
        named_regions, naming_stats = name_regions_with_llm(
            regions,
            model=model,
            host=host,
            timeout_s=float(timeout_s),
        )
    else:
        named_regions = []
        for region in regions:
            fallback_name, fallback_summary = fallback_region_name(region)
            named = dict(region)
            named["region_name"] = fallback_name
            named["region_summary"] = fallback_summary
            named["llm_reasoning_brief"] = "异步阶段仅预热拓扑描述，最终导出再统一命名。"
            named["naming_prompt_version"] = REGION_NAMING_PROMPT_VERSION
            named_regions.append(named)
        naming_stats = {
            "elapsed_seconds": 0.0,
            "source": "disabled_async_caption_warmup",
            "prompt_version": REGION_NAMING_PROMPT_VERSION,
            "root_name": "整体场景",
            "root_summary": "该根区域包含全部二级拓扑语义区域。",
        }
    hierarchy = attach_regions_to_graph(
        graph,
        named_regions,
        root_name=naming_stats.get("root_name", "整体场景"),
        root_summary=naming_stats.get("root_summary", "该根区域包含全部二级拓扑语义区域。"),
    )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "model": model,
        "ollama_host": host,
        "topology_count": len(cards),
        "region_count": len(named_regions),
        "caption": caption_stats,
        "caption_cache_dir": str(cache_path) if cache_path is not None else None,
        "clustering": cluster_stats,
        "naming": naming_stats,
        "hierarchy": hierarchy,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "regions": [
            {
                "region_id": region.get("region_id"),
                "region_name": region.get("region_name"),
                "topology_ids": region.get("topology_ids"),
                "region_summary": region.get("region_summary"),
            }
            for region in named_regions
        ],
    }
    debug_path = write_hierarchy_debug(output_path, summary)
    summary["debug_path"] = str(debug_path)
    graph.graph["semantic_hierarchy"]["timing"] = {
        "elapsed_seconds": summary["elapsed_seconds"],
        "caption_seconds": caption_stats.get("elapsed_seconds"),
        "clustering_seconds": cluster_stats.get("elapsed_seconds"),
        "naming_seconds": naming_stats.get("elapsed_seconds"),
    }
    graph.graph["semantic_hierarchy"]["caption_model"] = model
    graph.graph["semantic_hierarchy"]["debug_path"] = str(debug_path)
    return summary
