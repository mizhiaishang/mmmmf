from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any


PACKAGE_ROOT = Path(__file__).resolve().parents[3]
SLAM_ROOT = Path(os.environ.get("ONLION_SLAM_ROOT", PACKAGE_ROOT.parent / "slam_core")).resolve()


def json_dumps(payload: dict[str, Any], *, indent: int | None = None) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=indent)


def ensure_slam_imports() -> None:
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


def safe_float(value: object, default: float | None = None) -> float | None:
    if value is None:
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(number):
        return default
    return number


def safe_int(value: object, default: int | None = None) -> int | None:
    number = safe_float(value)
    if number is None:
        return default
    return int(round(number))


def as_vec3(value: object) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    x = safe_float(value[0])
    y = safe_float(value[1])
    z = safe_float(value[2])
    if x is None or y is None or z is None:
        return None
    return [float(x), float(y), float(z)]


def as_vec4(value: object) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    parts = [safe_float(item) for item in value[:4]]
    if any(item is None for item in parts):
        return None
    return [float(item) for item in parts]  # type: ignore[arg-type]


def yaw_deg_from_quat_wxyz(rotation: list[float] | None) -> float | None:
    if rotation is None or len(rotation) < 4:
        return None
    w, x, y, z = [float(item) for item in rotation[:4]]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(math.degrees(math.atan2(siny_cosp, cosy_cosp)))


def angle_delta_deg(a: float, b: float) -> float:
    return float(abs((float(a) - float(b) + 180.0) % 360.0 - 180.0))
