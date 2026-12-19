"""Strict server-side validation for /simulate inputs. Raises ScenarioError (-> HTTP 422)."""
from __future__ import annotations

import math
from typing import Any

from fireline.contracts import DEFAULT_UNIT_TYPES, GRID_N, SCENARIOS

MAX_LIVE_SEEDS = 5
MAX_SEED = 100_000
MAX_IGNITIONS = 20
MAX_POLYGONS = 5
MAX_LINES = 5
MAX_VERTICES = 50
MAX_UNITS_PER_TYPE = 12
MAX_UNITS_TOTAL = 30

_NUM_RANGES: dict[str, tuple[float, float]] = {
    "wind_speed_ms": (0.0, 30.0),
    "wind_dir_deg": (0.0, 360.0),
    "temp_c": (-10.0, 50.0),
    "rh_pct": (5.0, 100.0),
    "rain_mm": (0.0, 50.0),
    "shift_dir_deg": (0.0, 360.0),
    "shift_speed_ms": (0.0, 30.0),
    "cooldown_mult": (0.25, 4.0),
}
_KNOWN = set(_NUM_RANGES) | {
    "n_steps", "shift_at_step", "ignitions", "unit_counts", "no_go_polygons",
    "precut_lines", "unit_starts", "world",
}


class ScenarioError(ValueError):
    """Bad scenario input; the API maps this to HTTP 422."""


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _num(name: str, v: Any, lo: float, hi: float) -> float:
    if not _is_num(v):
        raise ScenarioError(f"{name} must be a finite number")
    if not lo <= float(v) <= hi:
        raise ScenarioError(f"{name} must be between {lo:g} and {hi:g} (got {v})")
    return float(v)


def _int(name: str, v: Any, lo: int, hi: int) -> int:
    if not _is_num(v) or float(v) != int(v):
        raise ScenarioError(f"{name} must be an integer")
    if not lo <= int(v) <= hi:
        raise ScenarioError(f"{name} must be between {lo} and {hi} (got {v})")
    return int(v)


def _cell(name: str, p: Any, n: int) -> tuple[int, int]:
    if isinstance(p, dict) and "x" in p and "y" in p:
        p = (p["x"], p["y"])
    if not isinstance(p, (list, tuple)) or len(p) != 2:
        raise ScenarioError(f"{name} must be an [x, y] pair")
    return _int(f"{name}.x", p[0], 0, n - 1), _int(f"{name}.y", p[1], 0, n - 1)


def _list(name: str, v: Any, max_len: int) -> list:
    if not isinstance(v, list):
        raise ScenarioError(f"{name} must be a list")
    if len(v) > max_len:
        raise ScenarioError(f"{name} has {len(v)} entries; maximum is {max_len}")
    return v


def raster_polygon(pts: list[tuple[int, int]], n: int) -> list[tuple[int, int]]:
    """Cells whose centre lies inside the polygon (plus the vertices); x=col, y=row."""
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    out: set[tuple[int, int]] = set(pts)
    for y in range(max(0, min(ys)), min(n - 1, max(ys)) + 1):
        for x in range(max(0, min(xs)), min(n - 1, max(xs)) + 1):
            inside = False
            j = len(pts) - 1
            for i in range(len(pts)):
                xi, yi, xj, yj = pts[i][0], pts[i][1], pts[j][0], pts[j][1]
                if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                    inside = not inside
                j = i
            if inside:
                out.add((x, y))
    return sorted(out)


def raster_line(pts: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(steps + 1):
            c = (round(x0 + (x1 - x0) * i / steps), round(y0 + (y1 - y0) * i / steps))
            if c not in out:
                out.append(c)
    return out


def validate_scenario(scenario: Any) -> str:
    if scenario not in SCENARIOS:
        raise ScenarioError(f"scenario must be one of {list(SCENARIOS)}")
    return str(scenario)


def validate_seed(seed: Any) -> int:
    return _int("seed", seed, 0, MAX_SEED)


def validate_overrides(raw: Any, n: int = GRID_N) -> dict[str, Any]:
    """Return a clean overrides dict (polygons/lines rasterised to cell lists)."""
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ScenarioError("overrides must be an object")
    unknown = sorted(set(raw) - _KNOWN)
    if unknown:
        raise ScenarioError(f"unknown override keys: {unknown}")
    out: dict[str, Any] = {}
    for k, (lo, hi) in _NUM_RANGES.items():
        if k in raw and raw[k] is not None and raw[k] != "":
            out[k] = _num(k, raw[k], lo, hi)
    n_steps = 72
    if raw.get("n_steps") is not None:
        n_steps = out["n_steps"] = _int("n_steps", raw["n_steps"], 12, 180)
    if raw.get("shift_at_step") not in (None, "", False):
        out["shift_at_step"] = _int("shift_at_step", raw["shift_at_step"], 1, n_steps - 1)
    elif "shift_at_step" in raw:
        out["shift_at_step"] = None
    if raw.get("world") is not None:
        if raw["world"] not in ("raw", "test"):
            raise ScenarioError("world must be 'raw' or 'test'")
        out["world"] = raw["world"]

    if raw.get("ignitions"):
        cells = [_cell(f"ignitions[{i}]", p, n) for i, p in enumerate(_list("ignitions", raw["ignitions"], MAX_IGNITIONS))]
        out["ignitions"] = [list(c) for c in dict.fromkeys(cells)]

    counts = None
    if raw.get("unit_counts") is not None:
        uc = raw["unit_counts"]
        if not isinstance(uc, dict):
            raise ScenarioError("unit_counts must be an object")
        bad = sorted(set(uc) - set(DEFAULT_UNIT_TYPES))
        if bad:
            raise ScenarioError(f"unit_counts has unknown unit types: {bad}")
        counts = {k: _int(f"unit_counts.{k}", v, 0, MAX_UNITS_PER_TYPE) for k, v in uc.items()}
        if sum(counts.values()) > MAX_UNITS_TOTAL:
            raise ScenarioError(f"total units must be <= {MAX_UNITS_TOTAL}")
        out["unit_counts"] = counts

    if raw.get("unit_starts"):
        us = raw["unit_starts"]
        if not isinstance(us, dict) or len(us) > MAX_UNITS_TOTAL:
            raise ScenarioError("unit_starts must be an object of unit id -> [x, y]")
        starts = {}
        for uid, p in us.items():
            t, _, idx = str(uid).rpartition("_")
            if t not in DEFAULT_UNIT_TYPES or not idx.isdigit():
                raise ScenarioError(f"unit_starts: unknown unit id {uid!r}")
            if counts is not None and int(idx) >= counts.get(t, 2):
                raise ScenarioError(f"unit_starts: {uid!r} is beyond the unit count")
            starts[str(uid)] = list(_cell(f"unit_starts.{uid}", p, n))
        out["unit_starts"] = starts

    def shapes(key: str, min_pts: int, max_n: int) -> list[list[tuple[int, int]]]:
        res = []
        for i, poly in enumerate(_list(key, raw[key], max_n)):
            pts = _list(f"{key}[{i}]", poly, MAX_VERTICES)
            if len(pts) < min_pts:
                raise ScenarioError(f"{key}[{i}] needs at least {min_pts} points")
            res.append([_cell(f"{key}[{i}][{j}]", p, n) for j, p in enumerate(pts)])
        return res

    if raw.get("no_go_polygons"):
        cells: set[tuple[int, int]] = set()
        for poly in shapes("no_go_polygons", 3, MAX_POLYGONS):
            cells.update(raster_polygon(poly, n))
        out["no_go_polygons"] = raw["no_go_polygons"]
        out["no_go_cells"] = [list(c) for c in sorted(cells)]
    if raw.get("precut_lines"):
        cells = set()
        for ln in shapes("precut_lines", 2, MAX_LINES):
            cells.update(raster_line(ln))
        out["precut_lines"] = raw["precut_lines"]
        out["firebreak_cells"] = [list(c) for c in sorted(cells)]
    return out
