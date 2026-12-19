"""Deterministic stand-in simulator for the API until sim/agents/eval land.

Strictly obeys `fireline.contracts` (`replay_to_json`, `METRIC_KEYS`, `SCENARIOS`).
All randomness is seeded. Honors wind overrides, mid-run wind shifts, custom
clicked ignitions, and unit count overrides so every UI control works end-to-end.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np

from fireline.contracts import (
    CELL_HA,
    CELL_M,
    DEFAULT_UNIT_TYPES,
    DT_MIN,
    GRID_N,
    METRIC_KEYS,
    SCENARIOS,
    CellState,
    Frame,
    GridState,
    RunResult,
    Unit,
    Weather,
    replay_to_json,
)
from fireline.testworld import ignite, make_grid, make_units, make_weather

DEFAULT_UNIT_COUNTS: dict[str, int] = {
    "ground_crew": 2,
    "engine": 2,
    "dozer": 1,
    "air_tanker": 1,
}

DEFAULT_N_STEPS = 72


def _normalize_ignitions(raw: Any, n: int = GRID_N) -> list[tuple[int, int]] | None:
    if not raw:
        return None
    cells: list[tuple[int, int]] = []
    for item in raw:
        if isinstance(item, dict) and "x" in item and "y" in item:
            x, y = int(item["x"]), int(item["y"])
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            x, y = int(item[0]), int(item[1])
        else:
            continue
        x = max(0, min(n - 1, x))
        y = max(0, min(n - 1, y))
        if (x, y) not in cells:
            cells.append((x, y))
    return cells or None


def _normalize_unit_counts(raw: Any) -> dict[str, int]:
    if not isinstance(raw, dict):
        return dict(DEFAULT_UNIT_COUNTS)
    out: dict[str, int] = {}
    for k in DEFAULT_UNIT_TYPES:
        val = raw.get(k, DEFAULT_UNIT_COUNTS[k])
        try:
            out[k] = max(0, min(12, int(val)))
        except (TypeError, ValueError):
            out[k] = DEFAULT_UNIT_COUNTS[k]
    return out


def normalize_overrides(overrides: dict[str, Any] | None) -> dict[str, Any]:
    ov = overrides or {}
    n_steps = int(ov.get("n_steps", DEFAULT_N_STEPS))
    n_steps = max(12, min(180, n_steps))
    wind_speed_ms = float(max(0.0, min(30.0, float(ov.get("wind_speed_ms", 5.0)))))
    wind_dir_deg = float(float(ov.get("wind_dir_deg", 270.0)) % 360.0)
    temp_c = float(max(0.0, min(50.0, float(ov.get("temp_c", 24.0)))))
    rh_pct = float(max(5.0, min(100.0, float(ov.get("rh_pct", 35.0)))))
    rain_mm = float(max(0.0, min(50.0, float(ov.get("rain_mm", 0.0)))))

    shift_raw = ov.get("shift_at_step", n_steps // 2)
    shift_at_step: int | None
    if shift_raw is None or shift_raw == "" or shift_raw is False:
        shift_at_step = None
    else:
        shift_at_step = max(1, min(n_steps - 1, int(shift_raw)))

    shift_dir_deg = float(float(ov.get("shift_dir_deg", 45.0)) % 360.0)
    shift_speed_raw = ov.get("shift_speed_ms")
    shift_speed_ms = (
        None if shift_speed_raw is None or shift_speed_raw == ""
        else float(max(0.0, min(30.0, float(shift_speed_raw))))
    )

    ignitions = _normalize_ignitions(ov.get("ignitions"))
    unit_counts = _normalize_unit_counts(ov.get("unit_counts"))

    return {
        "n_steps": n_steps,
        "wind_speed_ms": round(wind_speed_ms, 2),
        "wind_dir_deg": round(wind_dir_deg, 1),
        "temp_c": round(temp_c, 1),
        "rh_pct": round(rh_pct, 1),
        "rain_mm": round(rain_mm, 2),
        "shift_at_step": shift_at_step,
        "shift_dir_deg": round(shift_dir_deg, 1),
        "shift_speed_ms": None if shift_speed_ms is None else round(shift_speed_ms, 2),
        "ignitions": ignitions,
        "unit_counts": unit_counts,
    }


def _short_override_hash(ov: dict[str, Any]) -> str:
    payload = json.dumps(ov, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:6]


def _toy_spread_step(g: GridState, w: Weather, rng: np.random.Generator) -> None:
    """Stand-in spread rule biased by wind direction, speed, slope, fuel density, and wetness."""
    burning = g.state == CellState.BURNING
    if not burning.any():
        return
    to = np.radians(w.wind_to_deg)
    moist_factor = np.clip(1.0 - 0.72 * g.fuel_moisture - 0.65 * g.wetness - 0.08 * w.rain_mm, 0.08, 1.0)
    fuel_factor = np.clip(0.35 + 0.75 * g.fuel_density, 0.1, 1.2)
    dryness_temp = np.clip(0.75 + 0.015 * (w.temp_c - 20.0) - 0.005 * (w.rh_pct - 35.0), 0.55, 1.35)
    new = np.zeros_like(burning)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        bearing = np.arctan2(dc, -dr)
        diag_scale = 0.78 if (dr != 0 and dc != 0) else 1.0
        wind_term = np.exp(0.14 * w.wind_speed_ms * (np.cos(bearing - to) - 0.35))
        elev_src = np.roll(np.roll(g.elevation_m, dr, 0), dc, 1)
        dist_m = CELL_M * (np.sqrt(2.0) if (dr != 0 and dc != 0) else 1.0)
        slope_ij = np.arctan2(g.elevation_m - elev_src, dist_m)
        slope_term = np.exp(np.clip(1.4 * slope_ij, -0.5, 0.85))
        p = np.clip(0.18 * diag_scale * wind_term * slope_term * fuel_factor * moist_factor * dryness_temp, 0.0, 0.92)
        src = np.roll(np.roll(burning, dr, 0), dc, 1)
        # Prevent wrap-around ignition at edges
        if dr == 1:
            src[0, :] = False
        elif dr == -1:
            src[-1, :] = False
        if dc == 1:
            src[:, 0] = False
        elif dc == -1:
            src[:, -1] = False
        new |= src & (rng.random(g.shape) < p)

    new &= (g.state == CellState.UNBURNT) & g.burnable
    g.burn_steps_left[burning] -= 1
    g.state[burning & (g.burn_steps_left <= 0)] = CellState.BURNT
    g.state[new] = CellState.BURNING
    g.burn_steps_left[new] = 3
    # Slowly evaporate wet lines
    g.wetness[:] = np.clip(g.wetness - 0.06, 0.0, 1.0)


def _pick_target(
    u: Unit,
    scenario: str,
    burning_cells: np.ndarray,
    g: GridState,
    w: Weather,
    unit_idx: int,
    n_units: int,
) -> tuple[int, int]:
    """Return target (x, y) cell for a unit based on scenario policy."""
    if len(burning_cells) == 0:
        return u.base if u.base is not None else (u.x, u.y)

    # Distances from unit to every burning cell
    by = burning_cells[:, 0]
    bx = burning_cells[:, 1]
    if scenario == "baseline_greedy":
        d2 = (by - u.y) ** 2 + (bx - u.x) ** 2
        idx = int(np.argmin(d2))
        return int(bx[idx]), int(by[idx])

    # Optimised: spread units downwind of the fire front to cut off high-risk spread
    to_rad = np.radians(w.wind_to_deg)
    wx, wy = float(np.sin(to_rad)), float(-np.cos(to_rad))
    # Score burning cells along downwind vector + fuel/value risk
    cy, cx = float(by.mean()), float(bx.mean())
    proj = (bx - cx) * wx + (by - cy) * wy
    risk_bonus = 3.0 * g.ignition_prob[by, bx]
    spread_offset = (unit_idx - (n_units - 1) / 2.0) * 1.4
    # Lateral perpendicular vector for flanking the fire head
    px, py = -wy, wx
    lateral = np.abs(((bx - cx) * px + (by - cy) * py) - spread_offset)
    score = proj + risk_bonus - 0.35 * lateral
    idx = int(np.argmax(score))
    tx = int(np.clip(round(bx[idx] + 2.0 * wx), 0, g.shape[1] - 1))
    ty = int(np.clip(round(by[idx] + 2.0 * wy), 0, g.shape[0] - 1))
    return tx, ty


def _move_toward(u: Unit, tx: int, ty: int, max_cells: float, g: GridState) -> float:
    """Move unit up to `max_cells` toward (tx, ty), avoiding burning cells."""
    dist_cells = float(np.hypot(tx - u.x, ty - u.y))
    if dist_cells < 1e-6:
        return 0.0
    step = min(dist_cells, max(1.0, max_cells))
    nx = int(np.clip(round(u.x + (tx - u.x) / dist_cells * step), 0, g.shape[1] - 1))
    ny = int(np.clip(round(u.y + (ty - u.y) / dist_cells * step), 0, g.shape[0] - 1))
    if g.state[ny, nx] == CellState.BURNING:
        # Step to nearest non-burning neighbour of target
        best = (u.x, u.y)
        best_d = 1e9
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                cx = int(np.clip(nx + dx, 0, g.shape[1] - 1))
                cy = int(np.clip(ny + dy, 0, g.shape[0] - 1))
                if g.state[cy, cx] != CellState.BURNING:
                    d = abs(cx - u.x) + abs(cy - u.y)
                    if d < best_d:
                        best_d = d
                        best = (cx, cy)
        nx, ny = best
    moved_m = float(np.hypot(nx - u.x, ny - u.y) * CELL_M)
    u.x, u.y = nx, ny
    u.travel_m += moved_m
    return moved_m


def _apply_unit_action(
    u: Unit,
    scenario: str,
    burning_cells: np.ndarray,
    g: GridState,
    w: Weather,
    unit_idx: int,
    n_units: int,
) -> str:
    ut = DEFAULT_UNIT_TYPES[u.type]
    if scenario == "no_intervention":
        u.action = "idle"
        return "idle"

    if u.cooldown_left > 0:
        u.cooldown_left -= 1
        u.action = "idle"
        return "idle"

    if u.capacity_left <= 0:
        base = u.base or (u.x, u.y)
        if abs(u.x - base[0]) + abs(u.y - base[1]) <= 2:
            u.capacity_left = ut.capacity
            u.action = "refill"
            return "refill"
        _move_toward(u, base[0], base[1], ut.speed_cells_per_step, g)
        u.action = "move"
        return "move"

    if len(burning_cells) == 0:
        u.action = "idle"
        return "idle"

    tx, ty = _pick_target(u, scenario, burning_cells, g, w, unit_idx, n_units)
    cheb_dist = max(abs(u.x - tx), abs(u.y - ty))

    if cheb_dist > ut.reach_cells:
        _move_toward(u, tx, ty, ut.speed_cells_per_step, g)
        u.action = "move"
        return "move"

    # Act on target neighborhood
    reach = ut.reach_cells
    r0, r1 = max(0, ty - reach), min(g.shape[0], ty + reach + 1)
    c0, c1 = max(0, tx - reach), min(g.shape[1], tx + reach + 1)

    if scenario == "optimised":
        # Prefer protective firebreak/wet_line ahead of the front + direct attack on head
        acted = False
        if u.type in ("dozer", "ground_crew"):
            for rr in range(r0, r1):
                for cc in range(c0, c1):
                    if g.state[rr, cc] == CellState.UNBURNT and g.burnable[rr, cc]:
                        g.state[rr, cc] = CellState.SUPPRESSED
                        acted = True
                        if u.type == "dozer":
                            continue
                        break
                if acted and u.type == "ground_crew":
                    break
            if acted:
                u.capacity_left -= 1
                u.resources_used += ut.action_cost
                u.cooldown_left = ut.cooldown_steps
                u.action = "firebreak"
                return "firebreak"
        else:
            for rr in range(r0, r1):
                for cc in range(c0, c1):
                    if g.state[rr, cc] == CellState.BURNING:
                        g.state[rr, cc] = CellState.SUPPRESSED if u.type == "air_tanker" else CellState.BURNT
                        g.burn_steps_left[rr, cc] = 0
                        acted = True
                    elif g.state[rr, cc] == CellState.UNBURNT and g.burnable[rr, cc]:
                        g.wetness[rr, cc] = 1.0
                        acted = True
            if acted:
                u.capacity_left -= 1
                u.resources_used += ut.action_cost
                u.cooldown_left = ut.cooldown_steps
                kind = "direct_attack" if u.type == "air_tanker" else "wet_line"
                u.action = kind
                return kind
    else:
        # baseline_greedy: direct attack or wet_line/firebreak on nearest cell
        acted = False
        for rr in range(r0, r1):
            for cc in range(c0, c1):
                if g.state[rr, cc] == CellState.BURNING:
                    g.state[rr, cc] = CellState.BURNT
                    g.burn_steps_left[rr, cc] = 0
                    acted = True
                    break
            if acted:
                break
        if acted:
            u.capacity_left -= 1
            u.resources_used += ut.action_cost
            u.cooldown_left = ut.cooldown_steps
            u.action = "direct_attack"
            return "direct_attack"
        if g.state[ty, tx] == CellState.UNBURNT and g.burnable[ty, tx]:
            if u.type in ("dozer", "ground_crew"):
                g.state[ty, tx] = CellState.SUPPRESSED
                kind = "firebreak"
            else:
                g.wetness[ty, tx] = 1.0
                kind = "wet_line"
            u.capacity_left -= 1
            u.resources_used += ut.action_cost
            u.cooldown_left = ut.cooldown_steps
            u.action = kind
            return kind

    _move_toward(u, tx, ty, ut.speed_cells_per_step, g)
    u.action = "move"
    return "move"


def _compute_step_risk(g: GridState, w: Weather) -> np.ndarray:
    """Simple dynamic risk field (0..1) combining static ignition_prob and proximity to fire."""
    base = g.ignition_prob.copy()
    burning = g.state == CellState.BURNING
    if not burning.any():
        return np.clip(base * (g.state == CellState.UNBURNT), 0.0, 1.0).astype(np.float32)

    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]].astype(np.float32)
    by, bx = np.argwhere(burning).mean(axis=0)
    to = np.radians(w.wind_to_deg)
    wx, wy = float(np.sin(to)), float(-np.cos(to))
    dx = xx - float(bx)
    dy = yy - float(by)
    dist = np.hypot(dx, dy) + 1e-4
    align = (dx * wx + dy * wy) / dist
    plume = np.exp(-0.11 * dist) * np.clip(0.55 + 0.55 * align * min(w.wind_speed_ms / 6.0, 1.6), 0.15, 1.45)
    risk = np.clip(0.42 * base + 0.85 * plume, 0.0, 1.0)
    risk[~g.burnable] = 0.0
    risk[g.state == CellState.BURNT] = 0.0
    risk[g.state == CellState.SUPPRESSED] *= 0.25
    return risk.astype(np.float32)


def simulate_replay(
    scenario: str = "optimised",
    seed: int = 0,
    overrides: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Generate a contract-compliant replay JSON dict honoring overrides."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Expected one of {SCENARIOS}.")

    ov = normalize_overrides(overrides)
    n_steps = ov["n_steps"]

    # Deterministic base world — identical across scenarios for the same seed!
    grid = make_grid(seed=seed)
    g = ignite(grid, cells=ov["ignitions"], seed=seed, burn_steps=3)
    weather = make_weather(
        n_steps=n_steps,
        seed=seed,
        wind_speed_ms=ov["wind_speed_ms"],
        wind_dir_deg=ov["wind_dir_deg"],
        temp_c=ov["temp_c"],
        rh_pct=ov["rh_pct"],
        shift_at_step=ov["shift_at_step"],
        shift_dir_deg=ov["shift_dir_deg"],
        shift_speed_ms=ov["shift_speed_ms"],
    )
    if ov["rain_mm"] > 0:
        weather = [w.with_overrides(rain_mm=ov["rain_mm"]) for w in weather]

    # Separate RNG for fire spread so unit actions don't shift weather/initial draws
    spread_rng = np.random.default_rng(seed * 10_007 + 31)
    units = [] if scenario == "no_intervention" else make_units(g, counts=ov["unit_counts"], seed=seed)

    high_risk_mask = (grid.ignition_prob >= 0.55) & grid.burnable
    frames: list[Frame] = []
    weather_meta: list[dict[str, Any]] = []
    containment_step: int | None = None
    first_extinguished = False

    for i, w in enumerate(weather):
        burning_cells = np.argwhere(g.state == CellState.BURNING)
        unit_dicts: list[dict[str, Any]] = []
        for idx, u in enumerate(units):
            act = _apply_unit_action(u, scenario, burning_cells, g, w, idx, len(units))
            unit_dicts.append({"id": u.id, "type": u.type, "x": int(u.x), "y": int(u.y), "action": act})

        risk = _compute_step_risk(g, w) if (i % 3 == 0 or i == 0 or i == n_steps - 1) else None
        frames.append(Frame(t=w.t_min, state=g.state.copy(), units=unit_dicts, risk=risk))
        weather_meta.append({
            "t": w.t_min,
            "wind_speed_ms": round(w.wind_speed_ms, 2),
            "wind_dir_deg": round(w.wind_dir_deg, 1),
            "temp_c": round(w.temp_c, 1),
            "rh_pct": round(w.rh_pct, 1),
            "rain_mm": round(w.rain_mm, 2),
        })

        _toy_spread_step(g, w, spread_rng)
        if not (g.state == CellState.BURNING).any() and not first_extinguished:
            containment_step = i + 1
            first_extinguished = True

    burned_cells = int(np.isin(g.state, [CellState.BURNING, CellState.BURNT]).sum())
    saved_high_risk = int((high_risk_mask & (g.state == CellState.UNBURNT)).sum())
    total_resources = float(sum(u.resources_used for u in units))
    total_travel_km = float(sum(u.travel_m for u in units) / 1000.0)
    containment_time_min = float((containment_step if containment_step is not None else n_steps) * DT_MIN)

    if run_id is None:
        h = _short_override_hash(ov)
        run_id = f"sim_{scenario}_s{seed}_{h}"

    metrics = {
        "burned_area_ha": round(burned_cells * CELL_HA, 1),
        "containment_time_min": round(containment_time_min, 1),
        "resources_used": round(total_resources, 1),
        "total_travel_km": round(total_travel_km, 2),
        "cells_saved_high_risk": float(saved_high_risk),
    }

    res = RunResult(
        run_id=run_id,
        scenario=scenario,
        seed=seed,
        frames=frames,
        metrics=metrics,
        meta={
            "fake": True,
            "backend": "api_testworld_fallback",
            "wind_shift_step": ov["shift_at_step"],
            "wind_shift_dir_deg": ov["shift_dir_deg"],
            "wind_shift_speed_ms": ov["shift_speed_ms"],
            "overrides": ov,
            "weather": weather_meta,
        },
    )
    return replay_to_json({"source": "testworld"}, grid, res)


def make_synthetic_results(n_seeds: int = 30) -> dict[str, Any]:
    """Deterministic preview Monte Carlo + wind-shift summary until eval/ lands."""
    rng = np.random.default_rng(2026)

    def _ci(values: list[float]) -> dict[str, float]:
        arr = np.asarray(values, dtype=float)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        half = 1.96 * std / np.sqrt(max(len(arr), 1))
        return {
            "mean": round(mean, 2),
            "std": round(std, 2),
            "ci95_half": round(half, 2),
            "ci95_low": round(max(0.0, mean - half), 2),
            "ci95_high": round(mean + half, 2),
            "n": len(arr),
        }

    # Realistic relative spread matching mission expectations (optimised < baseline < no_intervention)
    specs = {
        "no_intervention": {
            "burned_area_ha": (412.0, 58.0),
            "containment_time_min": (720.0, 0.0),
            "resources_used": (0.0, 0.0),
            "total_travel_km": (0.0, 0.0),
            "cells_saved_high_risk": (145.0, 28.0),
        },
        "baseline_greedy": {
            "burned_area_ha": (238.0, 42.0),
            "containment_time_min": (560.0, 72.0),
            "resources_used": (54.0, 9.0),
            "total_travel_km": (36.4, 6.2),
            "cells_saved_high_risk": (278.0, 34.0),
        },
        "optimised": {
            "burned_area_ha": (149.0, 31.0),
            "containment_time_min": (415.0, 58.0),
            "resources_used": (43.0, 7.5),
            "total_travel_km": (28.1, 4.9),
            "cells_saved_high_risk": (364.0, 29.0),
        },
    }
    scenarios: dict[str, dict[str, Any]] = {}
    for sc in SCENARIOS:
        scenarios[sc] = {}
        for key in METRIC_KEYS:
            mu, sd = specs[sc][key]
            vals = np.clip(rng.normal(mu, sd, n_seeds), 0.0, None).tolist()
            scenarios[sc][key] = _ci(vals)

    wind_shift = {
        "description": "Abrupt 135° wind shift at step 36 (360 min) during active spread",
        "shift_step": 36,
        "shift_min": 360,
        "baseline_greedy": {
            "burned_area_ha": _ci(np.clip(rng.normal(318.0, 49.0, n_seeds), 0.0, None).tolist()),
            "containment_time_min": _ci(np.clip(rng.normal(645.0, 64.0, n_seeds), 0.0, None).tolist()),
            "resources_used": _ci(np.clip(rng.normal(63.0, 10.0, n_seeds), 0.0, None).tolist()),
            "total_travel_km": _ci(np.clip(rng.normal(44.2, 7.1, n_seeds), 0.0, None).tolist()),
            "cells_saved_high_risk": _ci(np.clip(rng.normal(224.0, 31.0, n_seeds), 0.0, None).tolist()),
        },
        "optimised": {
            "burned_area_ha": _ci(np.clip(rng.normal(182.0, 35.0, n_seeds), 0.0, None).tolist()),
            "containment_time_min": _ci(np.clip(rng.normal(470.0, 56.0, n_seeds), 0.0, None).tolist()),
            "resources_used": _ci(np.clip(rng.normal(48.0, 8.0, n_seeds), 0.0, None).tolist()),
            "total_travel_km": _ci(np.clip(rng.normal(32.8, 5.4, n_seeds), 0.0, None).tolist()),
            "cells_saved_high_risk": _ci(np.clip(rng.normal(338.0, 27.0, n_seeds), 0.0, None).tolist()),
        },
    }

    return {
        "fake": True,
        "source": "api_preview_fallback",
        "note": "Preview Monte Carlo summary (replace by generating runs/eval_summary.json from fireline.eval).",
        "n_seeds": n_seeds,
        "metric_keys": list(METRIC_KEYS),
        "scenarios": scenarios,
        "wind_shift": wind_shift,
    }
