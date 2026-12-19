"""Compact situation summary JSON for the copilot (Adaption) and the UI. Numbers only from our
grid/sim/optimiser, never invented."""
from __future__ import annotations

from typing import Any

import numpy as np

from fireline.contracts import CELL_HA, DT_MIN, Action, CellState, GridState, Unit, UnitType, Weather

COMPASS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def compass(deg: float) -> str:
    return COMPASS[int(((deg % 360) + 22.5) // 45) % 8]


def zone_name(x: int, y: int, n: int = 64) -> str:
    """Coarse 4x4 zone label like 'C3' (column letter A-D west->east, row 1-4 north->south)."""
    return f"{'ABCD'[min(3, x * 4 // n)]}{min(3, y * 4 // n) + 1}"


def situation_summary(t: int, grid: GridState, weather: Weather, units: list[Unit],
                      unit_types: dict[str, UnitType], plan: list[Action] | None = None,
                      prev_burned_ha: float | None = None,
                      p_arrive: np.ndarray | None = None) -> dict[str, Any]:
    burning = grid.state == CellState.BURNING
    burned = np.isin(grid.state, [CellState.BURNING, CellState.BURNT])
    ha = float(burned.sum() * CELL_HA)
    risk = (p_arrive if p_arrive is not None else grid.ignition_prob) * grid.value
    risk = np.where((grid.state == CellState.UNBURNT) & grid.burnable, risk, 0)
    zones: dict[str, float] = {}
    ys, xs = np.nonzero(risk > 0)
    for x, y in zip(xs, ys):
        z = zone_name(int(x), int(y), grid.shape[0])
        zones[z] = zones.get(z, 0.0) + float(risk[y, x])
    top = sorted(zones.items(), key=lambda kv: -kv[1])[:5]
    cy, cx = (np.argwhere(burning).mean(0) if burning.any() else (None, None))
    return {
        "t_min": t * DT_MIN,
        "fire": {"burned_ha": round(ha, 1), "burning_cells": int(burning.sum()),
                 "growth_ha_per_10min": None if prev_burned_ha is None else round(ha - prev_burned_ha, 1),
                 "centroid_xy": None if cx is None else [round(float(cx), 1), round(float(cy), 1)],
                 "zone": None if cx is None else zone_name(int(cx), int(cy), grid.shape[0])},
        "wind": {"speed_ms": round(weather.wind_speed_ms, 1), "from_deg": round(weather.wind_dir_deg),
                 "from": compass(weather.wind_dir_deg), "toward": compass(weather.wind_to_deg)},
        "weather": {"temp_c": round(weather.temp_c, 1), "rh_pct": round(weather.rh_pct), "rain_mm": weather.rain_mm},
        "top_risk_zones": [{"zone": z, "score": round(s, 2)} for z, s in top],
        "units": [{"id": u.id, "type": u.type, "x": u.x, "y": u.y, "status": u.action.value,
                   "capacity_left": u.capacity_left, "cooldown_steps": u.cooldown_left,
                   "travel_km": round(u.travel_m / 1000, 2)} for u in units],
        "assignments": [{"unit": a.unit_id, "action": a.kind.value, "target_xy": list(a.target),
                         "zone": zone_name(a.target[0], a.target[1], grid.shape[0]),
                         "priority": round(a.priority, 2), "reason": a.reason} for a in (plan or [])],
    }
