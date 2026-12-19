"""Stand-in for fireline.sim.engine (same SimAPI signatures) so agents/eval can be built and
tested before the physics worker lands. `get_sim()` returns the real engine when it exists.
Alexandridis-style, vectorised with array shifts; NOT calibrated."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from fireline.contracts import (
    CELL_M, NEIGHBOUR_BEARING_DEG, NEIGHBOUR_DIST_M, NEIGHBOURS, CellState, GridState, StepHook,
    Weather, WeatherSeries,
)

DEFAULT_PARAMS = {"p_h": 0.20, "c1": 0.045, "c2": 0.131, "a": 0.078, "burn_steps": 3.0,
                  "moist_k": 4.0}


def _shift(a: np.ndarray, dr: int, dc: int, fill=0) -> np.ndarray:
    """out[r, c] = a[r - dr, c - dc] (value of the neighbour that sits at offset -(dr,dc))."""
    out = np.full_like(a, fill)
    n0, n1 = a.shape
    rs = slice(max(dr, 0), n0 + min(dr, 0)); rd = slice(max(-dr, 0), n0 + min(-dr, 0))
    cs = slice(max(dc, 0), n1 + min(dc, 0)); cd = slice(max(-dc, 0), n1 + min(-dc, 0))
    out[rs, cs] = a[rd, cd]
    return out


def step(grid: GridState, weather: Weather, rng: np.random.Generator,
         params: dict[str, float] | None = None) -> GridState:
    p = {**DEFAULT_PARAMS, **(params or {})}
    g = grid
    burning = g.state == CellState.BURNING
    target_ok = (g.state == CellState.UNBURNT) & g.burnable
    moist = np.clip(g.fuel_moisture + g.wetness, 0, 1)
    f_moist = np.exp(-p["moist_k"] * moist) * (1.0 if weather.rain_mm <= 0 else np.exp(-weather.rain_mm))
    base = p["p_h"] * (1 + (g.fuel_density - 0.5)) * f_moist
    to = np.radians(weather.wind_to_deg)
    v = weather.wind_speed_ms
    no_burn = np.ones(g.shape, dtype=np.float64)
    for (dr, dc), brg, dist in zip(NEIGHBOURS, NEIGHBOUR_BEARING_DEG, NEIGHBOUR_DIST_M):
        # source i at (r - dr, c - dc) spreads to target j at (r, c) in direction `brg`
        src = _shift(burning, dr, dc, False)
        if not src.any():
            continue
        theta = np.radians(brg) - to
        p_w = np.exp(p["c1"] * v) * np.exp(p["c2"] * v * (np.cos(theta) - 1))
        dz = g.elevation_m - _shift(g.elevation_m, dr, dc, 0.0)
        p_s = np.exp(p["a"] * np.degrees(np.arctan(dz / dist)))
        pb = np.clip(base * p_w * p_s * (CELL_M / dist) ** 0.5, 0, 1)
        no_burn *= np.where(src, 1 - pb, 1.0)
    ignite = target_ok & (rng.random(g.shape) < (1 - no_burn))
    g.burn_steps_left[burning] -= 1
    g.state[burning & (g.burn_steps_left <= 0)] = CellState.BURNT
    g.state[ignite] = CellState.BURNING
    g.burn_steps_left[ignite] = int(p["burn_steps"])
    return g


def run(grid: GridState, weather_series: WeatherSeries, n_steps: int, seed: int,
        hooks: StepHook | Sequence[StepHook] | None = None,
        params: dict[str, float] | None = None) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    hs = [] if hooks is None else ([hooks] if callable(hooks) else list(hooks))
    states = [grid.state.copy()]
    for t in range(n_steps):
        w = weather_series[min(t, len(weather_series) - 1)]
        for h in hs:
            grid = h(t, grid, w)
        grid = step(grid, w, rng, params)
        states.append(grid.state.copy())
    return states


def get_sim():
    """(step, run) from fireline.sim.engine if present, else this fallback."""
    try:
        from fireline.sim import engine  # type: ignore
        return engine.step, engine.run, "fireline.sim.engine"
    except Exception:  # noqa: BLE001
        return step, run, "fireline.eval.simfallback"
