"""Vectorised Alexandridis-style cellular-automaton fire spread (OWNER: physics).

Contract: fireline.contracts.SimAPI.

    from fireline.sim.engine import step, run
    states = run(grid, weather_series, n_steps=144, seed=0)      # len 145
    g2 = step(grid, weather, np.random.default_rng(0))

Model (see fireline/config/physics.yaml for every constant)::

    p_burn = p_h * (1 + p_veg) * (1 + p_den) * p_w * p_s * f_moist
    p_w    = exp(c1*V) * exp(c2*V*(cos(theta) - 1))     theta = wind(TO) vs i->j
    p_s    = exp(a * slope_angle_ij)                    slope_angle in degrees
    f_moist= (1 - min(fuel_moisture + wetness + rain, 1)) ** moist_exp

Eight neighbours, no Python loop over cells: every neighbour is an array shift, and the
probability that *any* burning neighbour ignites a cell is 1 - prod(1 - p_k).

Order inside one step:
  1. wetness bookkeeping (rain wets, wetness decays)
  2. contact spread from the cells that were BURNING at the start of the step
  3. optional downwind spotting (off by default, strong wind only)
  4. burn clocks: pre-existing burning cells lose one step, exhausted ones -> BURNT,
     newly ignited cells -> BURNING with their fuel class's burn duration
Cells that are BURNT, SUPPRESSED (firebreak) or not burnable never ignite. A cell with
fuel_moisture = 1 (or wetness = 1, e.g. after wet_line) has f_moist = 0 -> no spread.

Run the smoke check with:  python -m fireline.sim.engine
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from fireline.contracts import (
    NEIGHBOUR_BEARING_DEG, NEIGHBOURS, NEIGHBOUR_DIST_M, CellState, FuelClass,
    GridState, StepHook, Weather, WeatherSeries,
)

__all__ = [
    "DEFAULT_PARAMS", "PARAMS_PATH", "load_params", "resolve_params", "step", "run",
]

PARAMS_PATH = Path(__file__).resolve().parents[1] / "config" / "physics.yaml"

# Must mirror fireline/config/physics.yaml (test_physics_yaml_matches_defaults locks this).
DEFAULT_PARAMS: dict[str, float] = {
    "p_h": 0.028,
    "c1": 0.62,
    "c2": 0.85,
    "a": 0.06,
    "moist_exp": 1.5,
    "p_den_scale": 0.6,
    "slope_max_deg": 45.0,
    "rain_full_mm": 4.0,
    "wetness_decay": 0.85,
    "ignition_prob_weight": 0.0,
    "p_veg_NONE": 0.0,
    "p_veg_GRASS": 0.70,
    "p_veg_SHRUB": 0.40,
    "p_veg_TREE": 0.05,
    "p_veg_CROP": 0.30,
    "p_veg_WETLAND": 0.15,
    "burn_steps_NONE": 0.0,
    "burn_steps_GRASS": 8.0,
    "burn_steps_SHRUB": 8.0,
    "burn_steps_TREE": 10.0,
    "burn_steps_CROP": 6.0,
    "burn_steps_WETLAND": 4.0,
    "spotting_enabled": 0.0,
    "spotting_min_wind_ms": 8.0,
    "spotting_max_cells": 3.0,
    "spotting_p_per_step": 0.02,
}

# Keys calibrate.py is allowed to fit.
CALIBRATION_KEYS = ("p_h", "c1", "c2", "a")

_FUEL_INDEX_MAX = 256


# ------------------------------------------------------------------ params
def _flatten(cfg: Mapping[str, Any], out: dict[str, float], prefix: str = "") -> None:
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping):
            _flatten(v, out, f"{key}_")
        elif isinstance(v, bool):
            out[key] = 1.0 if v else 0.0
        elif isinstance(v, (int, float)):
            out[key] = float(v)
        else:  # strings etc. are documentation, not parameters
            continue


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read the flat/nested yaml we ship. Uses PyYAML when available, else a tiny parser
    for the subset this file uses (2 levels, `key: value`, `#` comments)."""
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # noqa: PLC0415  (optional dependency, never required offline)

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except Exception:
        pass
    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, sep, val = line.strip().partition(":")
        if not sep:
            continue
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        val = val.strip()
        if val == "":
            child: dict[str, Any] = {}
            parent[key.strip()] = child
            stack.append((indent, child))
            continue
        low = val.lower()
        if low in ("true", "false"):
            parent[key.strip()] = low == "true"
            continue
        try:
            parent[key.strip()] = float(val)
        except ValueError:
            parent[key.strip()] = val.strip("'\"")
    return root


def load_params(path: Path | str | None = None) -> dict[str, float]:
    """Defaults <- fireline/config/physics.yaml. Unknown yaml keys are ignored."""
    params = dict(DEFAULT_PARAMS)
    p = Path(path) if path is not None else PARAMS_PATH
    if not p.exists():
        return params
    cfg = _read_yaml(p)
    body = cfg.get("params", cfg)
    if not isinstance(body, Mapping):
        return params
    flat: dict[str, float] = {}
    _flatten(body, flat)
    for k, v in flat.items():
        if k in params:
            params[k] = float(v)
    return params


_PARAM_CACHE: dict[str, float] | None = None


def _defaults() -> dict[str, float]:
    global _PARAM_CACHE
    if _PARAM_CACHE is None:
        _PARAM_CACHE = load_params()
    return _PARAM_CACHE


def resolve_params(overrides: Mapping[str, float] | None = None) -> dict[str, float]:
    """Base parameters with `overrides` applied. Unknown keys raise (typo protection)."""
    p = dict(_defaults())
    if overrides:
        unknown = [k for k in overrides if k not in p]
        if unknown:
            raise KeyError(f"unknown physics parameter(s): {unknown}; known: {sorted(p)}")
        for k, v in overrides.items():
            p[k] = float(v)
    return p


def reload_params() -> dict[str, float]:
    """Drop the yaml cache (calibration writes physics.yaml, then calls this)."""
    global _PARAM_CACHE
    _PARAM_CACHE = None
    return _defaults()


def _lut(params: Mapping[str, float], prefix: str, dtype: Any) -> np.ndarray:
    """Lookup table indexed by canonical FuelClass value."""
    lut = np.zeros(_FUEL_INDEX_MAX, dtype=dtype)
    for fc in FuelClass:
        lut[int(fc)] = params[f"{prefix}_{fc.name}"]
    return lut


# ------------------------------------------------------------------ array helpers
def _shift(a: np.ndarray, dr: int, dc: int, fill: Any) -> np.ndarray:
    """out[i, j] = a[i + dr, j + dc], `fill` outside the grid (no wrap-around).

    Slice-copy into a filled buffer (~5x faster than np.pad for these tiny arrays).
    """
    n0, n1 = a.shape
    out = np.empty_like(a)
    out.fill(fill)
    r0, r1 = (0, n0 - dr) if dr >= 0 else (-dr, n0)
    c0, c1 = (0, n1 - dc) if dc >= 0 else (-dc, n1)
    out[r0:r1, c0:c1] = a[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    return out


def _wind_factors(wind_speed_ms: float, wind_to_deg: float, params: Mapping[str, float],
                  ) -> tuple[float, np.ndarray]:
    """(global speed-up, per-neighbour directional factor) for the 8 bearings."""
    v = max(float(wind_speed_ms), 0.0)
    c1, c2 = params["c1"], params["c2"]
    speed = math.exp(c1 * v)
    # NEIGHBOUR_BEARING_DEG[k] is the bearing of the source neighbour as seen FROM the
    # target cell; the fire travels the opposite way (source -> target), hence +180.
    direction = np.array([
        math.exp(c2 * v * (math.cos(math.radians(b + 180.0 - wind_to_deg)) - 1.0))
        for b in NEIGHBOUR_BEARING_DEG
    ], dtype=np.float32)
    return speed, direction


def _susceptibility(g: GridState, params: Mapping[str, float]) -> np.ndarray:
    """p_h * (1+p_veg) * (1+p_den) * f_moist, per target cell (float32)."""
    fc = g.fuel_class.astype(np.intp)
    p_veg = _lut(params, "p_veg", np.float32)[fc]
    p_den = np.float32(params["p_den_scale"]) * g.fuel_density.astype(np.float32)
    moist = np.clip(
        g.fuel_moisture.astype(np.float32) + g.wetness.astype(np.float32), 0.0, 1.0
    )
    f_moist = np.power(np.clip(1.0 - moist, 0.0, 1.0), np.float32(params["moist_exp"]))
    susc = np.float32(params["p_h"]) * (1.0 + p_veg) * (1.0 + p_den) * f_moist
    w = params["ignition_prob_weight"]
    if w > 0.0:
        susc = susc * (1.0 + np.float32(w) * (2.0 * g.ignition_prob.astype(np.float32) - 1.0))
    return np.clip(susc, 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------ spread
def _contact_spread(g: GridState, weather: Weather, params: Mapping[str, float],
                    burning: np.ndarray, target: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
    """Cells ignited this step by a burning 8-neighbour. Shape (N, N) bool."""
    elev = g.elevation_m.astype(np.float32)
    susc = _susceptibility(g, params)
    speed, direction = _wind_factors(weather.wind_speed_ms, weather.wind_to_deg, params)
    a = np.float32(params["a"])
    slope_cap = np.float32(params["slope_max_deg"])
    keep = np.ones(g.shape, dtype=np.float32)  # prod_k (1 - p_k)
    for k, (dr, dc) in enumerate(NEIGHBOURS):
        src = _shift(burning, dr, dc, False)
        if not src.any():
            continue
        dz = elev - _shift(elev, dr, dc, np.float32(0.0))
        slope = np.degrees(np.arctan(dz / np.float32(NEIGHBOUR_DIST_M[k])))
        np.clip(slope, -slope_cap, slope_cap, out=slope)
        p = susc * np.float32(speed * float(direction[k])) * np.exp(a * slope)
        np.clip(p, 0.0, 1.0, out=p)
        keep *= 1.0 - np.where(src, p, np.float32(0.0))
    prob = 1.0 - keep
    prob[~target] = 0.0
    return rng.random(g.shape) < prob


def _spotting(g: GridState, weather: Weather, params: Mapping[str, float],
              burning: np.ndarray, allowed: np.ndarray,
              rng: np.random.Generator) -> np.ndarray:
    """Short-range ember spotting: burning cells throw embers downwind 1..max_cells."""
    out = np.zeros(g.shape, dtype=bool)
    ys, xs = np.nonzero(burning)
    if ys.size == 0:
        return out
    v = float(weather.wind_speed_ms)
    if v < params["spotting_min_wind_ms"]:
        return out
    n = g.shape[0]
    to = math.radians(weather.wind_to_deg)
    ux, uy = math.sin(to), -math.cos(to)          # x = east, y = south (row)
    max_cells = max(int(params["spotting_max_cells"]), 1)
    dist = rng.integers(1, max_cells + 1, ys.size)
    lateral = rng.normal(0.0, 0.6, ys.size)
    tx = np.rint(xs + dist * ux - lateral * uy).astype(np.int64)
    ty = np.rint(ys + dist * uy + lateral * ux).astype(np.int64)
    inside = (tx >= 0) & (tx < n) & (ty >= 0) & (ty < n)
    hit = inside & (rng.random(ys.size) < params["spotting_p_per_step"])
    if hit.any():
        out[ty[hit], tx[hit]] = True
    out &= allowed
    return out


def step(grid: GridState, weather: Weather, rng: np.random.Generator,
         params: dict[str, float] | None = None) -> GridState:
    """Advance the fire by one 10-min step. Returns a new GridState; `grid` is untouched."""
    p = resolve_params(params)
    g = grid.copy()
    state = g.state
    burnable = g.burnable

    # 1. wetness: decay last step's wetting, then add this step's rain
    rain_full = max(p["rain_full_mm"], 1e-6)
    rain_wet = float(min(max(weather.rain_mm, 0.0) / rain_full, 1.0))
    g.wetness = np.clip(
        g.wetness.astype(np.float32) * np.float32(p["wetness_decay"]) + np.float32(rain_wet),
        0.0, 1.0,
    ).astype(np.float32)

    burning = state == CellState.BURNING
    target = (state == CellState.UNBURNT) & burnable

    # Cells lit from outside (a hook, a unit, a test) have no clock yet: give them one.
    burn_steps_lut = _lut(p, "burn_steps", np.int16)
    fc = g.fuel_class.astype(np.intp)
    bsl = g.burn_steps_left
    fresh = burning & (bsl <= 0)
    if fresh.any():
        bsl[fresh] = burn_steps_lut[fc[fresh]]

    # 2./3. spread
    new = np.zeros(g.shape, dtype=bool)
    if burning.any() and target.any():
        new = _contact_spread(g, weather, p, burning, target, rng)
        if p["spotting_enabled"] >= 0.5:
            spot_allowed = target & ~new
            if spot_allowed.any():
                new |= _spotting(g, weather, p, burning, spot_allowed, rng)

    # 4. burn clocks
    bsl[burning] -= 1
    state[burning & (bsl <= 0)] = CellState.BURNT
    if new.any():
        state[new] = CellState.BURNING
        bsl[new] = burn_steps_lut[fc[new]]
    return g


def run(grid: GridState, weather_series: WeatherSeries, n_steps: int, seed: int,
        hooks: StepHook | Sequence[StepHook] | None = None,
        params: dict[str, float] | None = None) -> list[np.ndarray]:
    """Run n_steps of the sim; returns the state array after each step, len n_steps + 1.

    `hooks` run BEFORE spread each step (units, firebreaks, ...) and receive the 0-based step
    index `t`; they may mutate the grid or return a new one (returning None is tolerated).
    A weather series shorter than n_steps repeats its last entry.
    """
    weather = list(weather_series)
    if not weather:
        raise ValueError("weather_series is empty")
    if n_steps < 0:
        raise ValueError("n_steps must be >= 0")
    if hooks is None:
        hook_list: list[StepHook] = []
    elif callable(hooks):
        hook_list = [hooks]
    else:
        hook_list = list(hooks)

    rng = np.random.default_rng(seed)
    g = grid
    states = [np.array(g.state, dtype=np.int8, copy=True)]
    last = len(weather) - 1
    for t in range(n_steps):
        w = weather[t if t <= last else last]
        for h in hook_list:
            out = h(t, g, w)
            g = g if out is None else out      # tolerate in-place hooks that forget to return
        g = step(g, w, rng, params)
        states.append(np.array(g.state, dtype=np.int8, copy=True))
    return states


# ------------------------------------------------------------------ smoke run
def _burned(g: GridState) -> int:
    return int(np.isin(g.state, (CellState.BURNING, CellState.BURNT)).sum())


def main() -> None:
    from fireline import testworld as tw

    grid = tw.make_grid(0, "flat")
    grid.state[32, 32] = CellState.BURNING
    grid.burn_steps_left[32, 32] = 3
    weather = tw.make_weather(300, seed=0, wind_speed_ms=0.0, wind_dir_deg=270.0)
    t0 = time.perf_counter()
    states = run(grid, weather, 300, seed=0)
    dt = time.perf_counter() - t0
    final = grid.copy()
    final.state = states[-1]
    burned = _burned(final)
    print(f"flat/no-wind 300 steps: {dt * 1000:.0f} ms, burned {burned} cells "
          f"({burned * 1.0:.0f} ha), frames {len(states)}")
    grid2 = tw.make_grid(0, "flat")
    grid2.state[32, 32] = CellState.BURNING
    grid2.burn_steps_left[32, 32] = 3
    w2 = tw.make_weather(300, seed=0, wind_speed_ms=12.0, wind_dir_deg=270.0)
    states2 = run(grid2, w2, 300, seed=0)
    ys, xs = np.nonzero(np.isin(states2[-1], (1, 2)))
    print(f"flat/12 m/s from west: burned {len(ys)} cells, "
          f"x {xs.min()}-{xs.max()}, y {ys.min()}-{ys.max()} (elongated east: {xs.max() - 32 > 32 - xs.min()})")


if __name__ == "__main__":
    main()
