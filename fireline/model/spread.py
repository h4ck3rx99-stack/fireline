"""Monte Carlo burn-probability maps.

Uses ``fireline.sim.engine.run`` when available; until the physics agent's sim
lands, a small self-contained Alexandridis-style CA keeps the pipeline runnable.
The fallback is explicit in the returned metadata / logs so it is never mistaken
for the validated physics model.
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

import numpy as np

from fireline.contracts import (
    CELL_M, DT_MIN, NEIGHBOUR_BEARING_DEG, NEIGHBOUR_DIST_M, NEIGHBOURS,
    CellState, GridState, Weather,
)

RunFn = Callable[..., list[np.ndarray]]

DEFAULT_PARAMS: dict[str, float] = dict(
    p_h=0.045, p_veg=0.4, p_den=0.5, c1=0.06, c2=-0.25,
    slope_a=0.9, moist_b=3.0, rain_c=0.5, burn_steps=3,
)


def load_run_fn() -> tuple[RunFn, str]:
    """Prefer the real sim; fall back to the local CA stand-in."""
    try:
        from fireline.sim.engine import run as real_run  # type: ignore

        if callable(real_run):
            return real_run, "fireline.sim.engine"
    except Exception:
        pass
    return fallback_run, "model.fallback_ca"


def _extend_weather(weather_series: Sequence[Weather], n: int) -> list[Weather]:
    out = list(weather_series)
    if not out:
        out = [Weather(0.0, 270.0, 22.0, 35.0, 0.0, 0)]
    while len(out) < n:
        out.append(out[-1])
    return out[:n]


def fallback_run(
    grid: GridState, weather_series: Sequence[Weather], n_steps: int, seed: int,
    hooks: Any = None, params: dict[str, float] | None = None,
) -> list[np.ndarray]:
    """Small deterministic Alexandridis-style CA (stand-in, NOT the validated sim)."""
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)
    rng = np.random.default_rng(seed)
    g = grid.copy()
    wseq = _extend_weather(weather_series, n_steps)
    states = [g.state.copy()]

    for t in range(n_steps):
        w = wseq[t]
        burning = g.state == CellState.BURNING
        new_mask = np.zeros(g.shape, dtype=bool)
        to = np.radians(w.wind_to_deg)
        for (dr, dc), bearing, dist in zip(NEIGHBOURS, NEIGHBOUR_BEARING_DEG, NEIGHBOUR_DIST_M):
            src = np.roll(np.roll(burning, dr, 0), dc, 1)  # source at target = neighbour burns
            theta = to - np.radians(bearing)
            p_w = np.exp(p["c1"] * w.wind_speed_ms) * np.exp(p["c2"] * w.wind_speed_ms * (np.cos(theta) - 1.0))
            src_elev = np.roll(np.roll(g.elevation_m.astype(np.float64), dr, 0), dc, 1)
            slope = np.arctan2(src_elev - g.elevation_m.astype(np.float64), dist)
            p_s = np.exp(p["slope_a"] * slope)
            f_moist = np.exp(-p["moist_b"] * g.fuel_moisture.astype(np.float64)) * max(
                0.0, 1.0 - p["rain_c"] * w.rain_mm)
            p_burn = (p["p_h"] * (1 + p["p_veg"] * g.fuel_class.astype(np.float64) / 3.0)
                      * (1 + p["p_den"] * g.fuel_density.astype(np.float64))
                      * p_w * p_s * f_moist)
            p_burn[~src] = 0.0
            eligible = (g.state == CellState.UNBURNT) & g.burnable
            p_burn[~eligible] = 0.0
            new_mask |= rng.random(g.shape) < np.clip(p_burn, 0.0, 1.0)

        g.burn_steps_left[burning] -= 1
        done = burning & (g.burn_steps_left <= 0)
        g.state[done] = CellState.BURNT
        g.state[new_mask] = CellState.BURNING
        g.burn_steps_left[new_mask] = int(p["burn_steps"])
        states.append(g.state.copy())
    return states


def _call_run(run_fn: RunFn, g: GridState, wseq: list[Weather], n_steps: int, seed: int,
              params: dict[str, float] | None) -> list[np.ndarray]:
    try:
        return run_fn(g, wseq, n_steps, seed=seed, params=params)
    except TypeError:
        return run_fn(g, wseq, n_steps, seed)


def monte_carlo_burn_prob(
    grid: GridState, weather_series: Sequence[Weather], ignition_prob: np.ndarray, *,
    seed: int = 0, n_seeds: int = 8, n_ignitions: int = 3,
    horizons: Sequence[int] = (6, 18, 36), run_fn: RunFn | None = None,
    params: dict[str, float] | None = None,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Per-cell probability of having burned by each horizon (in sim steps)."""
    if run_fn is None:
        run_fn, source = load_run_fn()
    else:
        source = "injected"
    h = [int(x) for x in horizons]
    n_steps = max(h)
    wseq = _extend_weather(weather_series, n_steps)

    weights = np.clip(np.asarray(ignition_prob, dtype=np.float64), 0, None) * grid.burnable
    if weights.sum() <= 0:
        weights = grid.burnable.astype(np.float64)
    if weights.sum() <= 0:
        weights = np.ones(grid.shape, dtype=np.float64)
    weights = weights / weights.sum()
    flat_w = weights.ravel()
    cells = np.arange(flat_w.size)
    acc = {k: np.zeros(grid.shape, dtype=np.float64) for k in h}

    for s in range(n_seeds):
        rng = np.random.default_rng(seed + s)
        k = min(n_ignitions, int((weights > 0).sum()))
        chosen = rng.choice(cells, size=k, replace=False, p=flat_w)
        g = grid.copy()
        g.state[:] = CellState.UNBURNT
        g.burn_steps_left[:] = 0
        for idx in chosen:
            y, x = divmod(int(idx), grid.shape[1])
            g.state[y, x] = CellState.BURNING
            g.burn_steps_left[y, x] = int((params or DEFAULT_PARAMS).get("burn_steps", 3))
        states = _call_run(run_fn, g, wseq, n_steps, seed + s, params)
        for step in h:
            if step < len(states):
                acc[step] += np.isin(states[step], [CellState.BURNING, CellState.BURNT])

    out = {k: np.clip(v / n_seeds, 0, 1).astype(np.float32) for k, v in acc.items()}
    meta = dict(source=source, n_seeds=n_seeds, n_ignitions=n_ignitions,
                n_steps=n_steps, horizons=h, dt_min=DT_MIN)
    return out, meta


if __name__ == "__main__":  # smoke run (<20 s)
    from fireline.testworld import make_grid, make_weather

    grid = make_grid(0)
    probs, meta = monte_carlo_burn_prob(grid, make_weather(36, 0), grid.ignition_prob,
                                        seed=0, n_seeds=3)
    print(f"spread ok: source={meta['source']} " +
          " ".join(f"{k}steps:mean={v.mean():.3f}" for k, v in probs.items()))
