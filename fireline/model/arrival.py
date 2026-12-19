"""Monte Carlo cell-arrival probabilities from the production fire simulator.

The arrival surfaces are conditional on one ignition per run. By default, the
ignition cell is sampled from ``grid.ignition_prob`` over burnable cells; callers
may instead provide one or more fixed ``(row, col)`` cells.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from fireline.contracts import DT_MIN, GRID_N, CellState, GridState, Weather
from fireline.sim import engine

ARRIVAL_HORIZONS = (6, 18, 36)


@dataclass(frozen=True)
class ArrivalMaps:
    """Arrival probabilities and conditional expected time for every cell."""

    p_burn_1h: np.ndarray
    p_burn_3h: np.ndarray
    p_burn_6h: np.ndarray
    expected_arrival_min: np.ndarray
    expected_arrival_min_capped: np.ndarray
    n_runs: int
    horizon_steps: int


def _normalise_ignitions(
    grid: GridState, ignitions: Sequence[tuple[int, int]] | np.ndarray | None,
) -> np.ndarray | None:
    if ignitions is None:
        return None
    cells = np.asarray(ignitions)
    if cells.dtype == np.bool_ and cells.shape == grid.shape:
        cells = np.argwhere(cells)
    elif cells.ndim == 1 and cells.shape == (2,):
        cells = cells.reshape(1, 2)
    if cells.ndim != 2 or cells.shape[1] != 2 or cells.shape[0] == 0:
        raise ValueError("ignitions must be one (row, col), an array of pairs, or a bool grid mask")
    if not np.issubdtype(cells.dtype, np.integer):
        if not np.isfinite(cells).all() or not np.equal(cells, np.floor(cells)).all():
            raise ValueError("ignition row and column indices must be integers")
    cells = cells.astype(np.int64)
    rows, cols = cells[:, 0], cells[:, 1]
    if ((rows < 0) | (rows >= grid.shape[0]) | (cols < 0) | (cols >= grid.shape[1])).any():
        raise ValueError("ignition cell is outside the grid")
    if not grid.burnable[rows, cols].all():
        raise ValueError("all ignition cells must be burnable")
    return cells


def _sample_ignition(grid: GridState, rng: np.random.Generator) -> tuple[int, int]:
    weights = np.nan_to_num(np.asarray(grid.ignition_prob, dtype=np.float64),
                            nan=0.0, posinf=0.0, neginf=0.0)
    weights = np.clip(weights, 0.0, 1.0) * grid.burnable
    total = float(weights.sum())
    if total <= 0.0:
        weights = grid.burnable.astype(np.float64)
        total = float(weights.sum())
    if total <= 0.0:
        raise ValueError("grid has no burnable cells for ignition sampling")
    idx = int(rng.choice(weights.size, p=weights.ravel() / total))
    return tuple(int(v) for v in np.unravel_index(idx, grid.shape))


def _perturb_weather(
    weather_series: Sequence[Weather], direction_delta: float, speed_factor: float,
) -> list[Weather]:
    return [w.with_overrides(
        wind_dir_deg=(w.wind_dir_deg + direction_delta) % 360.0,
        wind_speed_ms=max(0.0, w.wind_speed_ms * speed_factor),
    ) for w in weather_series]


def arrival_map(
    grid: GridState,
    weather_series: Sequence[Weather],
    n_runs: int = 50,
    horizon_steps: int = 36,
    seed: int = 0,
    ignitions: Sequence[tuple[int, int]] | np.ndarray | None = None,
) -> ArrivalMaps:
    """Estimate burn probability by 1/3/6 hours and arrival time.

    Each run uses ``fireline.sim.engine.run`` with a single run-level wind
    perturbation: direction uniform in +/-10 degrees and speed scaled uniformly
    within +/-15 percent. Explicit ignition cells are all ignited in every run;
    with ``ignitions=None``, one cell is sampled per run from model risk weights.
    Existing burning/burnt state is reset while suppressed cells remain blocked.

    Expected arrival is conditional on a cell being reached and is ``inf`` for
    cells reached in no run. The capped display layer substitutes the simulated
    horizon (minutes) for never-reached cells.
    """
    if grid.shape != (GRID_N, GRID_N):
        raise ValueError(f"arrival_map requires a {GRID_N}x{GRID_N} grid, got {grid.shape}")
    if n_runs <= 0:
        raise ValueError("n_runs must be positive")
    if horizon_steps < ARRIVAL_HORIZONS[-1]:
        raise ValueError("horizon_steps must be at least 36 to cover the 6-hour map")
    if len(weather_series) == 0:
        raise ValueError("weather_series must not be empty")
    grid.validate()
    fixed_ignitions = _normalise_ignitions(grid, ignitions)

    rng = np.random.default_rng(seed)
    horizon_counts = np.zeros((len(ARRIVAL_HORIZONS), *grid.shape), dtype=np.uint32)
    arrival_time_sum = np.zeros(grid.shape, dtype=np.float64)
    arrival_count = np.zeros(grid.shape, dtype=np.uint32)

    for run_idx in range(n_runs):
        direction_delta = float(rng.uniform(-10.0, 10.0))
        speed_factor = float(rng.uniform(0.85, 1.15))
        run_weather = _perturb_weather(weather_series, direction_delta, speed_factor)

        g = grid.copy()
        g.state[:] = np.where(grid.state == CellState.SUPPRESSED,
                              CellState.SUPPRESSED, CellState.UNBURNT)
        g.burn_steps_left[:] = 0
        if fixed_ignitions is None:
            run_ignitions = (_sample_ignition(grid, rng),)
        else:
            run_ignitions = fixed_ignitions
        for row, col in run_ignitions:
            g.state[row, col] = CellState.BURNING

        states = engine.run(g, run_weather, horizon_steps, seed=seed + run_idx)
        first_reach = np.full(grid.shape, -1, dtype=np.int16)
        reached = np.isin(states[0], (CellState.BURNING, CellState.BURNT))
        first_reach[reached] = 0
        for step, state in enumerate(states[1:], start=1):
            reached_now = np.isin(state, (CellState.BURNING, CellState.BURNT))
            first_reach[(first_reach < 0) & reached_now] = step

        for i, horizon in enumerate(ARRIVAL_HORIZONS):
            horizon_counts[i] += np.isin(
                states[horizon], (CellState.BURNING, CellState.BURNT)).astype(np.uint16)
        seen = first_reach >= 0
        arrival_time_sum[seen] += first_reach[seen].astype(np.float64) * DT_MIN
        arrival_count[seen] += 1

    probabilities = np.maximum.accumulate(horizon_counts, axis=0).astype(np.float32) / np.float32(n_runs)
    expected = np.full(grid.shape, np.inf, dtype=np.float32)
    reached_any = arrival_count > 0
    expected[reached_any] = (arrival_time_sum[reached_any] / arrival_count[reached_any]).astype(np.float32)
    cap_min = float(horizon_steps * DT_MIN)
    capped = np.where(np.isfinite(expected), np.minimum(expected, cap_min), cap_min).astype(np.float32)
    return ArrivalMaps(
        p_burn_1h=probabilities[0], p_burn_3h=probabilities[1],
        p_burn_6h=probabilities[2], expected_arrival_min=expected,
        expected_arrival_min_capped=capped, n_runs=n_runs,
        horizon_steps=horizon_steps,
    )


def arrival_layers_json(maps: ArrivalMaps) -> dict[str, list[list[float]]]:
    """Return rounded JSON-safe optional ``grid_static['arrival']`` layers."""
    return {
        "p_burn_1h": np.round(maps.p_burn_1h.astype(np.float64), 3).tolist(),
        "p_burn_3h": np.round(maps.p_burn_3h.astype(np.float64), 3).tolist(),
        "p_burn_6h": np.round(maps.p_burn_6h.astype(np.float64), 3).tolist(),
        "arrival_min": np.round(maps.expected_arrival_min_capped.astype(np.float64), 1).tolist(),
    }


def _load_world(world: str, horizon_steps: int, seed: int) -> tuple[GridState, list[Weather]]:
    if world == "test":
        from fireline.testworld import make_grid, make_weather

        grid = make_grid(seed)
        weather = make_weather(horizon_steps, seed=seed)
    elif world == "raw":
        from fireline.data.grid import load_weather, load_world

        raw = Path("data/raw")
        grid = load_world(raw)
        weather = load_weather(raw, n_steps=horizon_steps)
        try:
            from fireline.model.inference import load_model

            bundle = load_model()
            if bundle is not None:
                grid.ignition_prob, _ = bundle.scaled_ignition(grid, weather)
        except (FileNotFoundError, ValueError):
            pass
    else:
        raise ValueError(f"unknown world {world!r}")
    return grid, weather


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Monte Carlo fire arrival layers")
    parser.add_argument("--world", choices=("raw", "test"), default="test")
    parser.add_argument("--out", type=Path, default=Path("runs/arrival/arrival.json"))
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--horizon-steps", type=int, default=36)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    grid, weather = _load_world(args.world, args.horizon_steps, args.seed)
    maps = arrival_map(grid, weather, n_runs=args.runs,
                       horizon_steps=args.horizon_steps, seed=args.seed)
    payload = {
        "meta": {"world": args.world, "seed": args.seed, "n_runs": args.runs,
                 "horizon_steps": args.horizon_steps, "dt_min": DT_MIN},
        "grid_static": {"arrival": arrival_layers_json(maps)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"arrival map ok: runs={args.runs}, horizon={args.horizon_steps} steps, out={args.out}")


if __name__ == "__main__":
    main()
