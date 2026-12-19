"""Synthetic 64x64 world so every worker can start before the real data lands.

    from fireline.testworld import make_grid, make_weather, make_fires, make_features, make_units
    python -m fireline.testworld            # writes runs/testworld/replay.json (fake, for the UI)

The fake replay uses a toy spread rule, NOT the physics sim. Shapes/dtypes match contracts.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fireline.contracts import (
    CELL_M, DEFAULT_UNIT_TYPES, DT_MIN, FEATURE_COLUMNS, FIRE_COLUMNS, GRID_N, CellState,
    Frame, FuelClass, GridState, RunResult, Unit, UnitType, Weather, replay_to_json,
)

FUEL_DENSITY = {FuelClass.NONE: 0.0, FuelClass.GRASS: 1.0, FuelClass.SHRUB: 0.9,
                FuelClass.TREE: 0.8, FuelClass.CROP: 0.4, FuelClass.WETLAND: 0.2}


def slope_aspect(elev: np.ndarray, cell_m: float = CELL_M) -> tuple[np.ndarray, np.ndarray]:
    """Slope (deg) and aspect (deg clockwise from north, facing downhill)."""
    dz_drow, dz_dcol = np.gradient(elev.astype(np.float64), cell_m)
    dz_dn = -dz_drow          # row increases southward
    dz_de = dz_dcol
    slope = np.degrees(np.arctan(np.hypot(dz_de, dz_dn)))
    aspect = (np.degrees(np.arctan2(-dz_de, -dz_dn)) + 360.0) % 360.0
    return slope.astype(np.float32), aspect.astype(np.float32)


def make_grid(seed: int = 0, kind: str = "hills", n: int = GRID_N) -> GridState:
    """kind: 'hills' (Ooty-like: 2070-2420 m, trees + grass, a stream/reservoir),
    'flat' (uniform grass, flat, no water: for physics sanity tests),
    'ramp' (uniform grass rising to the east at ~10 deg)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    if kind == "flat":
        elev = np.full((n, n), 2200.0)
        fuel = np.full((n, n), FuelClass.GRASS, dtype=np.int8)
    elif kind == "ramp":
        elev = 2100.0 + xx * CELL_M * np.tan(np.radians(10.0))
        fuel = np.full((n, n), FuelClass.GRASS, dtype=np.int8)
    elif kind == "hills":
        elev = np.full((n, n), 2070.0)
        for _ in range(6):
            cy, cx = rng.uniform(0, n, 2)
            h, s = rng.uniform(80, 250), rng.uniform(6, 16)
            elev += h * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))
        elev += rng.normal(0, 3, (n, n))
        elev = 2068.0 + (elev - elev.min()) / np.ptp(elev) * 355.0
        # fuel: trees on upper/steeper ground, grass on ridges/open, some crop low down
        noise = rng.normal(0, 1, (n, n))
        z = (elev - elev.mean()) / elev.std() + 0.6 * noise
        fuel = np.where(z > -0.3, FuelClass.TREE, FuelClass.GRASS).astype(np.int8)
        fuel[(elev < np.quantile(elev, 0.08)) & (noise > 0.5)] = FuelClass.CROP
        fuel[rng.random((n, n)) < 0.01] = FuelClass.SHRUB
        # meandering stream + a small reservoir = natural firebreak (~5% water like the real grid)
        path_x = (n * 0.35 + 6 * np.sin(np.arange(n) / 7.0) + rng.normal(0, 0.4, n)).astype(int)
        stream = np.zeros((n, n), bool)
        for r in range(n):
            stream[r, np.clip(path_x[r] - 1, 0, n - 1):np.clip(path_x[r] + 2, 0, n)] = True
        fuel[stream] = FuelClass.NONE
        cy, cx = int(n * 0.7), int(n * 0.75)
        fuel[(yy - cy) ** 2 + (xx - cx) ** 2 < 16] = FuelClass.NONE
    else:
        raise ValueError(kind)

    slope, aspect = slope_aspect(elev)
    burnable = fuel != FuelClass.NONE
    dens = np.vectorize(lambda c: FUEL_DENSITY[FuelClass(c)])(fuel).astype(np.float32)
    moist = np.clip(0.15 + 0.1 * rng.random((n, n)), 0, 1).astype(np.float32)
    if kind != "hills":
        moist[:] = 0.15
    moist[~burnable] = 1.0
    ign = (dens * (1 - moist) * (0.5 + 0.5 * slope / max(float(slope.max()), 1e-6))).astype(np.float32)
    ign = np.clip(ign / max(float(ign.max()), 1e-6), 0, 1).astype(np.float32)
    lat0, lon0 = 11.4486, 76.6113
    lat = (lat0 - yy * CELL_M / 111_320.0).astype(np.float32)
    lon = (lon0 + xx * CELL_M / (111_320.0 * np.cos(np.radians(lat0)))).astype(np.float32)
    travel = np.ones((n, n), np.float32)
    if kind == "hills":  # two bridges across the stream (cheap to cross although not burnable)
        for r in (n // 4, 3 * n // 4):
            travel[r, :][stream[r, :]] = 0.5
    g = GridState(
        travel_cost=travel,
        elevation_m=elev.astype(np.float32), slope_deg=slope, aspect_deg=aspect,
        fuel_density=dens, fuel_moisture=moist, burnable=burnable,
        state=np.zeros((n, n), np.int8), ignition_prob=ign, fuel_class=fuel,
        lat=lat, lon=lon, meta={"source": f"testworld:{kind}:{seed}"},
    )
    g.validate()
    return g


def make_weather(n_steps: int = 144, seed: int = 0, wind_speed_ms: float = 5.0,
                 wind_dir_deg: float = 270.0, temp_c: float = 22.0, rh_pct: float = 35.0,
                 shift_at_step: int | None = None, shift_dir_deg: float = 45.0,
                 shift_speed_ms: float | None = None) -> list[Weather]:
    """Steady weather with small gusty noise; optional abrupt wind shift (adaptability scenario)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_steps):
        shifted = shift_at_step is not None and i >= shift_at_step
        d = shift_dir_deg if shifted else wind_dir_deg
        s = (shift_speed_ms if (shifted and shift_speed_ms is not None) else wind_speed_ms)
        out.append(Weather(
            wind_speed_ms=float(max(0.0, s + rng.normal(0, 0.3))),
            wind_dir_deg=float((d + rng.normal(0, 5)) % 360),
            temp_c=float(temp_c + 3 * np.sin(2 * np.pi * i * DT_MIN / 1440)),
            rh_pct=float(np.clip(rh_pct - 8 * np.sin(2 * np.pi * i * DT_MIN / 1440), 5, 100)),
            rain_mm=0.0, t_min=i * DT_MIN,
        ))
    return out


def make_fires(grid: GridState, seed: int = 0, n: int = 300) -> pd.DataFrame:
    """FIRMS-like detections in canonical FIRE_COLUMNS, biased toward high ignition_prob,
    Feb-May seasonality, ~10% outside the grid (row/col = -1)."""
    rng = np.random.default_rng(seed)
    p = (grid.ignition_prob * grid.burnable).ravel().astype(np.float64)
    idx = rng.choice(p.size, size=n, p=p / p.sum())
    rows, cols = np.divmod(idx, grid.shape[1])
    lat = grid.lat[rows, cols] + rng.normal(0, 0.001, n)
    lon = grid.lon[rows, cols] + rng.normal(0, 0.001, n)
    out = rng.random(n) < 0.1
    lat[out] += rng.uniform(0.1, 0.3, out.sum())
    years = rng.integers(2018, 2027, n)
    months = rng.choice([2, 3, 4, 5, 1, 12], n, p=[0.25, 0.35, 0.2, 0.1, 0.05, 0.05])
    t = pd.to_datetime({"year": years, "month": months, "day": rng.integers(1, 28, n)}) \
        + pd.to_timedelta(rng.choice([2, 8, 20], n), unit="h")
    df = pd.DataFrame({
        "time_utc": t, "lat": lat, "lon": lon,
        "row": np.where(out, -1, rows), "col": np.where(out, -1, cols), "in_grid": ~out,
        "confidence": rng.choice([0.3, 0.6, 0.9], n, p=[0.12, 0.83, 0.05]),
        "frp": rng.gamma(1.5, 3.0, n), "source": rng.choice(["SNPP", "N20", "N21"], n),
    })
    return df[list(FIRE_COLUMNS)].sort_values("time_utc").reset_index(drop=True)


def make_features(grid: GridState, fires: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-cell feature table with FEATURE_COLUMNS + `label` (1 if a fire detection in the cell)."""
    n = grid.shape[0]
    rr, cc = np.mgrid[0:n, 0:n]
    fires = make_fires(grid) if fires is None else fires
    inside = fires[fires["in_grid"]]
    counts = np.zeros(grid.shape)
    np.add.at(counts, (inside["row"].to_numpy(int), inside["col"].to_numpy(int)), 1)
    fire_cells = np.argwhere(counts > 0)
    water = np.argwhere(~grid.burnable)

    def dist_to(pts: np.ndarray) -> np.ndarray:
        if len(pts) == 0:
            return np.full(grid.shape, 1e4)
        d = np.full(grid.shape, np.inf)
        for r, c in pts:
            d = np.minimum(d, np.hypot(rr - r, cc - c))
        return d * CELL_M

    asp = np.radians(grid.aspect_deg)
    upslope_dir = (grid.aspect_deg + 180) % 360  # wind blowing TO upslope; assume westerly wind TO 90
    df = pd.DataFrame({
        "row": rr.ravel(), "col": cc.ravel(),
        "elevation_m": grid.elevation_m.ravel(), "slope_deg": grid.slope_deg.ravel(),
        "aspect_sin": np.sin(asp).ravel(), "aspect_cos": np.cos(asp).ravel(),
        "fuel_class": grid.fuel_class.ravel(), "fuel_density": grid.fuel_density.ravel(),
        "fuel_moisture": grid.fuel_moisture.ravel(),
        "dryness_index": (1 - grid.fuel_moisture).ravel(),
        "wind_upslope_align": np.cos(np.radians(upslope_dir - 90.0)).ravel(),
        "dist_to_past_fire_m": dist_to(fire_cells).ravel(),
        "hist_burn_freq": (counts / 9.0).ravel(),
        "dist_to_water_m": dist_to(water).ravel(),
        "label": (counts > 0).astype(int).ravel(),
    })
    return df


def make_unit_types() -> dict[str, UnitType]:
    return dict(DEFAULT_UNIT_TYPES)


def make_units(grid: GridState, counts: dict[str, int] | None = None, seed: int = 0) -> list[Unit]:
    """Units start at a base on the south edge (nearest burnable, low-slope cell to the centre)."""
    counts = counts or {"ground_crew": 2, "engine": 2, "dozer": 1, "air_tanker": 1}
    n = grid.shape[0]
    ok = np.argwhere(grid.burnable[n - 4:, :] & (grid.slope_deg[n - 4:, :] < 20))
    if len(ok) == 0:
        by, bx = n - 2, n // 2
    else:
        k = int(np.argmin(np.abs(ok[:, 1] - n // 2) + np.abs(ok[:, 0] - 2)))
        by, bx = n - 4 + int(ok[k][0]), int(ok[k][1])
    units, k = [], 0
    for t, c in counts.items():
        for i in range(c):
            units.append(Unit(id=f"{t}_{i}", type=t, x=bx, y=by,
                              capacity_left=DEFAULT_UNIT_TYPES[t].capacity, base=(bx, by)))
            k += 1
    return units


def ignite(grid: GridState, cells: list[tuple[int, int]] | None = None, seed: int = 0,
           burn_steps: int = 3) -> GridState:
    """Return a copy with the given (x, y) cells (or one high-risk random cell) set BURNING."""
    g = grid.copy()
    if cells is None:
        rng = np.random.default_rng(seed)
        n = g.shape[0]
        m = g.burnable.copy()
        m[: n // 4, :] = m[-n // 4:, :] = m[:, : n // 4] = m[:, -n // 4:] = False
        p = (g.ignition_prob * m).ravel().astype(np.float64)
        r, c = divmod(int(rng.choice(p.size, p=p / p.sum())), n)
        cells = [(c, r)]
    for x, y in cells:
        if g.burnable[y, x]:
            g.state[y, x] = CellState.BURNING
            g.burn_steps_left[y, x] = burn_steps
    return g


# ------------------------------------------------------------------ fake replay (UI stand-in)
def _toy_step(g: GridState, w: Weather, rng: np.random.Generator) -> None:
    """Toy spread (NOT the physics model): burning cells ignite neighbours, wind-biased."""
    burning = g.state == CellState.BURNING
    to = np.radians(w.wind_to_deg)
    new = np.zeros_like(burning)
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
        bearing = np.arctan2(dc, -dr)
        p = 0.25 * np.exp(0.12 * w.wind_speed_ms * (np.cos(bearing - to) - 0.3))
        src = np.roll(np.roll(burning, dr, 0), dc, 1)
        new |= src & (rng.random(g.shape) < p)
    new &= (g.state == CellState.UNBURNT) & g.burnable
    g.burn_steps_left[burning] -= 1
    g.state[burning & (g.burn_steps_left <= 0)] = CellState.BURNT
    g.state[new] = CellState.BURNING
    g.burn_steps_left[new] = 3


def make_fake_replay(seed: int = 0, n_steps: int = 72, scenario: str = "optimised") -> dict:
    rng = np.random.default_rng(seed)
    grid = make_grid(seed)
    g = ignite(grid, seed=seed)
    weather = make_weather(n_steps, seed, shift_at_step=n_steps // 2)
    units = make_units(g, seed=seed)
    frames = []
    for i, w in enumerate(weather):
        fy, fx = np.argwhere(g.state == CellState.BURNING).mean(0) if (g.state == 1).any() else (32, 32)
        ud = []
        for u in units:
            u.x = int(np.clip(u.x + np.sign(fx + 4 - u.x) * rng.integers(0, 2), 0, 63))
            u.y = int(np.clip(u.y + np.sign(fy + 4 - u.y) * rng.integers(0, 2), 0, 63))
            act = "firebreak" if scenario != "no_intervention" and abs(u.x - fx) + abs(u.y - fy) < 8 else "move"
            if act == "firebreak" and g.state[u.y, u.x] == CellState.UNBURNT and g.burnable[u.y, u.x]:
                g.state[u.y, u.x] = CellState.SUPPRESSED
            ud.append({"id": u.id, "type": u.type, "x": u.x, "y": u.y, "action": act})
        frames.append(Frame(t=w.t_min, state=g.state.copy(), units=ud,
                            risk=grid.ignition_prob if i % 6 == 0 else None))
        _toy_step(g, w, rng)
    burned = float(np.isin(g.state, [1, 2]).sum())
    res = RunResult(run_id=f"fake_{scenario}_{seed}", scenario=scenario, seed=seed, frames=frames,
                    metrics={"burned_area_ha": burned, "containment_time_min": float(n_steps * DT_MIN),
                             "resources_used": 0.0, "total_travel_km": 0.0, "cells_saved_high_risk": 0.0},
                    meta={"fake": True, "wind_shift_step": n_steps // 2})
    return replay_to_json({"source": "testworld"}, grid, res)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/testworld")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for sc in ("baseline_greedy", "optimised"):
        (out / f"replay_{sc}.json").write_text(json.dumps(make_fake_replay(a.seed, scenario=sc)))
    (out / "replay.json").write_text((out / "replay_optimised.json").read_text())
    g = make_grid(a.seed)
    print(f"testworld ok: grid {g.shape}, burnable {g.burnable.mean():.0%}, "
          f"elev {g.elevation_m.min():.0f}-{g.elevation_m.max():.0f} m, wrote {out}/replay*.json")


if __name__ == "__main__":
    main()
