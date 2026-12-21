"""Blackout baselines.

(a) latest_reading: per cell, threshold the most recent available thermal reading.
    Forecast = unaffected cells within r cells of a "burning" cell get the empirical rate.
    Threshold / rates are fitted on CAL01 checkpoints other than the one scored (LOCO).
(b) original_sim: our original CA engine (config/physics.yaml) from the ignition cell, Monte
    Carlo ensemble with the assimilated wind but NO thermal assimilation.
Both obey the hard rule: they only see packets passed through contract.available().
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from fireline.blackout.contract import (BURNING, BURNT, N, TARGETS, BlackoutData, Terrain,
                                        WindField, available)

EPS = 0.01
RADII = {"p_new_affected_3": 2, "p_new_affected_6": 4}


def _latest_grid(packets: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(latest value per cell, max value ever per cell); NaN where no packet."""
    latest = np.full((N, N), np.nan, np.float32)
    ever = np.full((N, N), np.nan, np.float32)
    if len(packets):
        last = packets.sort_values("event_step").groupby(["y", "x"])
        lv = last["value"].last()          # latest by event_step
        mv = last["value"].max()
        ys, xs = zip(*lv.index)
        latest[list(ys), list(xs)] = lv.to_numpy()
        ever[list(ys), list(xs)] = mv.to_numpy()
    return latest, ever


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(mask, dy, 0), dx, 1) & _valid_shift(dy, dx)
    return out


def _valid_shift(dy: int, dx: int) -> np.ndarray:
    v = np.ones((N, N), bool)
    if dy > 0: v[:dy, :] = False
    if dy < 0: v[dy:, :] = False
    if dx > 0: v[:, :dx] = False
    if dx < 0: v[:, dx:] = False
    return v


def latest_reading_raw(thermal_avail: pd.DataFrame, thr: float) -> dict[str, np.ndarray]:
    latest, ever = _latest_grid(thermal_avail)
    burning = np.nan_to_num(latest, nan=0.0) >= thr
    affected = np.nan_to_num(ever, nan=0.0) >= thr
    out = {"_burning": burning, "_affected": affected}
    for t, r in RADII.items():
        out["_ring_" + t] = _dilate(burning, r) & ~affected
    return out


def fit_latest_reading(data: BlackoutData, scenario: str, cutoffs: list[int]) -> dict[str, Any]:
    """Choose threshold (max mean F1 for burning_now) and ring rates on the given cutoffs."""
    from fireline.blackout.score import truth_grids
    best = (-1.0, 0.5)
    raws = {}
    for thr in np.linspace(0.05, 0.95, 19):
        f1s = []
        for c in cutoffs:
            raw = latest_reading_raw(available(data.thermal, scenario, c), float(thr))
            y = truth_grids(data.truth, c)["p_burning_now"] > 0.5
            tp = (raw["_burning"] & y).sum()
            f1s.append(2 * tp / max(1, raw["_burning"].sum() + y.sum()))
            raws[(round(float(thr), 3), c)] = raw
        if np.mean(f1s) > best[0]:
            best = (float(np.mean(f1s)), float(thr))
    thr = best[1]
    rates = {}
    for t in RADII:
        hit = tot = 0
        for c in cutoffs:
            raw = raws[(round(thr, 3), c)]
            y = truth_grids(data.truth, c)[t] > 0.5
            hit += (raw["_ring_" + t] & y).sum()
            tot += raw["_ring_" + t].sum()
        rates[t] = float(hit / tot) if tot else EPS
    return {"thr": thr, "f1": best[0], "rates": rates}


def latest_reading(thermal_avail: pd.DataFrame, params: dict[str, Any],
                   burnable: np.ndarray) -> dict[str, np.ndarray]:
    raw = latest_reading_raw(thermal_avail, params["thr"])
    out = {"p_burning_now": np.where(raw["_burning"], 1 - EPS, EPS),
           "p_affected_now": np.where(raw["_affected"], 1 - EPS, EPS)}
    for t in RADII:
        out[t] = np.where(raw["_ring_" + t], max(params["rates"][t], EPS), EPS)
    return {t: (out[t] * burnable).astype(np.float32) for t in TARGETS}


# ----------------------------------------------------------------------------- (b)
def terrain_to_grid(terrain: Terrain):
    from fireline.contracts import FuelClass, GridState
    fuel = np.array([FuelClass.TREE, FuelClass.GRASS, FuelClass.SHRUB, FuelClass.NONE],
                    np.int8)[terrain.land_cover]
    z = np.zeros((N, N), np.float32)
    return GridState(
        elevation_m=terrain.elevation_m.astype(np.float32),
        slope_deg=terrain.slope_deg.astype(np.float32),
        aspect_deg=terrain.aspect_deg.astype(np.float32),
        fuel_density=terrain.fuel_density.astype(np.float32),
        fuel_moisture=terrain.fuel_moisture.astype(np.float32),
        burnable=terrain.burnable.astype(bool), state=np.zeros((N, N), np.int8),
        ignition_prob=z.copy(), fuel_class=fuel,
        burn_steps_left=np.zeros((N, N), np.int16), wetness=z.copy())


def _mean_wind(wf: WindField) -> tuple[float, float]:
    rad = np.deg2rad(wf.from_deg)
    u, v = (wf.speed_ms * np.sin(rad)).mean(), (wf.speed_ms * np.cos(rad)).mean()
    return float(np.hypot(u, v)), float(np.rad2deg(np.arctan2(u, v)) % 360)


def original_sim(terrain: Terrain, ignition_xy: tuple[int, int], cutoff: int,
                 wind_fn: Callable[[int], WindField], n_members: int = 64,
                 seed: int = 0, horizons: tuple[int, int] = (3, 6)) -> dict[str, np.ndarray]:
    """Original engine, no thermal assimilation. wind_fn(step) must already respect the
    hard rule (built from weather available by the cutoff); last wind held after the cutoff."""
    from fireline.contracts import CellState, Weather
    from fireline.sim import engine
    g0 = terrain_to_grid(terrain)
    x, y = ignition_xy
    winds = []
    for s in range(cutoff + max(horizons)):
        sp, d = _mean_wind(wind_fn(min(s, cutoff)))
        winds.append(Weather(wind_speed_ms=sp, wind_dir_deg=d, temp_c=25.0, rh_pct=40.0,
                             t_min=s * 10))
    acc = {t: np.zeros((N, N), np.float64) for t in TARGETS}
    for m in range(n_members):
        rng = np.random.default_rng(seed * 100003 + m)
        g = g0.copy()
        g.state[y, x] = CellState.BURNING
        g.burn_steps_left[y, x] = 3
        at_cut = None
        for s in range(cutoff + max(horizons)):
            if s == cutoff:
                at_cut = g.state.copy()
            g = engine.step(g, winds[s], rng, None)
            if s + 1 - cutoff in horizons:
                aff_cut = np.isin(at_cut, (BURNING, BURNT))
                aff_now = np.isin(g.state, (BURNING, BURNT))
                key = "p_new_affected_3" if s + 1 - cutoff == horizons[0] else "p_new_affected_6"
                acc[key] += aff_now & ~aff_cut
        if at_cut is None:
            at_cut = g.state.copy()
        acc["p_burning_now"] += at_cut == BURNING
        acc["p_affected_now"] += np.isin(at_cut, (BURNING, BURNT))
    return {t: (acc[t] / n_members * terrain.burnable).astype(np.float32) for t in TARGETS}
