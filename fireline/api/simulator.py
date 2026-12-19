"""Simulation engine wrapper for the FastAPI server.

Uses the real backend (`fireline.eval.runner`: `load_world`, `load_yaml`,
`unit_types_from_cfg`, `make_weather`, `run_one`) and returns exact
`fireline.contracts.replay_to_json` output. Falls back to the synthetic
`testworld` stand-in only if real backend imports fail.
"""
from __future__ import annotations

import copy
import hashlib
import json
import threading
from pathlib import Path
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
from fireline.api.validate import ScenarioError
from fireline.testworld import ignite, make_grid, make_units, make_weather

DEFAULT_UNIT_COUNTS: dict[str, int] = {
    "ground_crew": 2,
    "engine": 2,
    "dozer": 1,
    "air_tanker": 1,
}

DEFAULT_N_STEPS = 72
DEFAULT_RAW_DIR = Path("data/raw")

_WORLD_CACHE_LOCK = threading.Lock()
_RAW_WORLD_CACHE: dict[str, tuple[GridState, list[Weather] | None]] = {}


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
    wind_speed_ms = float(max(0.0, min(30.0, float(ov.get("wind_speed_ms", 6.0)))))
    wind_dir_deg = float(float(ov.get("wind_dir_deg", 270.0)) % 360.0)
    temp_c = float(max(0.0, min(50.0, float(ov.get("temp_c", 24.0)))))
    rh_pct = float(max(5.0, min(100.0, float(ov.get("rh_pct", 30.0)))))
    rain_mm = float(max(0.0, min(50.0, float(ov.get("rain_mm", 0.0)))))

    shift_raw = ov.get("shift_at_step")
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
    unit_counts = _normalize_unit_counts(ov.get("unit_counts")) if "unit_counts" in ov else None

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
        "_raw_keys": sorted(str(k) for k in ov.keys()),
    }


def _short_override_hash(ov: dict[str, Any]) -> str:
    clean = {k: v for k, v in ov.items() if not k.startswith("_")}
    payload = json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:6]


def _weather_to_meta(weather: list[Weather]) -> list[dict[str, Any]]:
    return [
        {
            "t": int(w.t_min),
            "wind_speed_ms": round(float(w.wind_speed_ms), 2),
            "wind_dir_deg": round(float(w.wind_dir_deg), 1),
            "temp_c": round(float(w.temp_c), 1),
            "rh_pct": round(float(w.rh_pct), 1),
            "rain_mm": round(float(w.rain_mm), 2),
        }
        for w in weather
    ]


_RAW_GRID_CACHE: dict[str, GridState] = {}


def _load_eval_world(
    runner: Any,
    seed: int,
    raw_dir: Path = DEFAULT_RAW_DIR,
    need_weather_series: bool = False,
    world_pref: str = "raw",
) -> tuple[str, GridState, list[Weather] | None]:
    """Load real 'raw' world if available (cached), else fall back to 'test'.

    When `need_weather_series` is False (fixed/overridden weather), loads only
    the 64x64 grid (~0.36 s) instead of parsing 471k weather rows (~94 s).
    """
    if world_pref == "test":
        g, s = runner.load_world("test", None, seed=seed)
        return "test", g, s

    key = str(raw_dir.resolve())
    with _WORLD_CACHE_LOCK:
        if need_weather_series and key in _RAW_WORLD_CACHE:
            g, s = _RAW_WORLD_CACHE[key]
            return "raw", g.copy(), (list(s) if s is not None else None)
        if not need_weather_series and key in _RAW_GRID_CACHE:
            return "raw", _RAW_GRID_CACHE[key].copy(), None

    if raw_dir.exists():
        if not need_weather_series:
            try:
                from fireline.data import ingest

                g = ingest.load_world(raw_dir)
                with _WORLD_CACHE_LOCK:
                    _RAW_GRID_CACHE[key] = g.copy()
                return "raw", g.copy(), None
            except Exception:  # noqa: BLE001
                pass
        try:
            g, s = runner.load_world("raw", str(raw_dir), seed=seed)
            with _WORLD_CACHE_LOCK:
                _RAW_WORLD_CACHE[key] = (g.copy(), list(s) if s is not None else None)
                _RAW_GRID_CACHE[key] = g.copy()
            return "raw", g.copy(), (list(s) if s is not None else None)
        except Exception:  # noqa: BLE001
            pass

    g, s = runner.load_world("test", None, seed=seed)
    return "test", g, s


def _run_scenario(runner, *, scenario, grid0, weather, seed, sc, types, fleet, high_risk, run_id, extra, user_ign):
    """Mirror of runner.run_one with scenario-builder extras (start positions, cooldown mult,
    user ignitions replace the default, pre-cut firebreaks kept). Same sim/policies/metrics."""
    from fireline.agents.policies import GreedyPolicy, OptimisedPolicy
    from fireline.agents.units import UnitController
    from fireline.eval.simfallback import get_sim

    _, run, sim_name = get_sim()
    n_steps = int(sc.get("n_steps", DEFAULT_N_STEPS))
    burn = int(sc.get("burn_steps", 3))
    g = grid0 if user_ign else ignite(grid0, seed=seed, burn_steps=burn)
    if not user_ign:
        for k in range(1, int(sc.get("ignitions", 1))):
            g = ignite(g, seed=seed * 1000 + k, burn_steps=burn)
    for x, y in sc.get("no_go_cells") or []:
        g.travel_cost[y, x] = np.inf
    mult = float(extra.get("cooldown_mult", 1.0))
    if mult != 1.0:
        import dataclasses
        types = {k: dataclasses.replace(t, cooldown_steps=int(round(t.cooldown_steps * mult))) for k, t in types.items()}
    units = runner.make_fleet(g, types, fleet) if scenario != "no_intervention" else []
    for u in units:
        p = (extra.get("unit_starts") or {}).get(u.id)
        if p:
            u.x, u.y = int(p[0]), int(p[1])
    ctl = UnitController(units, types)
    policy = None
    if scenario == "baseline_greedy":
        policy = GreedyPolicy()
    elif scenario == "optimised":
        policy = OptimisedPolicy(seed=seed, **(sc.get("optimiser") or {}))
    hook = ctl.hook(runner._Delayed(policy, int(sc.get("dispatch_delay_steps", 0))) if policy else None)
    final: dict[str, Any] = {}

    def capture(t, grid, w):
        final["g"] = grid
        return grid

    states = run(g, weather, n_steps, seed=seed, hooks=[hook, capture])
    gfin = final.get("g", g)
    gfin.state = states[-1].copy()
    m = runner.metrics(states, ctl, high_risk, None)
    meta: dict[str, Any] = {"sim": sim_name, "n_steps": n_steps}
    if isinstance(policy, OptimisedPolicy):
        meta["replans"] = policy.replans
    res = RunResult(run_id=run_id, scenario=scenario, seed=seed, frames=ctl.frames, metrics=m, meta=meta)
    return res, gfin


def simulate_with_runner(
    scenario: str,
    seed: int,
    overrides: dict[str, Any] | None,
    run_id: str | None,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> dict[str, Any]:
    """Run one simulation via `fireline.eval.runner` and return `replay_to_json`."""
    from fireline.eval import runner  # local import so fallback still works if unavailable

    raw_ov = overrides or {}
    ov = normalize_overrides(raw_ov)
    raw_keys = set(ov.pop("_raw_keys"))

    sc = copy.deepcopy(runner.load_yaml("scenario.yaml") or {})
    ucfg = copy.deepcopy(runner.load_yaml("units.yaml") or {})
    types = runner.unit_types_from_cfg(ucfg)

    # Apply unit count overrides on top of config fleet
    cfg_fleet = ucfg.get("fleet") or dict(DEFAULT_UNIT_COUNTS)
    fleet = dict(cfg_fleet)
    if ov["unit_counts"] is not None:
        fleet = dict(ov["unit_counts"])

    # Apply scenario horizon & weather overrides
    n_steps = int(ov["n_steps"]) if "n_steps" in raw_keys else int(sc.get("n_steps", DEFAULT_N_STEPS))
    sc["n_steps"] = max(12, min(180, n_steps))

    w_cfg = dict(sc.get("weather") or {})
    if {"wind_speed_ms", "wind_dir_deg", "temp_c", "rh_pct", "rain_mm"} & raw_keys:
        w_cfg["source"] = "fixed"
    if "wind_speed_ms" in raw_keys:
        w_cfg["wind_speed_ms"] = ov["wind_speed_ms"]
    if "wind_dir_deg" in raw_keys:
        w_cfg["wind_dir_deg"] = ov["wind_dir_deg"]
    if "temp_c" in raw_keys:
        w_cfg["temp_c"] = ov["temp_c"]
    if "rh_pct" in raw_keys:
        w_cfg["rh_pct"] = ov["rh_pct"]
    sc["weather"] = w_cfg

    shift = False
    ws_cfg = dict(sc.get("wind_shift") or {})
    if "shift_at_step" in raw_keys:
        if ov["shift_at_step"] is not None:
            shift = True
            ws_cfg["at_step"] = min(int(ov["shift_at_step"]), sc["n_steps"] - 1)
        else:
            shift = False
    elif ws_cfg.get("at_step"):
        shift = False  # default to steady unless caller enables shift_at_step
    if "shift_dir_deg" in raw_keys:
        ws_cfg["wind_dir_deg"] = ov["shift_dir_deg"]
    if "shift_speed_ms" in raw_keys and ov["shift_speed_ms"] is not None:
        ws_cfg["wind_speed_ms"] = ov["shift_speed_ms"]
    sc["wind_shift"] = ws_cfg

    need_series = w_cfg.get("source") == "data"
    world_pref = str(raw_ov.get("world", "raw"))
    world_name, grid0, series = _load_eval_world(
        runner,
        seed=seed,
        raw_dir=raw_dir,
        need_weather_series=need_series,
        world_pref=world_pref,
    )
    weather = runner.make_weather(sc, sc["n_steps"], seed, shift=shift, series=series)
    if "rain_mm" in raw_keys and ov["rain_mm"] > 0:
        weather = [w.with_overrides(rain_mm=ov["rain_mm"]) for w in weather]

    # High-risk mask (matches runner.evaluate)
    hr_score = grid0.ignition_prob * grid0.value * grid0.burnable
    if grid0.burnable.any():
        high_risk = (hr_score >= np.quantile(hr_score[grid0.burnable], sc.get("high_risk_quantile", 0.8))) & grid0.burnable
    else:
        high_risk = np.zeros_like(grid0.burnable, dtype=bool)

    # User ignitions [[x, y], ...] REPLACE the default risk-model placement.
    grid_start = grid0.copy()
    extra_ign = ov["ignitions"]
    if extra_ign:
        if not any(bool(grid0.burnable[y, x]) for x, y in extra_ign):
            raise ScenarioError("none of the ignition cells is burnable (water / non-burnable)")
        grid_start = ignite(grid0, cells=[tuple(c) for c in extra_ign], seed=seed, burn_steps=int(sc.get("burn_steps", 3)))
    fb = [(x, y) for x, y in (raw_ov.get("firebreak_cells") or []) if grid0.burnable[y, x]]
    for x, y in fb:
        grid_start.state[y, x] = CellState.SUPPRESSED
    if raw_ov.get("no_go_cells"):
        sc["no_go_cells"] = [tuple(c) for c in raw_ov["no_go_cells"]]

    if run_id is None:
        h = _short_override_hash({
            **ov,
            "n_steps": sc["n_steps"],
            "unit_counts": fleet,
            "shift": shift,
            "shift_at_step": ws_cfg.get("at_step") if shift else None,
            **{k: raw_ov[k] for k in ("no_go_cells", "firebreak_cells", "cooldown_mult", "unit_starts") if raw_ov.get(k)},
        })
        run_id = f"sim_{scenario}_s{seed}_{h}"

    res, _gfin = _run_scenario(
        runner, scenario=scenario, grid0=grid_start, weather=weather, seed=seed, sc=sc, types=types,
        fleet=fleet, high_risk=high_risk, run_id=run_id, extra=raw_ov, user_ign=bool(extra_ign),
    )
    res.meta.update({
        "fake": False,
        "backend": "eval_runner",
        "world": world_name,
        "wind_shift_step": int(ws_cfg["at_step"]) if shift and ws_cfg.get("at_step") else None,
        "wind_shift_dir_deg": float(ws_cfg.get("wind_dir_deg", 45.0)),
        "wind_shift_speed_ms": ws_cfg.get("wind_speed_ms"),
        "high_risk_cells": int(high_risk.sum()),
        "overrides": {
            "n_steps": sc["n_steps"],
            "wind_speed_ms": float(w_cfg.get("wind_speed_ms", 6.0)),
            "wind_dir_deg": float(w_cfg.get("wind_dir_deg", 270.0)),
            "temp_c": float(w_cfg.get("temp_c", 24.0)),
            "rh_pct": float(w_cfg.get("rh_pct", 30.0)),
            "rain_mm": float(ov["rain_mm"]),
            "shift_at_step": int(ws_cfg["at_step"]) if shift and ws_cfg.get("at_step") else None,
            "shift_dir_deg": float(ws_cfg.get("wind_dir_deg", 45.0)),
            "shift_speed_ms": ws_cfg.get("wind_speed_ms"),
            "ignitions": extra_ign,
            "unit_counts": fleet,
            "no_go_cells": raw_ov.get("no_go_cells"),
            "firebreak_cells": raw_ov.get("firebreak_cells"),
            "cooldown_mult": float(raw_ov.get("cooldown_mult", 1.0)),
            "unit_starts": raw_ov.get("unit_starts"),
        },
        "weather": _weather_to_meta(weather),
    })
    return replay_to_json(
        {"source": world_name, "world": world_name, "weather_mode": "wind_shift" if shift else "steady"},
        grid0,
        res,
    )


# ------------------------------------------------------------------ fallback (only if imports fail)
def _toy_spread_step(g: GridState, w: Weather, rng: np.random.Generator) -> None:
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
    g.wetness[:] = np.clip(g.wetness - 0.06, 0.0, 1.0)


def _simulate_fallback(
    scenario: str = "optimised",
    seed: int = 0,
    overrides: dict[str, Any] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    ov = normalize_overrides(overrides)
    ov.pop("_raw_keys", None)
    unit_counts = ov["unit_counts"] or dict(DEFAULT_UNIT_COUNTS)
    n_steps = ov["n_steps"]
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
    spread_rng = np.random.default_rng(seed * 10_007 + 31)
    units: list[Unit] = [] if scenario == "no_intervention" else make_units(g, counts=unit_counts, seed=seed)
    frames: list[Frame] = []
    for i, w in enumerate(weather):
        ud = [{"id": u.id, "type": u.type, "x": int(u.x), "y": int(u.y), "action": "idle"} for u in units]
        frames.append(Frame(t=w.t_min, state=g.state.copy(), units=ud,
                            risk=grid.ignition_prob if (i % 6 == 0) else None))
        _toy_spread_step(g, w, spread_rng)
    burned = float(np.isin(g.state, [CellState.BURNING, CellState.BURNT]).sum() * CELL_HA)
    if run_id is None:
        run_id = f"sim_{scenario}_s{seed}_{_short_override_hash(ov)}"
    res = RunResult(
        run_id=run_id,
        scenario=scenario,
        seed=seed,
        frames=frames,
        metrics={
            "burned_area_ha": round(burned, 1),
            "containment_time_min": float(n_steps * DT_MIN),
            "resources_used": 0.0,
            "total_travel_km": 0.0,
            "cells_saved_high_risk": 0.0,
        },
        meta={
            "fake": True,
            "backend": "api_testworld_fallback",
            "wind_shift_step": ov["shift_at_step"],
            "overrides": {**ov, "unit_counts": unit_counts},
            "weather": _weather_to_meta(weather),
        },
    )
    return replay_to_json({"source": "testworld"}, grid, res)


def simulate_replay(
    scenario: str = "optimised",
    seed: int = 0,
    overrides: dict[str, Any] | None = None,
    run_id: str | None = None,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> dict[str, Any]:
    """Generate a contract-compliant replay JSON dict using the real eval runner."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Expected one of {SCENARIOS}.")
    try:
        return simulate_with_runner(scenario=scenario, seed=seed, overrides=overrides, run_id=run_id, raw_dir=raw_dir)
    except ImportError:
        return _simulate_fallback(scenario=scenario, seed=seed, overrides=overrides, run_id=run_id)


def make_synthetic_results(n_seeds: int = 30) -> dict[str, Any]:
    """Fallback preview summary ONLY used when no real runs/<run>/summary_*.json exist."""
    rng = np.random.default_rng(2026)

    def _ci(values: list[float]) -> dict[str, float]:
        arr = np.asarray(values, dtype=float)
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        half = 1.96 * std / np.sqrt(max(len(arr), 1))
        return {
            "mean": round(mean, 2),
            "lo": round(max(0.0, mean - half), 2),
            "hi": round(mean + half, 2),
        }

    def _pack(specs: dict[str, dict[str, tuple[float, float]]], weather: str) -> dict[str, Any]:
        scenarios: dict[str, dict[str, Any]] = {}
        for sc in SCENARIOS:
            scenarios[sc] = {
                k: _ci(np.clip(rng.normal(specs[sc][k][0], specs[sc][k][1], n_seeds), 0.0, None).tolist())
                for k in METRIC_KEYS
            }
        paired = {
            k: {
                "mean": round(scenarios["optimised"][k]["mean"] - scenarios["baseline_greedy"][k]["mean"], 2),
                "lo": round(scenarios["optimised"][k]["lo"] - scenarios["baseline_greedy"][k]["hi"], 2),
                "hi": round(scenarios["optimised"][k]["hi"] - scenarios["baseline_greedy"][k]["lo"], 2),
            }
            for k in METRIC_KEYS
        }
        return {"weather": weather, "n_seeds": n_seeds, "world": "preview", "scenarios": scenarios, "paired_opt_minus_base": paired}

    steady = _pack({
        "no_intervention": {"burned_area_ha": (412, 58), "containment_time_min": (720, 0), "resources_used": (0, 0), "total_travel_km": (0, 0), "cells_saved_high_risk": (145, 28)},
        "baseline_greedy": {"burned_area_ha": (238, 42), "containment_time_min": (560, 72), "resources_used": (54, 9), "total_travel_km": (36.4, 6.2), "cells_saved_high_risk": (278, 34)},
        "optimised": {"burned_area_ha": (149, 31), "containment_time_min": (415, 58), "resources_used": (43, 7.5), "total_travel_km": (28.1, 4.9), "cells_saved_high_risk": (364, 29)},
    }, "steady")
    wind_shift = _pack({
        "no_intervention": {"burned_area_ha": (478, 62), "containment_time_min": (720, 0), "resources_used": (0, 0), "total_travel_km": (0, 0), "cells_saved_high_risk": (122, 26)},
        "baseline_greedy": {"burned_area_ha": (318, 49), "containment_time_min": (645, 64), "resources_used": (63, 10), "total_travel_km": (44.2, 7.1), "cells_saved_high_risk": (224, 31)},
        "optimised": {"burned_area_ha": (182, 35), "containment_time_min": (470, 56), "resources_used": (48, 8), "total_travel_km": (32.8, 5.4), "cells_saved_high_risk": (338, 27)},
    }, "wind_shift")

    return {
        "fake": True,
        "run": "preview",
        "available_runs": [],
        "source": "api_preview_fallback",
        "note": "No runs/<run>/summary_steady.json found yet. Run `python -m fireline.pipeline` to produce real results.",
        "n_seeds": n_seeds,
        "metric_keys": list(METRIC_KEYS),
        "steady": steady,
        "wind_shift": wind_shift,
        "scenarios": steady["scenarios"],
        "paired_opt_minus_base": steady["paired_opt_minus_base"],
    }


def simulate_job(scenario: str, seed: int, overrides: dict[str, Any], keep: bool) -> tuple[dict[str, Any] | None, str, dict[str, float]]:
    """Process-pool worker: returns (replay or None, run_id, metrics)."""
    rep = simulate_replay(scenario=scenario, seed=seed, overrides=overrides)
    return (rep if keep else None), str(rep["meta"]["run_id"]), rep["metrics"]


_POOL: Any = None
_POOL_LOCK = threading.Lock()


def get_pool() -> Any:
    """Lazily created process pool for live-preview batches (each worker caches the world)."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            import os
            from concurrent.futures import ProcessPoolExecutor
            _POOL = ProcessPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2) - 1)))
        return _POOL


def run_batch(jobs: list[tuple[str, int]], overrides: dict[str, Any], keep_seed: int) -> list[tuple[dict[str, Any] | None, str, dict[str, float]]]:
    try:
        futs = [get_pool().submit(simulate_job, sc, sd, overrides, sd == keep_seed) for sc, sd in jobs]
        return [f.result() for f in futs]
    except ScenarioError:
        raise
    except Exception as exc:  # noqa: BLE001 - broken pool: fall back to serial in-process
        if isinstance(exc, ValueError):
            raise
        global _POOL
        _POOL = None
        return [simulate_job(sc, sd, overrides, sd == keep_seed) for sc, sd in jobs]
