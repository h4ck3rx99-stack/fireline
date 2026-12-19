"""Scenario runner + metrics.

    python -m fireline.eval.runner --world test --n-seeds 30 --run demo
    python -m fireline.eval.runner --world raw --raw data/raw --run real

Writes runs/<run>/: metrics.csv (per seed x scenario), summary.json (mean +/- 95% CI),
replay_<scenario>.json (+ replay.json = optimised) for seed 0, and the wind-shift scenario.
Baseline and optimised runs use identical seeds, ignition and weather.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from fireline import testworld as tw
from fireline.contracts import (
    CELL_HA, DT_MIN, METRIC_KEYS, ActionKind, CellState, GridState, RunResult, Unit, UnitType,
    Weather, replay_to_json,
)
from fireline.agents.policies import GreedyPolicy, OptimisedPolicy
from fireline.agents.units import UnitController
from fireline.eval.simfallback import get_sim

CONFIG = Path(__file__).resolve().parents[1] / "config"


# ------------------------------------------------------------------ config
def load_yaml(name: str, path: Path | None = None) -> dict:
    p = path or CONFIG / name
    return yaml.safe_load(p.read_text()) if p.exists() else {}


def unit_types_from_cfg(cfg: dict) -> dict[str, UnitType]:
    out = {}
    for name, d in (cfg.get("types") or {}).items():
        d = dict(d)
        acts = tuple(ActionKind(a) for a in d.pop("actions", ["move", "refill"]))
        out[name] = UnitType(name=name, actions=acts, **d)
    return out or tw.make_unit_types()


def make_fleet(grid: GridState, types: dict[str, UnitType], fleet: dict[str, int]) -> list[Unit]:
    units = tw.make_units(grid, {k: v for k, v in fleet.items() if v > 0})
    for u in units:
        u.capacity_left = types[u.type].capacity
    return units


# ------------------------------------------------------------------ world
def load_world(world: str, raw: str | None, seed: int = 0) -> tuple[GridState, list[Weather] | None]:
    """'test' -> synthetic hills; 'raw' -> fireline.data.ingest on the raw folder."""
    if world == "test":
        return tw.make_grid(seed), None
    from fireline.data import ingest  # type: ignore  # lands with the data worker
    grid = ingest.load_world(Path(raw))
    try:
        weather = ingest.load_weather(Path(raw))
    except Exception:  # noqa: BLE001
        weather = None
    grid.meta["ignition_source"] = "data_prior"
    try:  # ML risk layer, if a trained model exists
        from fireline.model import predict
        risk = predict(grid, (weather or [])[:36] or None)
        ip = np.asarray(risk.ignition_prob, np.float32)
        if ip.shape == grid.shape and np.isfinite(ip).all() and ip.max() > 0:
            grid.ignition_prob = np.clip(ip, 0, 1).astype(np.float32)
            grid.ignition_prob[~grid.burnable] = 0
            grid.meta["ignition_source"] = "fireline.model.predict"
    except Exception as e:  # noqa: BLE001
        grid.meta["ignition_source_error"] = f"{type(e).__name__}: {e}"
    return grid, weather


def make_weather(sc: dict, n_steps: int, seed: int, shift: bool,
                 series: list[Weather] | None = None) -> list[Weather]:
    w = sc.get("weather", {})
    if w.get("source") == "data" and series:
        start = 0
        if w.get("start_utc"):
            start = next((i for i, x in enumerate(series) if (x.timestamp_utc or "") >= w["start_utc"]), 0)
        out = list(series[start:start + n_steps])
    else:
        ws = sc.get("wind_shift", {})
        out = tw.make_weather(n_steps, seed, wind_speed_ms=w.get("wind_speed_ms", 6.0),
                              wind_dir_deg=w.get("wind_dir_deg", 270), temp_c=w.get("temp_c", 24),
                              rh_pct=w.get("rh_pct", 30),
                              shift_at_step=ws.get("at_step") if shift else None,
                              shift_dir_deg=ws.get("wind_dir_deg", 45),
                              shift_speed_ms=ws.get("wind_speed_ms"))
    return out


# ------------------------------------------------------------------ one run
class _Delayed:
    """Wrap a policy so units only respond after the dispatch delay."""
    def __init__(self, policy, delay: int):
        self.policy, self.delay, self.busy = policy, delay, set()
        self.name = policy.name

    def plan(self, t, grid, weather, units, types):
        if t < self.delay:
            return []
        self.policy.busy = self.busy
        return self.policy.plan(t, grid, weather, units, types)


def _arrival_layers(grid0: GridState, weather: list[Weather], seed: int, sc: dict) -> dict | None:
    """Optional ML arrival-time layers (fireline.model.arrival) from this seed's ignition cells."""
    try:
        from fireline.model.arrival import arrival_layers_json, arrival_map
        g = tw.ignite(grid0, seed=seed, burn_steps=int(sc.get("burn_steps", 3)))
        for k in range(1, int(sc.get("ignitions", 1))):
            g = tw.ignite(g, seed=seed * 1000 + k, burn_steps=int(sc.get("burn_steps", 3)))
        ys, xs = (g.state == CellState.BURNING).nonzero()
        cells = [(int(x), int(y)) for x, y in zip(xs, ys)]
        maps = arrival_map(grid0, weather[:36], n_runs=50, horizon_steps=36, seed=seed, ignitions=cells)
        return {**arrival_layers_json(maps), "n_runs": 50, "horizon_min": 360,
                "ignitions": [list(c) for c in cells]}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def run_one(scenario: str, grid0: GridState, weather: list[Weather], seed: int, sc: dict,
            types: dict[str, UnitType], fleet: dict[str, int], high_risk: np.ndarray,
            ref_unburnt_hr: int | None = None, run_id: str = "run") -> tuple[RunResult, GridState]:
    _, run, sim_name = get_sim()
    n_steps = int(sc.get("n_steps", 72))
    g = tw.ignite(grid0, seed=seed, burn_steps=int(sc.get("burn_steps", 3)))
    for k in range(1, int(sc.get("ignitions", 1))):
        g = tw.ignite(g, seed=seed * 1000 + k, burn_steps=int(sc.get("burn_steps", 3)))
    for x, y in sc.get("no_go_cells") or []:
        g.travel_cost[y, x] = np.inf
    units = make_fleet(g, types, fleet) if scenario != "no_intervention" else []
    ctl = UnitController(units, types)
    policy = None
    if scenario == "baseline_greedy":
        policy = GreedyPolicy()
    elif scenario == "optimised":
        policy = OptimisedPolicy(seed=seed, **(sc.get("optimiser") or {}))
    hook = ctl.hook(_Delayed(policy, int(sc.get("dispatch_delay_steps", 0))) if policy else None)
    final = {}

    def capture(t, grid, w):
        final["g"] = grid
        return grid
    states = run(g, weather, n_steps, seed=seed, hooks=[hook, capture])
    gfin = final.get("g", g)
    gfin.state = states[-1].copy()
    m = metrics(states, ctl, high_risk, ref_unburnt_hr)
    meta = {"sim": sim_name, "n_steps": n_steps}
    if isinstance(policy, OptimisedPolicy):
        meta["replans"] = policy.replans
    frames = ctl.frames
    res = RunResult(run_id=run_id, scenario=scenario, seed=seed, frames=frames, metrics=m, meta=meta)
    return res, gfin


def metrics(states: list[np.ndarray], ctl: UnitController, high_risk: np.ndarray,
            ref_unburnt_hr: int | None) -> dict[str, float]:
    last = states[-1]
    burned = np.isin(last, [CellState.BURNING, CellState.BURNT])
    out_t = next((i for i, s in enumerate(states) if i > 0 and not (s == CellState.BURNING).any()), None)
    unburnt_hr = int((high_risk & ~burned).sum())
    m = {
        "burned_area_ha": float(burned.sum() * CELL_HA),
        "containment_time_min": float((out_t if out_t is not None else len(states) - 1) * DT_MIN),
        "contained": float(out_t is not None),
        **ctl.totals(),
        "cells_saved_high_risk": float(unburnt_hr - ref_unburnt_hr) if ref_unburnt_hr is not None else 0.0,
        "actions": float(len(ctl.events)),
    }
    return m


# ------------------------------------------------------------------ monte carlo
def ci95(x: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    m = float(x.mean())
    if len(x) < 2 or x.std() == 0:
        return m, m, m
    h = float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return m, m - h, m + h


def evaluate(world: str = "test", raw: str | None = None, n_seeds: int | None = None,
             run: str = "demo", out_root: str = "runs", shift: bool = False,
             scenario_cfg: Path | None = None, units_cfg: Path | None = None,
             replay_seed: int = 0, quiet: bool = False) -> dict[str, Any]:
    sc = load_yaml("scenario.yaml", scenario_cfg)
    ucfg = load_yaml("units.yaml", units_cfg)
    types = unit_types_from_cfg(ucfg)
    fleet = ucfg.get("fleet") or {"ground_crew": 2, "engine": 2, "dozer": 1, "air_tanker": 1}
    n_seeds = int(n_seeds or sc.get("n_seeds", 30))
    grid0, series = load_world(world, raw)
    hr_score = grid0.ignition_prob * grid0.value * grid0.burnable
    high_risk = hr_score >= np.quantile(hr_score[grid0.burnable], sc.get("high_risk_quantile", 0.8))
    high_risk &= grid0.burnable
    out = Path(out_root) / run
    out.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.time()
    arrival = None
    tag = "wind_shift" if shift else "steady"
    for seed in range(n_seeds):
        w = make_weather(sc, int(sc.get("n_steps", 72)), seed, shift, series)
        ref = None
        for scen in ("no_intervention", "baseline_greedy", "optimised"):
            res, gfin = run_one(scen, grid0, w, seed, sc, types, fleet, high_risk, ref,
                                run_id=f"{run}_{tag}_{scen}_{seed}")
            if scen == "no_intervention":
                burned = np.isin(gfin.state, [1, 2])
                ref = int((high_risk & ~burned).sum())
            rows.append({"seed": seed, "scenario": scen, "weather": tag, **res.metrics})
            if seed == replay_seed:
                rep = replay_to_json({"world": world, "weather": tag}, grid0, res)
                if scen == "no_intervention":
                    arrival = _arrival_layers(grid0, w, seed, sc)
                if arrival is not None:
                    rep["grid_static"]["arrival"] = arrival
                rep["meta"]["high_risk_cells"] = int(high_risk.sum())
                suffix = "" if not shift else "_wind_shift"
                (out / f"replay_{scen}{suffix}.json").write_text(json.dumps(rep))
        if not quiet:
            print(f"[{tag}] seed {seed + 1}/{n_seeds} done ({time.time() - t0:.1f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"metrics_{tag}.csv", index=False)
    summary: dict[str, Any] = {"weather": tag, "n_seeds": n_seeds, "world": world,
                               "seconds": round(time.time() - t0, 1), "scenarios": {}}
    for scen, d in df.groupby("scenario"):
        summary["scenarios"][scen] = {k: dict(zip(("mean", "lo", "hi"), ci95(d[k])))
                                      for k in (*METRIC_KEYS, "contained")}
    # paired difference optimised - baseline (same seeds)
    b = df[df.scenario == "baseline_greedy"].set_index("seed")
    o = df[df.scenario == "optimised"].set_index("seed")
    summary["paired_opt_minus_base"] = {k: dict(zip(("mean", "lo", "hi"), ci95(o[k] - b[k])))
                                        for k in METRIC_KEYS}
    (out / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2))
    if not shift and (out / "replay_optimised.json").exists():
        (out / "replay.json").write_text((out / "replay_optimised.json").read_text())
    return summary


def format_table(summary: dict) -> str:
    lines = [f"weather={summary['weather']}  n={summary['n_seeds']}  ({summary['seconds']} s)",
             f"{'scenario':<17}" + "".join(f"{k:>26}" for k in METRIC_KEYS)]
    for scen in ("no_intervention", "baseline_greedy", "optimised"):
        s = summary["scenarios"].get(scen)
        if s:
            lines.append(f"{scen:<17}" + "".join(
                f"{s[k]['mean']:>12.1f} [{s[k]['lo']:>5.1f},{s[k]['hi']:>6.1f}]" for k in METRIC_KEYS))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="test", choices=["test", "raw"])
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--n-seeds", type=int, default=None)
    ap.add_argument("--run", default="demo")
    ap.add_argument("--no-shift", action="store_true", help="skip the wind-shift scenario")
    a = ap.parse_args()
    s = evaluate(a.world, a.raw, a.n_seeds, a.run)
    print(format_table(s))
    if not a.no_shift:
        s2 = evaluate(a.world, a.raw, a.n_seeds, a.run, shift=True)
        print(format_table(s2))


if __name__ == "__main__":
    main()
