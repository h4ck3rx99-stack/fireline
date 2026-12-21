"""Commander r3 training rows: deployment-heavy, optimiser-beats-greedy runs only.

Differences from the r2 builder (``dataset.py``):
- each (weather, fleet, seed) config runs baseline_greedy AND optimised on identical seeds and
  initial conditions; the config is kept only if optimised burned strictly less area;
- weather includes explicit mid-run wind-shift variants as well as recorded windows;
- every step is captured, then "no action" rows are down-sampled to ~15% of the output;
- completion is strict JSON, no prose: {"assignments":[{"unit","action","target_cell":[x,y]}]}.
Seeds start at 2000 so they never overlap r2 training (0-7), the RESULTS table (0-29) or the
50-situation held-out test (1000-1001).
"""
from __future__ import annotations

import argparse
import copy
import csv
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from fireline.adaption.dataset import _fleet_variants, _safe_json, _weather_variants
from fireline.agents.summary import situation_summary
from fireline.eval import runner

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "runs" / "adaption_training_r3.csv"
SEED_START = 2000
NO_ACTION_SHARE = 0.15
COLUMNS = ["prompt", "completion", "provenance", "seed", "weather_variant", "fleet_variant",
           "step", "opt_burned_ha", "greedy_burned_ha"]


def strict_completion(labels: list[dict[str, Any]]) -> str:
    """Optimiser plan -> strict JSON assignments (no reason/priority prose)."""
    return _safe_json({"assignments": [
        {"unit": a["unit"], "action": a["action"],
         "target_cell": [int(a["target_xy"][0]), int(a["target_xy"][1])]}
        for a in labels]})


_WORLD: dict[str, Any] = {}


def _world(world: str, raw_dir: str) -> dict[str, Any]:
    if _WORLD.get("key") == (world, raw_dir):
        return _WORLD
    grid0, series = runner.load_world(world, raw_dir if world == "raw" else None, seed=0)
    scenario = runner.load_yaml("scenario.yaml")
    scenario["n_steps"] = int(scenario.get("n_steps", 72))
    unit_cfg = runner.load_yaml("units.yaml")
    types = runner.unit_types_from_cfg(unit_cfg)
    base_fleet = unit_cfg.get("fleet") or {"ground_crew": 2, "engine": 2,
                                             "dozer": 1, "air_tanker": 1}
    hr_score = grid0.ignition_prob * grid0.value * grid0.burnable
    high_risk = hr_score >= np.quantile(hr_score[grid0.burnable],
                                       scenario.get("high_risk_quantile", 0.8))
    high_risk &= grid0.burnable
    variants = [(name, cfg, ser, False) for name, cfg, ser in
                _weather_variants(scenario, series, scenario["n_steps"])
                if name != "seeded_shift"]
    fixed = copy.deepcopy(scenario)
    fixed.setdefault("weather", {})["source"] = "fixed"
    variants += [("fixed_steady", fixed, None, False), ("fixed_wind_shift", fixed, None, True)]
    _WORLD.clear()
    _WORLD.update(key=(world, raw_dir), grid0=grid0, scenario=scenario, types=types,
                  fleets=_fleet_variants(base_fleet), high_risk=high_risk, variants=variants)
    return _WORLD


def configs(world: str = "raw", raw_dir: str = "data/raw") -> list[tuple[int, int]]:
    w = _world(world, raw_dir)
    return [(vi, fi) for vi in range(len(w["variants"])) for fi in range(len(w["fleets"]))]


def run_config(job: tuple[str, str, int, int, int]) -> dict[str, Any]:
    """One (weather, fleet, seed): greedy + optimised; captured rows only if optimised wins."""
    world, raw_dir, vi, fi, seed = job
    w = _world(world, raw_dir)
    name, cfg, series, shift = w["variants"][vi]
    fleet_name, fleet = w["fleets"][fi]
    n_steps = w["scenario"]["n_steps"]
    weather = runner.make_weather(cfg, n_steps, seed, shift=shift, series=series)
    greedy, _ = runner.run_one("baseline_greedy", w["grid0"], weather, seed, cfg, w["types"],
                               fleet, w["high_risk"], run_id=f"r3_g_{name}_{fleet_name}_{seed}")
    captured: list[dict[str, Any]] = []
    original = runner.OptimisedPolicy

    class Capturing(original):
        def plan(self, t, grid, current_weather, units, unit_types):
            actions = super().plan(t, grid, current_weather, units, unit_types)
            burned_ha = float(np.isin(grid.state, (1, 2)).sum() * 0.01)
            summary = situation_summary(t, grid, current_weather, units, unit_types,
                                        plan=actions,
                                        prev_burned_ha=getattr(self, "_prev_ha", None),
                                        p_arrive=self._p_arrive)
            labels = summary.pop("assignments")
            captured.append({"step": t, "prompt": _safe_json(summary),
                             "completion": strict_completion(labels),
                             "n_assign": len(labels)})
            self._prev_ha = burned_ha
            return actions

    runner.OptimisedPolicy = Capturing
    try:
        opt, _ = runner.run_one("optimised", w["grid0"], weather, seed, cfg, w["types"], fleet,
                                w["high_risk"], run_id=f"r3_o_{name}_{fleet_name}_{seed}")
    finally:
        runner.OptimisedPolicy = original
    g_ha, o_ha = float(greedy.metrics["burned_area_ha"]), float(opt.metrics["burned_area_ha"])
    kept = o_ha < g_ha
    rows = [{"prompt": c["prompt"], "completion": c["completion"],
             "provenance": "r3_optimised_beats_greedy", "seed": str(seed),
             "weather_variant": name, "fleet_variant": fleet_name, "step": str(c["step"]),
             "opt_burned_ha": f"{o_ha:.1f}", "greedy_burned_ha": f"{g_ha:.1f}",
             "_n_assign": c["n_assign"]} for c in captured] if kept else []
    return {"kept": kept, "rows": rows, "opt_ha": o_ha, "greedy_ha": g_ha}


def balance(rows: list[dict[str, Any]], n_rows: int, no_action_share: float = NO_ACTION_SHARE,
            seed: int = 0) -> list[dict[str, Any]]:
    """Keep deployment rows (up to the target) plus a sampled ~share of no-action rows."""
    rng = random.Random(seed)
    action = [r for r in rows if r["_n_assign"] > 0]
    idle = [r for r in rows if r["_n_assign"] == 0]
    n_action = min(len(action), round(n_rows * (1 - no_action_share)))
    n_idle = min(len(idle), round(n_action * no_action_share / (1 - no_action_share)))
    out = rng.sample(action, n_action) + rng.sample(idle, n_idle)
    rng.shuffle(out)
    return out


def build(path: Path = DEFAULT_CSV, n_rows: int = 4000, world: str = "raw",
          raw_dir: str = "data/raw", max_seeds: int = 400, workers: int = 6,
          verbose: bool = True) -> dict[str, Any]:
    cfgs = configs(world, raw_dir)
    target_action = round(n_rows * (1 - NO_ACTION_SHARE))
    pool_rows: list[dict[str, Any]] = []
    n_runs = n_kept = 0
    started = time.time()
    seed = SEED_START
    with ProcessPoolExecutor(max_workers=workers) as ex:
        while seed < SEED_START + max_seeds:
            batch = [(world, raw_dir, vi, fi, s) for s in range(seed, seed + 4)
                     for vi, fi in cfgs]
            seed += 4
            for res in ex.map(run_config, batch):
                n_runs += 1
                n_kept += res["kept"]
                pool_rows.extend(res["rows"])
            n_action = sum(r["_n_assign"] > 0 for r in pool_rows)
            if verbose:
                print(f"seeds<{seed}: runs {n_runs}, opt beat greedy {n_kept}, "
                      f"deployment rows {n_action}/{target_action} "
                      f"({time.time() - started:.0f}s)", flush=True)
            if n_action >= target_action:
                break
    rows = balance(pool_rows, n_rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    stats = {"rows": len(rows), "deployment_rows": sum(r["_n_assign"] > 0 for r in rows),
             "no_action_rows": sum(r["_n_assign"] == 0 for r in rows),
             "runs": n_runs, "configs_kept_opt_beats_greedy": n_kept,
             "seeds": [SEED_START, seed - 1],
             "weather_variants": sorted({r["weather_variant"] for r in rows}),
             "csv": str(path)}
    path.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rows", type=int, default=4000)
    ap.add_argument("--world", default="raw")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--max-seeds", type=int, default=400)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=DEFAULT_CSV)
    ap.add_argument("--smoke", action="store_true", help="tiny test-world build (<20 s)")
    a = ap.parse_args()
    if a.smoke:
        out = ROOT / "runs" / "adaption_training_r3_smoke.csv"
        print(json.dumps(build(out, n_rows=20, world="test", max_seeds=4, workers=2), indent=2))
        return
    print(json.dumps(build(a.out, a.rows, a.world, a.raw, a.max_seeds, a.workers), indent=2))


if __name__ == "__main__":
    main()
