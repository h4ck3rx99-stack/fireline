"""Containment under uncertainty with the 6 given units (core_reference/resources.csv).

At a cutoff we only know the posterior (particles). We sample K particles as plausible "true"
states and run no_intervention / greedy / optimised forward on IDENTICAL samples and seeds.
The optimiser's risk layer is the posterior forecast (p_new_affected_6), so it plans against
expected spread, not one guessed state. Weather after the cutoff is unknown (hard rule): the
last available domain wind is held. Units start at their resources.csv start cells.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from fireline.blackout.baselines import _mean_wind, terrain_to_grid
from fireline.blackout.contract import BURNING, N, Posterior, Resource, Terrain, WindField

SCENARIOS = ("no_intervention", "greedy", "optimised")


def unit_types(resources: list[Resource]):
    from fireline.contracts import ActionKind, UnitType
    acts = (ActionKind.MOVE, ActionKind.FIREBREAK, ActionKind.DIRECT_ATTACK, ActionKind.REFILL)
    return {r.unit_id: UnitType(name=r.unit_id,
                                speed_cells_per_step=r.speed_m_per_min * 10.0 / 100.0,
                                capacity=int(r.capacity_cells), action_cost=1.0,
                                cooldown_steps=int(math.ceil(r.cooldown_min / 10.0)),
                                can_enter_slope_max=35.0, actions=acts)
            for r in resources}


def fleet(resources: list[Resource]):
    from fireline.contracts import Unit
    return [Unit(id=r.unit_id, type=r.unit_id, x=int(r.start_xy[0]), y=int(r.start_xy[1]),
                 capacity_left=int(r.capacity_cells), base=(int(r.start_xy[0]),
                                                            int(r.start_xy[1])))
            for r in resources]


def _grid_from_particle(terrain: Terrain, state: np.ndarray, risk: np.ndarray):
    g = terrain_to_grid(terrain)
    g.state = state.astype(np.int8).copy()
    g.burn_steps_left = np.where(state == BURNING, 2, 0).astype(np.int16)
    g.ignition_prob = np.clip(risk, 0, 1).astype(np.float32)
    g.value = np.ones((N, N), np.float32)
    g.travel_cost = np.ones((N, N), np.float32)
    return g


class _Recording:
    """Wrap a policy to keep the first plan it issues (shown on the dashboard)."""
    def __init__(self, policy):
        self.policy, self.name, self.first = policy, getattr(policy, "name", "policy"), None

    def plan(self, t, grid, weather, units, types):
        acts = self.policy.plan(t, grid, weather, units, types)
        if self.first is None and acts:
            self.first = [{"unit_id": a.unit_id, "action": a.kind.value,
                           "x": int(a.target[0]), "y": int(a.target[1])} for a in acts]
        return acts

    def __getattr__(self, item):
        return getattr(self.policy, item)


def evaluate(terrain: Terrain, resources: list[Resource], post: Posterior,
             risk: np.ndarray, wind_at_cutoff: WindField, n_samples: int = 20,
             horizon: int = 36, seed: int = 0, kernel=None,
             burn_mean_steps: float = 6.0,
             policies: dict[str, Callable[[int], Any] | None] | None = None) -> dict[str, Any]:
    """kernel=None -> original engine (fireline.sim.engine); kernel=SpreadKernel -> the
    learned-kernel dynamics used by the forecast (fireline.sim.particle_filter.kernel_run)."""
    from fireline.agents.policies import GreedyPolicy, OptimisedPolicy
    from fireline.agents.units import UnitController
    from fireline.contracts import Weather
    from fireline.eval.runner import metrics
    from fireline.sim import engine
    speed, from_deg = _mean_wind(wind_at_cutoff)
    weather = [Weather(wind_speed_ms=speed, wind_dir_deg=from_deg, temp_c=25.0, rh_pct=40.0,
                       t_min=(post.cutoff + s) * 10) for s in range(horizon)]
    rng = np.random.default_rng(seed)
    w = np.asarray(post.weights, float)
    picks = rng.choice(len(w), size=n_samples, p=w / w.sum())
    types = unit_types(resources)
    no_hr = np.zeros((N, N), bool)
    if policies is None:
        policies = {"no_intervention": None,
                    "greedy": lambda k: GreedyPolicy(),
                    "optimised": lambda k: OptimisedPolicy(seed=seed * 1000 + k)}
    rows: dict[str, list[dict[str, float]]] = {s: [] for s in policies}
    plans: dict[str, Any] = {}
    for k, pi in enumerate(picks):
        for scen, make in policies.items():
            g = _grid_from_particle(terrain, post.states[pi], risk)
            units = fleet(resources) if make is not None else []
            ctl = UnitController(units, types)
            policy = _Recording(make(k)) if make is not None else None
            hooks = [ctl.hook(policy)] if policy else None
            if kernel is None:
                states = engine.run(g, weather, horizon, seed=seed * 1000 + k, hooks=hooks)
            else:
                from fireline.sim.particle_filter import kernel_run
                states = kernel_run(g, weather, horizon, seed * 1000 + k, kernel, hooks=hooks,
                                    burn_mean_steps=burn_mean_steps)
            rows[scen].append(metrics(states, ctl, no_hr, None))
            if policy is not None and scen not in plans and policy.first:
                plans[scen] = policy.first
    return {"per_sample": rows, "summary": summarise(rows), "plans": plans,
            "n_samples": n_samples, "horizon_steps": horizon, "start_step": post.cutoff,
            "dynamics": "engine" if kernel is None else "learned_kernel",
            "wind": {"speed_ms": speed, "from_deg": from_deg}}


def summarise(rows: dict[str, list[dict[str, float]]]) -> dict[str, dict[str, list[float]]]:
    """mean and 95% CI (t) per metric per scenario."""
    from fireline.eval.runner import ci95
    keys = ("burned_area_ha", "containment_time_min", "contained", "total_travel_km",
            "resources_used")
    return {scen: {k: list(ci95(np.array([r[k] for r in rs]))) for k in keys}
            for scen, rs in rows.items() if rs}
