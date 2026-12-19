import json

import numpy as np

from fireline import testworld as tw
from fireline.agents.pathing import astar, cost_grid
from fireline.agents.policies import GreedyPolicy, OptimisedPolicy
from fireline.agents.units import UnitController
from fireline.contracts import DEFAULT_UNIT_TYPES, Action, ActionKind, CellState
from fireline.eval import runner as R
from fireline.eval.simfallback import run as fb_run


def test_astar_avoids_burning_and_water():
    g = tw.make_grid(0, "flat")
    g.state[10:50, 30] = CellState.BURNING
    c = cost_grid(g, DEFAULT_UNIT_TYPES["engine"])
    p = astar(c, (20, 30), (40, 30))
    assert p and p[0] == (20, 30) and p[-1] == (40, 30)
    assert all(g.state[y, x] != CellState.BURNING for x, y in p)
    g2 = tw.make_grid(0)  # hills: stream crossable only at bridges
    c2 = cost_grid(g2, DEFAULT_UNIT_TYPES["engine"])
    assert np.isinf(c2[~g2.burnable & (g2.travel_cost >= 1)]).all()


def test_unit_effects_and_cooldown():
    g = tw.make_grid(0, "flat")
    g.state[5, 5] = CellState.BURNING; g.burn_steps_left[5, 5] = 3
    types = dict(DEFAULT_UNIT_TYPES)
    units = tw.make_units(g, {"ground_crew": 1})
    u = units[0]; u.x, u.y = 6, 6
    ctl = UnitController(units, types)
    w = tw.make_weather(1)[0]
    ctl.step(0, g, w, [Action(u.id, ActionKind.DIRECT_ATTACK, (5, 5))])
    assert g.state[5, 5] == CellState.BURNT and u.capacity_left == types["ground_crew"].capacity - 1
    ctl.step(1, g, w, [Action(u.id, ActionKind.FIREBREAK, (7, 7))])
    assert g.state[7, 7] == CellState.SUPPRESSED
    assert ctl.totals()["resources_used"] == 2 * types["ground_crew"].action_cost


def test_units_never_enter_burning():
    g = tw.ignite(tw.make_grid(1), seed=1)
    units = tw.make_units(g)
    ctl = UnitController(units, dict(DEFAULT_UNIT_TYPES))
    pol = GreedyPolicy()
    fb_run(g, tw.make_weather(30, 1), 30, seed=1, hooks=ctl.hook(pol))
    for f in ctl.frames:
        for u in f["units"] if isinstance(f, dict) else f.units:
            assert f.state[u["y"], u["x"]] != CellState.BURNING or u["action"] == "direct_attack"


def test_firebreak_ring_contains_fallback_fire():
    g = tw.make_grid(0, "flat")
    g.state[30:35, 30] = CellState.SUPPRESSED; g.state[30:35, 34] = CellState.SUPPRESSED
    g.state[30, 30:35] = CellState.SUPPRESSED; g.state[34, 30:35] = CellState.SUPPRESSED
    g.state[32, 32] = CellState.BURNING; g.burn_steps_left[32, 32] = 3
    s = fb_run(g, tw.make_weather(40, wind_speed_ms=10), 40, seed=0)[-1]
    assert not np.isin(s[:29, :], [1, 2]).any() and not np.isin(s[36:, :], [1, 2]).any()


def test_optimiser_plans_and_is_deterministic():
    g = tw.ignite(tw.make_grid(0), seed=0)
    for _ in range(3):
        g.state[np.roll(g.state == 1, 1, 0) & g.burnable & (g.state == 0)] = 1
    units = tw.make_units(g)
    w = tw.make_weather(1)[0]
    a1 = OptimisedPolicy(seed=3, members=3, horizon=6).plan(5, g.copy(), w, units, dict(DEFAULT_UNIT_TYPES))
    a2 = OptimisedPolicy(seed=3, members=3, horizon=6).plan(5, g.copy(), w, units, dict(DEFAULT_UNIT_TYPES))
    assert a1 and a1 == a2
    assert len({a.unit_id for a in a1}) == len(a1)


def test_evaluate_smoke(tmp_path):
    s = R.evaluate("test", None, n_seeds=2, run="t", out_root=str(tmp_path), quiet=True)
    assert set(s["scenarios"]) == {"no_intervention", "baseline_greedy", "optimised"}
    rep = json.loads((tmp_path / "t" / "replay.json").read_text())
    assert set(rep) == {"meta", "grid_static", "frames", "metrics"}
    f = rep["frames"][0]
    assert set(f) == {"t", "state", "units", "risk"} and set(f["units"][0]) == {"id", "type", "x", "y", "action"}
    s2 = R.evaluate("test", None, n_seeds=2, run="t", out_root=str(tmp_path), quiet=True)
    assert s2["scenarios"] == s["scenarios"]  # deterministic


def test_situation_summary_json():
    from fireline.agents.summary import situation_summary
    g = tw.ignite(tw.make_grid(0), seed=0)
    units = tw.make_units(g)
    w = tw.make_weather(1)[0]
    acts = [Action(units[0].id, ActionKind.FIREBREAK, (10, 10), priority=1.0, reason="test")]
    s = situation_summary(3, g, w, units, dict(DEFAULT_UNIT_TYPES), acts, prev_burned_ha=0.0)
    json.dumps(s)
    assert s["fire"]["burning_cells"] == 1 and s["wind"]["from"] == "W" and len(s["top_risk_zones"]) <= 5
    assert s["assignments"][0]["zone"] == "A1"


def test_report_table(tmp_path):
    from fireline.eval import report
    R.evaluate("test", None, n_seeds=3, run="r", out_root=str(tmp_path), quiet=True)
    md = report.build("r", str(tmp_path))
    assert "Burned area (ha)" in md and "Paired opt" in md and "±" in md
    assert (tmp_path / "r" / "comparison.md").exists()


def test_replay_has_arrival_layers(tmp_path):
    R.evaluate("test", None, n_seeds=1, run="a", out_root=str(tmp_path), quiet=True)
    rep = json.loads((tmp_path / "a" / "replay_optimised.json").read_text())
    arr = rep["grid_static"].get("arrival")
    assert arr is not None and "error" not in arr, arr
    assert len(arr["p_burn_6h"]) == 64 and len(arr["arrival_min"][0]) == 64
