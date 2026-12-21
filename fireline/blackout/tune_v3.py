"""Tune OptimisedV3 on CAL01 ONLY (never on BLIND), then evaluate once on BLIND01/02.

Selection rule (fixed before running): among configs whose mean travel <= 1.2 x greedy's travel
on the same CAL01 samples, pick the lowest mean burned area (averaged over dispatch steps 0, 18).

python -m fireline.blackout.tune_v3 tune      -> runs/blackout_v3_tuning.json
python -m fireline.blackout.tune_v3 evaluate  -> BLIND v3 vs greedy vs current optimised (n=30)
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import sys
import time

import numpy as np

from fireline.blackout import containment, pipeline
from fireline.blackout.contract import available
from fireline.agents.policies import GreedyPolicy
from fireline.blackout.policy_v3 import OptimisedV3

GRID = {"hysteresis": (0.1, 0.4), "p_thr": (0.02, 0.1),
        "travel_w": (0.25, 0.5, 1.0, 2.0, 4.0), "fb_mult": (0.0, 0.5), "excl_radius": (0, 1)}
STARTS, END, N_TUNE, TRAVEL_CAP = (0, 18), 72, 10, 1.2
_G: dict = {}


def _setup(scen: str):
    data = pipeline.load("data/raw_twist")
    kernel = pipeline.fit_kernel(data)
    sensor = pipeline.fit_sensor(data, exclude=())
    cfg = pipeline._with_burn(pipeline.Config(), 6.0)
    posts = {}
    for s0 in STARTS:
        pred, post = pipeline.filter_predict(data, scen, s0, kernel, sensor, cfg)
        wind = pipeline.wind_fn_for(available(data.weather, scen, s0))(s0)
        posts[s0] = (pred["p_new_affected_6"], post, wind)
    return data, kernel, posts


def _init(scen: str):
    _G["data"], _G["kernel"], _G["posts"] = _setup(scen)


def _eval(args):
    params, n = args
    data, kernel = _G["data"], _G["kernel"]
    out = {}
    for s0, (risk, post, wind) in _G["posts"].items():
        pol = ({"greedy": lambda k: GreedyPolicy()} if params is None else
               {"v3": lambda k: OptimisedV3(**params)})
        r = containment.evaluate(data.terrain, data.resources, post, risk, wind, n_samples=n,
                                 horizon=END - s0, seed=0, kernel=kernel, burn_mean_steps=6.0,
                                 policies=pol)
        rows = next(iter(r["per_sample"].values()))
        out[s0] = {"burned": float(np.mean([x["burned_area_ha"] for x in rows])),
                   "travel": float(np.mean([x["total_travel_km"] for x in rows]))}
    return params, out


def tune(workers: int = 8) -> dict:
    t0 = time.time()
    configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=("CAL01",)) as ex:
        res = list(ex.map(_eval, [(None, N_TUNE)] + [(c, N_TUNE) for c in configs]))
    greedy = res[0][1]
    g_burn = np.mean([greedy[s]["burned"] for s in STARTS])
    g_trav = np.mean([greedy[s]["travel"] for s in STARTS])
    rows = []
    for params, o in res[1:]:
        rows.append({**params, "burned": float(np.mean([o[s]["burned"] for s in STARTS])),
                     "travel": float(np.mean([o[s]["travel"] for s in STARTS])),
                     "by_start": o})
    ok = [r for r in rows if r["travel"] <= TRAVEL_CAP * g_trav]
    best = min(ok, key=lambda r: r["burned"]) if ok else None
    out = {"greedy": {"burned": g_burn, "travel": g_trav, "by_start": greedy},
           "configs": rows, "selected": best, "n_samples": N_TUNE, "rule":
           f"min mean burned s.t. travel <= {TRAVEL_CAP} x greedy (CAL01 only)",
           "seconds": time.time() - t0}
    (pipeline.ROOT / "runs" / "blackout_v3_tuning.json").write_text(json.dumps(out, indent=1))
    return out


MARK_A, MARK_B = "<!-- BLACKOUT-V3:BEGIN -->", "<!-- BLACKOUT-V3:END -->"


def evaluate_blind(n: int = 30) -> dict:
    """ONE evaluation on BLIND01/02 with the CAL01-selected config; same posterior, samples and
    seeds as the published containment table (containment_run)."""
    from fireline.blackout import containment_run as cr
    from fireline.agents.policies import GreedyPolicy, OptimisedPolicy
    tuned = json.loads((pipeline.ROOT / "runs" / "blackout_v3_tuning.json").read_text())
    params = {k: tuned["selected"][k] for k in GRID}
    data = pipeline.load("data/raw_twist")
    kernel = pipeline.fit_kernel(data)
    comp = pipeline.fit_blind_components(data, kernel, pipeline.Config())
    cfg = comp["cfg"]
    burn = cfg.pf_kwargs.get("burn_mean_steps", 6.0)
    res = {}
    for scen in ("BLIND01", "BLIND02"):
        res[scen] = {}
        for s0 in STARTS:
            pred, post = pipeline.filter_predict(data, scen, s0, kernel, comp["sensor"], cfg)
            wind = pipeline.wind_fn_for(available(data.weather, scen, s0))(s0)
            pols = {"no_intervention": None, "greedy": lambda k: GreedyPolicy(),
                    "optimised": lambda k: OptimisedPolicy(seed=k),
                    "optimised_v3": lambda k: OptimisedV3(**params)}
            res[scen][s0] = containment.evaluate(
                data.terrain, data.resources, post, pred["p_new_affected_6"], wind, n_samples=n,
                horizon=END - s0, seed=0, kernel=kernel, burn_mean_steps=burn, policies=pols)
            print(scen, s0, {p: round(m["burned_area_ha"][0]) for p, m in
                             res[scen][s0]["summary"].items()}, flush=True)
    return {"params": params, "tuning": {k: tuned[k] for k in ("greedy", "selected", "rule")},
            "res": res}


def results_md(ev: dict, n: int = 30) -> str:
    from fireline.blackout.containment_run import _paired
    sel, g = ev["tuning"]["selected"], ev["tuning"]["greedy"]
    L = [MARK_A, "### Optimised-v3 (bounded attempt: tuned on CAL01 only, evaluated once on BLIND)",
         "", "v3 = commitment with hysteresis, posterior-value targeting with a probability "
         "threshold, travel penalty, direct attack on flanks/head by default "
         "(fireline/blackout/policy_v3.py). Tuning grid on CAL01 (10 samples, dispatch 0 and "
         f"18): {GRID}. Rule: {ev['tuning']['rule']}. CAL01 greedy {g['burned']:.0f} ha / "
         f"{g['travel']:.1f} km; selected {ev['params']} -> {sel['burned']:.0f} ha / "
         f"{sel['travel']:.1f} km. BLIND evaluated ONCE, n = {n}, same samples/seeds as above.", "",
         "| scenario | dispatch | burned ha: greedy | current optimised | v3 | travel km: greedy | "
         "current | v3 |", "|---|---|---|---|---|---|---|---|"]
    for scen, by in ev["res"].items():
        for s0, r in sorted(by.items()):
            m = r["summary"]
            f = lambda p, k: m[p][k][0]
            L.append(f"| {scen} | {s0} | {f('greedy','burned_area_ha'):.0f} | "
                     f"{f('optimised','burned_area_ha'):.0f} | {f('optimised_v3','burned_area_ha'):.0f} | "
                     f"{f('greedy','total_travel_km'):.1f} | {f('optimised','total_travel_km'):.1f} | "
                     f"{f('optimised_v3','total_travel_km'):.1f} |")
    L += ["", "Paired differences in burned ha (negative = v3 burns less), mean [95% CI]:", "",
          "| scenario | dispatch | v3 - greedy | v3 - current optimised | v3 - no units | "
          "v3 travel - greedy travel (km) |", "|---|---|---|---|---|---|"]
    wins = losses = 0
    for scen, by in ev["res"].items():
        for s0, r in sorted(by.items()):
            a = _paired(r, "greedy", "optimised_v3")
            b = _paired(r, "optimised", "optimised_v3")
            c = _paired(r, "no_intervention", "optimised_v3")
            t = _paired(r, "greedy", "optimised_v3", "total_travel_km")
            wins += a[2] < 0
            losses += a[1] > 0
            L.append(f"| {scen} | {s0} | {a[0]:+.0f} [{a[1]:+.0f}, {a[2]:+.0f}] | "
                     f"{b[0]:+.0f} [{b[1]:+.0f}, {b[2]:+.0f}] | {c[0]:+.0f} [{c[1]:+.0f}, {c[2]:+.0f}] | "
                     f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}] |")
    verdict = ("v3 significantly beats greedy in " + str(wins) + " of 4 rows and loses in "
               + str(losses) + "." if wins and not losses else
               "**v3 is not better than greedy** (no row where it is significantly better without "
               "a significant loss elsewhere). The honest statement above stands: no optimiser "
               "advantage claimed on the Blackout; no further iteration on BLIND results.")
    L += ["", "**Verdict:** " + verdict, MARK_B]
    return "\n".join(L)


if __name__ == "__main__":
    if sys.argv[1:] == ["evaluate"]:
        ev = evaluate_blind()
        md = results_md(ev)
        from fireline.blackout.containment_run import write_results as _w
        path = pipeline.ROOT / "docs" / "RESULTS.md"
        text = path.read_text(encoding="utf-8")
        if MARK_A in text:
            pre, rest = text.split(MARK_A, 1)
            text = pre + md + rest.split(MARK_B, 1)[1]
        else:
            text = text.replace("<!-- BLACKOUT:END -->", md + "\n<!-- BLACKOUT:END -->")
        path.write_text(text, encoding="utf-8")
        (pipeline.OUT_DIR / "v3_blind.json").write_text(json.dumps(
            {"params": ev["params"], "tuning": ev["tuning"],
             "summary": {s: {str(k): v["summary"] for k, v in by.items()}
                         for s, by in ev["res"].items()}}, indent=1, default=float))
        print(md)
    if sys.argv[1:] == ["tune"]:
        o = tune()
        print("greedy CAL01:", round(o["greedy"]["burned"]), "ha,", round(o["greedy"]["travel"], 1), "km")
        for r in sorted(o["configs"], key=lambda r: r["burned"])[:8]:
            print({k: r[k] for k in GRID}, round(r["burned"]), "ha", round(r["travel"], 1), "km")
        print("SELECTED:", o["selected"] and {k: o["selected"][k] for k in (*GRID, "burned", "travel")},
              f"({o['seconds']:.0f}s)")
