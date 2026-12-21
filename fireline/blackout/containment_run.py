"""Containment on BLIND01/02 with the learned-kernel dynamics, units dispatched at step 0 and at
step 18 (first checkpoint). Both run to step 72 so final burned areas are comparable.
no_intervention / greedy / optimised share identical posterior samples and seeds.

python -m fireline.blackout.containment_run --raw data/raw_twist [--samples 30]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from fireline.blackout import containment, pipeline
from fireline.blackout.contract import available

END_STEP = 72
MARK_A, MARK_B = "<!-- BLACKOUT-CONTAIN:BEGIN -->", "<!-- BLACKOUT-CONTAIN:END -->"


def run(data, kernel, comp, starts=(0, 18), n_samples: int = 30, seed: int = 0,
        log=print) -> dict:
    cfg = comp["cfg"]
    burn = cfg.pf_kwargs.get("burn_mean_steps", 6.0)
    out: dict = {}
    for scen in ("BLIND01", "BLIND02"):
        out[scen] = {}
        for s0 in starts:
            t0 = time.time()
            pred, post = pipeline.filter_predict(data, scen, s0, kernel, comp["sensor"], cfg)
            we = available(data.weather, scen, s0)
            r = containment.evaluate(data.terrain, data.resources, post,
                                     pred["p_new_affected_6"], pipeline.wind_fn_for(we)(s0),
                                     n_samples=n_samples, horizon=END_STEP - s0, seed=seed,
                                     kernel=kernel, burn_mean_steps=burn)
            out[scen][s0] = r
            log(f"[containment] {scen} from step {s0}: " + ", ".join(
                f"{p} {m['burned_area_ha'][0]:.0f} ha" for p, m in r["summary"].items())
                + f" ({time.time() - t0:.0f}s)")
    return out


def _paired(r: dict, a: str, b: str, key: str = "burned_area_ha") -> list[float]:
    """Paired difference b - a (same samples/seeds): mean and 95% CI."""
    import numpy as np
    from fireline.eval.runner import ci95
    d = np.array([y[key] - x[key] for x, y in zip(r["per_sample"][a], r["per_sample"][b])])
    return list(ci95(d))


def results_md(res: dict, n: int) -> str:
    L = [MARK_A, "### Blackout containment (learned-kernel dynamics, 6 resources.csv units)", "",
         f"Units dispatched at step 0 or at step 18 (first checkpoint) from their start cells; "
         f"run to step {END_STEP}. n = {n} posterior samples per row; no-units / greedy / "
         "optimised share identical samples and seeds. Weather after the dispatch step is "
         "unknown (hard rule): last available wind held. Mean [95% CI].", "",
         "| scenario | dispatch step | policy | burned ha | containment min | contained | "
         "travel km | resources |", "|---|---|---|---|---|---|---|---|"]
    for scen, by in res.items():
        for s0, r in sorted(by.items()):
            for pol, m in r["summary"].items():
                b, c, tr = m["burned_area_ha"], m["containment_time_min"], m["total_travel_km"]
                L.append(f"| {scen} | {s0} | {pol} | {b[0]:.0f} [{b[1]:.0f}, {b[2]:.0f}] | "
                         f"{c[0]:.0f} [{c[1]:.0f}, {c[2]:.0f}] | {m['contained'][0]:.2f} | "
                         f"{tr[0]:.1f} [{tr[1]:.1f}, {tr[2]:.1f}] | {m['resources_used'][0]:.0f} |")
    L += ["", "Paired differences in burned ha (same samples), mean [95% CI]; negative = less "
          "burned:", "", "| scenario | dispatch step | greedy - no units | optimised - no units "
          "| optimised - greedy |", "|---|---|---|---|---|"]
    for scen, by in res.items():
        for s0, r in sorted(by.items()):
            cells = [_paired(r, a, b) for a, b in (("no_intervention", "greedy"),
                                                   ("no_intervention", "optimised"),
                                                   ("greedy", "optimised"))]
            L.append(f"| {scen} | {s0} | " + " | ".join(
                f"{m:+.0f} [{lo:+.0f}, {hi:+.0f}]" for m, lo, hi in cells) + " |")
    L.append(MARK_B)
    return "\n".join(L)


def write_results(md: str, path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if MARK_A in text:
        pre, rest = text.split(MARK_A, 1)
        text = pre + md + rest.split(MARK_B, 1)[1]
    else:
        text = text.replace("<!-- BLACKOUT:END -->", md + "\n<!-- BLACKOUT:END -->")
    path.write_text(text, encoding="utf-8")


def update_dashboards(res: dict, out_dir: Path) -> None:
    for scen, by in res.items():
        p = out_dir / f"dashboard_{scen}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        s0 = min(by)
        d["containment"] = {pol: {k: v[0] for k, v in m.items()}
                            for pol, m in by[s0]["summary"].items()}
        d["containment_cutoff"] = s0
        d["containment_dynamics"] = "learned_kernel"
        d["containment_by_cutoff"] = {str(s): r["summary"] for s, r in by.items()}
        for cp in d["checkpoints"]:
            if cp["cutoff_step"] in by:
                cp["plan"] = by[cp["cutoff_step"]]["plans"]
        p.write_text(json.dumps(d), encoding="utf-8")


def save(res: dict, out_dir: Path) -> None:
    keep = ("summary", "plans", "n_samples", "horizon_steps", "start_step", "dynamics", "wind")
    (out_dir / "containment.json").write_text(json.dumps(
        {s: {str(k): {f: v[f] for f in keep if f in v} for k, v in by.items()}
         for s, by in res.items()}, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw_twist")
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--starts", default="0,18")
    a = ap.parse_args()
    data = pipeline.load(a.raw)
    kernel = pipeline.fit_kernel(data)
    comp = pipeline.fit_blind_components(data, kernel, pipeline.Config())
    res = run(data, kernel, comp, tuple(int(s) for s in a.starts.split(",")), a.samples)
    save(res, pipeline.OUT_DIR)
    update_dashboards(res, pipeline.OUT_DIR)
    md = results_md(res, a.samples)
    write_results(md, pipeline.ROOT / "docs" / "RESULTS.md")
    print(md)


if __name__ == "__main__":
    main()
