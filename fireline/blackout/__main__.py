"""python -m fireline.blackout --raw data/raw_twist   (offline, one command)

Writes outputs/blackout/: predictions_{CAL01,BLIND01,BLIND02}.csv, scores_CAL01_loco.csv,
containment.json, dashboard_<scenario>.json; and the Blackout section of docs/RESULTS.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from fireline.blackout import containment, pipeline
from fireline.blackout.contract import BURNING, BURNT, TARGETS, available

RESULTS = pipeline.ROOT / "docs" / "RESULTS.md"
MARK_A, MARK_B = "<!-- BLACKOUT:BEGIN -->", "<!-- BLACKOUT:END -->"


def _grid(a) -> list:
    return np.round(np.asarray(a, float), 4).tolist()


def _packets(data, scen: str, cutoff: int, sensor=None) -> list[dict]:
    th = available(data.thermal, scen, cutoff)
    th = th[th["event_step"] >= cutoff - 6]                      # recent hour, for display
    out = []
    for r in th.itertuples(index=False):
        out.append({"x": int(r.x), "y": int(r.y), "source_id": str(r.source_id),
                    "value": round(float(r.value), 3), "age_steps": int(cutoff - r.event_step),
                    "weight": round(6.0 / (6.0 + max(0, int(cutoff - r.event_step))), 3)})  # sensor age decay
    return out


def _uncertainty(post) -> np.ndarray:
    aff = np.isin(post.states, (BURNING, BURNT)).astype(float)
    w = np.asarray(post.weights, float)[:, None, None]
    m = (aff * w).sum(0)
    return np.sqrt(np.clip(m - m * m, 0, None))


def dashboard(data, scen: str, preds: dict, posts: dict, cont: dict | None,
              scores=None) -> dict:
    from fireline.blackout.baselines import _mean_wind
    ter = data.terrain
    cps = []
    for c in sorted(preds):
        we = available(data.weather, scen, c)
        sp, d = _mean_wind(pipeline.wind_fn_for(we)(c))
        cp = {"cutoff_step": c, "packets": _packets(data, scen, c),
              "wind": {"speed_ms": round(sp, 2), "from_deg": round(d, 1)},
              **{t: _grid(preds[c][t]) for t in TARGETS},
              "uncertainty": _grid(_uncertainty(posts[c])) if c in posts else None,
              "plan": (cont or {}).get(c, {}).get("plans", {})}
        cps.append(cp)
    out = {"scenario_id": scen,
           "terrain": {"burnable": ter.burnable.astype(int).tolist(),
                       "elevation_m": _grid(ter.elevation_m),
                       "land_cover": ter.land_cover.astype(int).tolist()},
           "units": [{"unit_id": r.unit_id, "x": r.start_xy[0], "y": r.start_xy[1]}
                     for r in data.resources],
           "checkpoints": cps,
           # UI reads a flat {policy: {metric: mean}}: use the earliest evaluated cutoff;
           # full mean/CI per cutoff stays in containment_by_cutoff.
           "containment": ({p: {k: v[0] for k, v in m.items()}
                            for p, m in cont[min(cont)]["summary"].items()} if cont else {}),
           "containment_cutoff": min(cont) if cont else None,
           "containment_by_cutoff": {str(c): v["summary"] for c, v in (cont or {}).items()}}
    if scores is not None:
        s = scores[scores["model"] == "filter_calibrated"]
        out["scores"] = {t: {str(int(r.cutoff)): {"brier": r.brier, "logloss": r.logloss,
                                                  "auc": None if np.isnan(r.auc) else r.auc}
                             for r in s[s["target"] == t].itertuples()} for t in TARGETS}
    return out


def results_md(summary, scores, cont_all: dict, cleaning: dict, elapsed: float) -> str:
    lines = [MARK_A, "## THE BLACKOUT (twist): state estimation + 30/60-min forecast", "",
             "CAL01 scored leave-one-checkpoint-out (sensor model and calibrator never see the "
             "scored checkpoint's truth). Burnable cells only. Hard rule enforced: only packets "
             "with available_step <= cutoff (poison test in fireline/blackout/test_blackout.py).",
             "", "### CAL01 mean over 5 checkpoints (lower Brier / log loss is better)", "",
             "| target | model | Brier | log loss | AUC |", "|---|---|---|---|---|"]
    for r in summary.itertuples():
        lines.append(f"| {r.target} | {r.model} | {r.brier:.4f} | {r.logloss:.4f} | "
                     f"{r.auc:.3f} |")
    lines += ["", "### CAL01 per checkpoint (filter, calibrated)", "",
              "| target | cutoff | Brier | log loss | AUC | positives |",
              "|---|---|---|---|---|---|"]
    s = scores[scores["model"] == "filter_calibrated"].sort_values(["target", "cutoff"])
    for r in s.itertuples():
        lines.append(f"| {r.target} | {r.cutoff} | {r.brier:.4f} | {r.logloss:.4f} | "
                     f"{r.auc:.3f} | {r.positives} |")
    lines += ["", "### Containment on BLIND scenarios (6 resources.csv units; posterior "
              "samples; mean [95% CI])", "",
              "| scenario | cutoff | policy | burned ha | containment min | travel km |",
              "|---|---|---|---|---|---|"]
    for scen, by_cut in cont_all.items():
        for c, v in sorted(by_cut.items()):
            for pol, m in v["summary"].items():
                b, ct, tr = m["burned_area_ha"], m["containment_time_min"], m["total_travel_km"]
                lines.append(f"| {scen} | {c} | {pol} | {b[0]:.0f} [{b[1]:.0f}, {b[2]:.0f}] | "
                             f"{ct[0]:.0f} | {tr[0]:.1f} |")
    lines += ["", "### Cleaning (counts per fix)", "", "| fix | count |", "|---|---|"]
    for k, v in cleaning.items():
        if isinstance(v, (int, float)):
            lines.append(f"| {k} | {v} |")
    lines += ["", f"Run: `python -m fireline.blackout --raw data/raw_twist` ({elapsed / 60:.1f} "
              "min, offline).", MARK_B]
    return "\n".join(lines)


def write_results(md: str) -> None:
    text = RESULTS.read_text(encoding="utf-8") if RESULTS.exists() else ""
    if MARK_A in text and MARK_B in text:
        pre, rest = text.split(MARK_A, 1)
        text = pre + md + rest.split(MARK_B, 1)[1]
    else:
        text = text.rstrip() + "\n\n" + md + "\n"
    RESULTS.write_text(text, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="THE BLACKOUT pipeline")
    ap.add_argument("--raw", default="data/raw_twist")
    ap.add_argument("--particles", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--containment-samples", type=int, default=20)
    ap.add_argument("--containment-cutoffs", default="18,42",
                    help="comma list of cutoffs to evaluate containment at ('' to skip)")
    ap.add_argument("--no-results", action="store_true", help="don't touch docs/RESULTS.md")
    a = ap.parse_args()
    t0 = time.time()
    cfg = pipeline.Config(n_particles=a.particles, seed=a.seed)
    res = pipeline.run_all(a.raw, cfg)
    data, out = res["data"], pipeline.OUT_DIR
    cuts = [int(c) for c in a.containment_cutoffs.split(",") if c.strip()]
    cont_all = {}
    for scen, by_cut in res["blind"].items():
        cont_all[scen] = {}
        for c in cuts:
            pred, post = by_cut[c]
            we = available(data.weather, scen, c)
            cont_all[scen][c] = containment.evaluate(
                data.terrain, data.resources, post, pred["p_new_affected_6"],
                pipeline.wind_fn_for(we)(c), n_samples=a.containment_samples, seed=a.seed)
            print(f"[blackout] containment {scen}@{c}: "
                  + ", ".join(f"{p} {m['burned_area_ha'][0]:.0f} ha"
                              for p, m in cont_all[scen][c]["summary"].items()))
        dash = dashboard(data, scen, {c: v[0] for c, v in by_cut.items()},
                         {c: v[1] for c, v in by_cut.items()}, cont_all[scen])
        (out / f"dashboard_{scen}.json").write_text(json.dumps(dash), encoding="utf-8")
    cal_preds = res["calib"]["preds"]
    (out / "dashboard_CAL01.json").write_text(json.dumps(dashboard(
        data, "CAL01", cal_preds, {}, None, res["calib"]["scores"])), encoding="utf-8")
    (out / "containment.json").write_text(json.dumps(
        {s: {str(c): {k: v[k] for k in ("summary", "plans", "n_samples", "horizon_steps",
                                         "wind")} for c, v in bc.items()}
         for s, bc in cont_all.items()}, indent=1), encoding="utf-8")
    if not a.no_results:
        write_results(results_md(res["summary"], res["calib"]["scores"], cont_all,
                                 data.cleaning_report, time.time() - t0))
    print(f"[blackout] all outputs in {out} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
