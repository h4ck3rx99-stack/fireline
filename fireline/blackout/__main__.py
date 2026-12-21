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

from fireline.blackout import containment_run, pipeline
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


def weak_checkpoints_md(scores) -> str:
    """Generated: checkpoints where the official filter is not better than the best baseline on
    Brier, or its AUC < 0.7, for any target."""
    off = "filter_calibrated_capped" if (scores["model"] == "filter_calibrated_capped").any() \
        else "filter_calibrated"
    base = scores[scores["model"].str.startswith("baseline")]
    weak = []
    for (c, t), g in scores[scores["model"] == off].groupby(["cutoff", "target"]):
        r = g.iloc[0]
        b = base[(base.cutoff == c) & (base.target == t)]["brier"].min()
        if r.brier >= b or r.auc < 0.7:
            weak.append(f"{c}: {t} Brier {r.brier:.3f} vs best baseline {b:.3f}, AUC {r.auc:.2f}")
    if not weak:
        return "**Weak checkpoints:** none (filter beats both baselines everywhere, AUC >= 0.7)."
    cps = sorted({w.split(':')[0] for w in weak})
    return ("**Weak checkpoints (CAL01 LOCO):** the filter is not better than the best baseline or "
            "has AUC < 0.7 at checkpoint(s) " + ", ".join(cps) + ": " + "; ".join(weak) +
            ". Diagnosis for checkpoint 54 (run 3, 4 seeds x 2 burn durations): the filter loses "
            "the fire. It estimates 106-1,112 affected cells against 2,060 true, and in the worst "
            "runs 84-92% of particles hold a fire that died early. Stale wind is NOT the cause: "
            "the newest wind packet in the network is 0 steps old at every cutoff. The same test "
            "on BLIND step 54 shows essentially no dead particles and the expected affected area "
            "grows at every checkpoint, but it varies widely by seed (BLIND01 1,369-1,942 cells, "
            "BLIND02 1,006-1,754): treat BLIND step-54 predictions as low-confidence.")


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
    lines += ["", weak_checkpoints_md(scores)]
    lines += ["", "### CAL01 per checkpoint (filter, calibrated)", "",
              "| target | cutoff | Brier | log loss | AUC | positives |",
              "|---|---|---|---|---|---|"]
    s = scores[scores["model"] == "filter_calibrated"].sort_values(["target", "cutoff"])
    for r in s.itertuples():
        lines.append(f"| {r.target} | {r.cutoff} | {r.brier:.4f} | {r.logloss:.4f} | "
                     f"{r.auc:.3f} | {r.positives} |")
    if cont_all:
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


NESTED = ("BLACKOUT-CONTAIN", "BLACKOUT-SANITY", "BLACKOUT-V3", "BLACKOUT-WIND")


def write_results(md: str) -> None:
    text = RESULTS.read_text(encoding="utf-8") if RESULTS.exists() else ""
    # keep nested sections written by containment_run / sanity / tune_v3 across reruns
    for tag in NESTED:
        a, b = f"<!-- {tag}:BEGIN -->", f"<!-- {tag}:END -->"
        if a in text and b in text and a not in md:
            block = a + text.split(a, 1)[1].split(b, 1)[0] + b
            md = md.replace(MARK_B, block + "\n" + MARK_B)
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
    ap.add_argument("--containment-samples", type=int, default=30)
    ap.add_argument("--containment-starts", default="0,18",
                    help="dispatch steps for containment, run to step 72 ('' to skip)")
    ap.add_argument("--no-results", action="store_true", help="don't touch docs/RESULTS.md")
    a = ap.parse_args()
    t0 = time.time()
    cfg = pipeline.Config(n_particles=a.particles, seed=a.seed)
    res = pipeline.run_all(a.raw, cfg)
    data, out = res["data"], pipeline.OUT_DIR
    for scen, by_cut in res["blind"].items():
        dash = dashboard(data, scen, {c: v[0] for c, v in by_cut.items()},
                         {c: v[1] for c, v in by_cut.items()}, None)
        (out / f"dashboard_{scen}.json").write_text(json.dumps(dash), encoding="utf-8")
    cal_preds = res["calib"]["preds"]
    (out / "dashboard_CAL01.json").write_text(json.dumps(dashboard(
        data, "CAL01", cal_preds, {}, None, res["calib"]["scores"])), encoding="utf-8")
    starts = tuple(int(c) for c in a.containment_starts.split(",") if c.strip())
    cont = containment_run.run(data, res["kernel"], res["comp"], starts,
                               a.containment_samples, a.seed) if starts else {}
    if cont:
        containment_run.save(cont, out)
        containment_run.update_dashboards(cont, out)
    if not a.no_results:
        write_results(results_md(res["summary"], res["calib"]["scores"], {},
                                 data.cleaning_report, time.time() - t0))
        if cont:
            containment_run.write_results(containment_run.results_md(cont, a.containment_samples),
                                          RESULTS)
    print(f"[blackout] all outputs in {out} ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
