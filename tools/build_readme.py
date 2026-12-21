"""Fill the generated blocks of README.md from docs/RESULTS.md and docs/evidence/ (docs tooling).

python tools/build_readme.py           rewrite the <!-- GEN:name --> blocks
python tools/build_readme.py --check   fail if README differs from its sources, if a linked file
                                       is missing, or if a results-table number is not in RESULTS.md
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
R = (ROOT / "docs" / "RESULTS.md").read_text(encoding="utf-8")
EV = ROOT / "docs" / "evidence"


def ev(name: str) -> dict:
    return json.loads((EV / name).read_text(encoding="utf-8"))


def table(after: str) -> list[dict[str, str]]:
    """First markdown table after a marker line in RESULTS.md, as dicts of cell text."""
    lines = R[R.index(after):].splitlines()
    i = next(n for n, l in enumerate(lines) if l.startswith("|"))
    head = [c.strip() for c in lines[i].strip("|").split("|")]
    out = []
    for l in lines[i + 2:]:
        if not l.startswith("|"):
            break
        out.append(dict(zip(head, (c.strip() for c in l.strip().strip("|").split("|")))))
    return out


def pick(rows: list[dict[str, str]], **kw) -> dict[str, str]:
    kw = {k.replace("_", " "): v for k, v in kw.items()}
    return next(r for r in rows if all(r[k] == v for k, v in kw.items()))


STEADY, SHIFT = table("### Steady wind"), table("### Mid-run wind shift")
CAL = table("### CAL01 mean over 5 checkpoints")
CONT = table("### Blackout containment")
PAIR = table("Paired differences in burned ha (same samples), mean [95% CI]; negative = less")
PCOL = "Paired opt − greedy [95% CI]"
TARGETS = [("p_burning_now", "Burning now"), ("p_affected_now", "Affected now"),
           ("p_new_affected_3", "Newly affected, 30 min"),
           ("p_new_affected_6", "Newly affected, 60 min")]


def cal(target: str, model: str) -> dict[str, str]:
    return next(r for r in CAL if r["target"] == target and r["model"] == model)


def headline() -> str:
    L = ["**Main mission**: 30 paired Monte Carlo seeds, mean ± 95% CI. `*` = paired CI excludes 0.", "",
         "| Weather | Metric | No units | Greedy | Optimised | Optimised − greedy [95% CI] |",
         "|---|---|---:|---:|---:|---:|"]
    for name, t in (("Steady", STEADY), ("Wind shift", SHIFT)):
        for m in ("Burned area (ha)", "Containment time (min)", "Resources used", "Travel (km)"):
            r = next(x for x in t if x["Metric"] == m)
            L.append(f"| {name} | {m} | {r['No intervention']} | {r['Greedy baseline']} | "
                     f"{r['Optimised']} | {r[PCOL]} |")
    L += ["", "**THE BLACKOUT, forecasts**: CAL01, leave-one-checkpoint-out, mean of 5 checkpoints. "
          "Lower Brier is better.", "",
          "| Target | Our filter: Brier | Best baseline: Brier | Our filter: AUC | Best baseline: AUC |",
          "|---|---:|---:|---:|---:|"]
    for t, label in TARGETS:
        f = cal(t, "filter_calibrated_capped")
        b = [cal(t, m) for m in ("baseline_a_latest_reading", "baseline_b_original_sim")]
        L.append(f"| {label} | **{f['Brier']}** | {min((x['Brier'] for x in b), key=float)} | "
                 f"**{f['AUC']}** | {max((x['AUC'] for x in b), key=float)} |")
    L += ["", "**THE BLACKOUT, containment**: burned ha, 30 paired posterior samples, mean [95% CI].", "",
          "| Scenario | Units sent at | No units | Greedy | Optimised | Greedy − no units | "
          "Optimised − greedy |", "|---|---|---:|---:|---:|---:|---:|"]
    for p in PAIR:
        s, d = p["scenario"], p["dispatch step"]
        c = {x["policy"]: x["burned ha"] for x in CONT if x["scenario"] == s and x["dispatch step"] == d}
        L.append(f"| {s} | step {d} | {c['no_intervention']} | {c['greedy']} | {c['optimised']} | "
                 f"{p['greedy - no units']} | {p['optimised - greedy']} |")
    L += ["", "**Where it does not work:** the optimiser has no demonstrated advantage over greedy on the "
          "Blackout, and the filter loses the fire at CAL01 checkpoint 54 (no better than the baselines "
          "there). See [Limitations](docs/TECHNICAL.md#4-limitations)."]
    return "\n".join(L)


def evidence() -> str:
    c, b = ev("cleaning_report.json"), ev("blackout_cleaning_report.json")
    f, m = c["firms_cleaning"], {(x["feature_set"], x["estimator"]): x for x in ev("model_metrics.json")["models"]}
    lgb, lr = m[("new", "lightgbm")], m[("new", "logistic")]
    a = ev("real_event_assimilation.json")["summary"]
    wo, wi = a["without_assimilation"], a["with_assimilation"]
    passed = re.search(r"(\d+) passed", (EV / "pytest_clean_clone.txt").read_text()).group(1)
    skipped = re.search(r"(\d+) skipped", (EV / "pytest_clean_clone.txt").read_text()).group(1)
    s = {k: next(x for x in STEADY if x["Metric"] == k) for k in
         ("Burned area (ha)", "Containment time (min)", "Resources used", "Travel (km)")}
    w = {k: next(x for x in SHIFT if x["Metric"] == k) for k in s}
    B, C, U, T = s
    sig = lambda r: r[PCOL].removesuffix(" *")      # significance is stated in words here
    aucs = " / ".join(cal(t, "filter_calibrated_capped")["AUC"] for t, _ in TARGETS)
    p0 = [p for p in PAIR if p["dispatch step"] == "0"]
    res = "[RESULTS.md](docs/RESULTS.md)"
    tech = "[TECHNICAL.md](docs/TECHNICAL.md)"
    crit = [
        ("Data quality & preprocessing",
         f"FIRMS: {f['raw_rows_total']:,} raw detections → {f['final_rows']:,} after removing "
         f"{f['cross_satellite_duplicates_removed']:,} cross-satellite duplicates and "
         f"{f['low_confidence_detections_removed']:,} low-confidence ones. Blackout thermal: "
         f"{b['thermal.duplicate_rows_removed']:,} duplicates and "
         f"{b['thermal.value_minus_999_dropped'] + b['thermal.value_negative_dropped'] + b['thermal.value_nan_dropped']:,} "
         f"invalid readings removed, {b['thermal.rows_loaded']:,} kept",
         "[cleaning_report.json](docs/evidence/cleaning_report.json), "
         "[blackout_cleaning_report.json](docs/evidence/blackout_cleaning_report.json), "
         "[schema.yaml](fireline/config/schema.yaml)"),
        ("Predictive model performance & validation",
         f"Ignition ROC-AUC {lgb['roc_auc']:.3f} (LightGBM) vs {lr['roc_auc']:.3f} (logistic) under "
         "4-fold spatial-block CV. A month-only seasonality baseline already reaches 0.834, so the "
         "gain beyond seasonality is +0.035; within Feb-May the AUC is 0.740",
         "[model_metrics.json](docs/evidence/model_metrics.json), "
         "[model HANDOFF](fireline/model/HANDOFF.md)"),
        ("Simulation logic accuracy & consistency",
         "Physics tests: wind, slope, moisture, firebreaks, and same seed = same run. Assimilation "
         f"check on one real fire (9 detections, 3 passes): mean IoU {wo['mean_iou']:.2f} → "
         f"{wi['mean_iou']:.2f}, scored right after each update, so it shows the update works, **not** "
         "forecast skill. Unassisted next-day spread on 15 real events is weak: mean IoU 0.265 vs "
         "0.652 for persistence",
         "[test_engine.py](fireline/sim/test_engine.py), "
         "[real_event_assimilation.json](docs/evidence/real_event_assimilation.json), "
         "[physics HANDOFF](fireline/sim/HANDOFF.md)"),
        ("Resource allocation & coordination efficiency",
         f"Optimised vs greedy, burned ha: {sig(s[B])} steady, {sig(w[B])} wind shift, while using "
         f"fewer resources ({sig(s[U])} and {sig(w[U])}). All four are significant", f"{res}, "
         "[policies.py](fireline/agents/policies.py)"),
        ("Total burned area & containment time",
         f"Steady: {s[B]['Optimised']} ha vs {s[B]['Greedy baseline']} greedy; {s[C]['Optimised']} min "
         f"vs {s[C]['Greedy baseline']}. Wind shift: {w[B]['Optimised']} ha vs "
         f"{w[B]['Greedy baseline']}; {w[C]['Optimised']} min vs {w[C]['Greedy baseline']}",
         f"{res}, `python -m fireline.pipeline --raw data/raw --run real`"),
        ("Resource consumption & unit travel distance",
         f"Resources: {s[U]['Opt vs greedy']} steady, {w[U]['Opt vs greedy']} wind shift vs greedy. "
         f"Travel shows no significant difference: {s[T][PCOL]} km and {w[T][PCOL]} km", res),
        ("Adaptability to changing conditions",
         f"Mid-run wind shift: {w[B]['Opt vs greedy']} burned vs greedy. Twist rehearsal with every "
         "column renamed, units changed and 10% of rows dropped: the first run failed and exposed two "
         "bugs; after fixing them, it re-ran in 4m17s with only `schema.yaml` edited. Blackout: two wind shifts per scenario",
         f"{res}, [make_fake_twist.py](tools/make_fake_twist.py), [log.txt](log.txt) (2026-12-19, "
         "rehearsal runs 1 and 2)"),
        ("Functional implementation & technical understanding",
         f"{passed} tests pass offline in a clean clone, 0 fail, {skipped} skipped. Known failures are "
         "documented, not hidden", f"[pytest_clean_clone.txt](docs/evidence/pytest_clean_clone.txt), {tech}"),
    ]
    req = [
        ("Preprocessing", "Unit conversion, de-duplication, imputation, one schema file",
         "[fireline/data/](fireline/data)"),
        ("Predictive modelling", f"Ignition risk (AUC {lgb['roc_auc']:.3f}); learned spread kernel for the "
         "Blackout (AUC 0.833)", "[model HANDOFF](fireline/model/HANDOFF.md)"),
        ("Physics simulation", "Wind-, slope- and moisture-driven cellular automaton, 64 × 64, 100 m, "
         "10 min; 300 steps in about 0.23 s", "[engine.py](fireline/sim/engine.py)"),
        ("Multi-agent coordination", "4 unit types with speed, capacity, cooldown and slope limits; units "
         "never enter burning cells (tested)", "[units.py](fireline/agents/units.py), "
         "[test_agents_eval.py](tests/test_agents_eval.py)"),
        ("Optimisation", f"Look-ahead re-planning: {s[B]['Opt vs greedy']} burned vs greedy (steady)",
         "[policies.py](fireline/agents/policies.py)"),
        ("Visualisation", "Offline dashboard: Live, Compare, Results, Data quality, Blackout",
         "[web/](web), [screenshot](docs/img/compare-tab.png)"),
        ("Evaluation", "30 paired seeds, 95% CIs, no-units and greedy baselines",
         f"{res}, [runner.py](fireline/eval/runner.py)"),
    ]
    obj = [
        ("Reconstruct the hidden wildfire state",
         f"Burning now: Brier {cal('p_burning_now', 'filter_calibrated_capped')['Brier']}; affected now: "
         f"{cal('p_affected_now', 'filter_calibrated_capped')['Brier']} (best baselines "
         f"{cal('p_burning_now', 'baseline_b_original_sim')['Brier']} and "
         f"{cal('p_affected_now', 'baseline_b_original_sim')['Brier']}). Fails at CAL01 checkpoint 54",
         "[particle_filter.py](fireline/sim/particle_filter.py), " + res),
        ("Detect and manage unreliable multi-source data",
         "Per-source reliability learned from CAL01 (burning AUC 0.903 to 0.977); evidence halves at 60 "
         "min of age; `quality_hint` tested and ignored (AUC 0.558)",
         "[blackout_ml.py](fireline/model/blackout_ml.py), [model HANDOFF](fireline/model/HANDOFF.md)"),
        ("Cell-level probabilities; 30/60-min forecasts",
         f"AUC {aucs} (burning / affected / 30 min / 60 min). 40,960 blind rows",
         "[predictions_BLIND01.csv](outputs/blackout/predictions_BLIND01.csv), "
         "[predictions_BLIND02.csv](outputs/blackout/predictions_BLIND02.csv)"),
        ("Optimise containment under uncertainty",
         "Sending units at step 0 saves " + " and ".join(
             f"{p['greedy - no units'].split()[0].lstrip('-')} ha ({p['scenario']})" for p in p0)
         + " with greedy dispatch; at step 18 nothing measurable. The optimiser does not beat greedy here",
         f"{res}, [containment.json](outputs/blackout/containment.json)"),
        ("Rule: only packets available by the checkpoint",
         "Test poisons every later packet; predictions must stay bit-identical",
         "[test_blackout.py](fireline/blackout/test_blackout.py)"),
        ("Rule: core runs offline", "Clean clone with the network blocked: tests, main pipeline and Blackout predictions "
         "ran; blind CSVs were byte-identical",
         f"`FIRELINE_OFFLINE=1`, {tech}"),
    ]
    L = []
    for title, first, rows in (("### Evaluation criteria", "Criterion", crit),
                               ("### Technical requirements", "Requirement", req),
                               ("### Blackout objectives", "Objective or rule", obj)):
        L += [title, "", f"| {first} | Result | Evidence |", "|---|---|---|",
              *(f"| **{x}** | {y} | {z} |" for x, y, z in rows), ""]
    return "\n".join(L).rstrip()


def render(text: str) -> str:
    for name, body in (("headline", headline()), ("evidence", evidence())):
        a, b = f"<!-- GEN:{name} -->", f"<!-- /GEN:{name} -->"
        assert text.count(a) == 1 and text.count(b) == 1, f"README lacks block {name}"
        text = text[:text.index(a) + len(a)] + "\n" + body + "\n" + text[text.index(b):]
    return text


def check(text: str) -> list[str]:
    bad = [] if render(text) == text else ["README generated blocks are stale: run tools/build_readme.py"]
    for link in re.findall(r"\]\(([^)#\s]+)[^)]*\)", text):
        if not link.startswith("http") and not (ROOT / link).exists():
            bad.append(f"missing link target: {link}")
    for line in headline().splitlines():
        if line.startswith("|"):
            for n in re.findall(r"\d+\.\d+|\d{3,}", line):
                if not re.search(rf"(?<![\d.]){re.escape(n)}(?!\d)", R):
                    bad.append(f"headline number not in RESULTS.md: {n}")
    return bad


if __name__ == "__main__":
    src = README.read_text(encoding="utf-8")
    if "--check" in sys.argv:
        problems = check(src)
        print("\n".join(problems) or "README OK: blocks match sources, links resolve, numbers in RESULTS.md")
        sys.exit(bool(problems))
    README.write_text(render(src), encoding="utf-8", newline="\n")
    print("README blocks rebuilt")
