"""Final comparison table from runs/<run>/metrics_{steady,wind_shift}.csv.

    python -m fireline.eval.report --run real      -> runs/real/comparison.md (+ prints it)

Per weather: mean +/- 95% CI half-width (t, n seeds) for each scenario, % change vs
no_intervention and vs baseline_greedy, and the paired optimised-greedy difference with its CI
(same seeds, so the paired CI is the one that decides significance).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METRICS = [("burned_area_ha", "Burned area (ha)"), ("containment_time_min", "Containment time (min)"),
           ("resources_used", "Resources used"), ("total_travel_km", "Travel (km)")]
SCEN = [("no_intervention", "No intervention"), ("baseline_greedy", "Greedy baseline"),
        ("optimised", "Optimised")]


def _ci(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, float)
    if len(x) < 2 or x.std(ddof=1) == 0:
        return float(x.mean()), 0.0
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def _pct(a: float, b: float) -> str:
    return "n/a" if b == 0 else f"{100 * (a - b) / b:+.1f}%"


def table(df: pd.DataFrame, title: str) -> str:
    n = df.groupby("scenario")["seed"].nunique().min()
    piv = {s: df[df.scenario == s].set_index("seed").sort_index() for s, _ in SCEN}
    out = [f"### {title} (n = {n} seeds per scenario, mean ± 95% CI)", "",
           "| Metric | " + " | ".join(lbl for _, lbl in SCEN) + " | Opt vs none | Opt vs greedy | Paired opt − greedy [95% CI] |",
           "|---|" + "---:|" * (len(SCEN) + 3)]
    for key, label in METRICS:
        cells, means = [], {}
        for s, _ in SCEN:
            m, h = _ci(piv[s][key])
            means[s] = m
            cells.append(f"{m:.1f} ± {h:.1f}")
        d = piv["optimised"][key] - piv["baseline_greedy"][key]
        dm, dh = _ci(d)
        sig = "" if (dm - dh) <= 0 <= (dm + dh) else " *"
        out.append(f"| {label} | " + " | ".join(cells) +
                   f" | {_pct(means['optimised'], means['no_intervention'])}"
                   f" | {_pct(means['optimised'], means['baseline_greedy'])}"
                   f" | {dm:+.1f} [{dm - dh:+.1f}, {dm + dh:+.1f}]{sig} |")
    out += ["", "`*` = paired 95% CI excludes 0. Resources/travel are 0 for no intervention, so % vs none is n/a.", ""]
    return "\n".join(out)


def build(run: str, root: str = "runs") -> str:
    d = Path(root) / run
    parts = [f"## FIRELINE comparison: run `{run}`", ""]
    import json
    sj = d / "summary_steady.json"
    world = json.loads(sj.read_text()).get("world", "?") if sj.exists() else "?"
    parts += [f"**World: `{world}`**" + (" — SYNTHETIC test world, not real data" if world == "test" else ""), ""]
    for tag, title in (("steady", "Steady wind"), ("wind_shift", "Mid-run wind shift (adaptability)")):
        f = d / f"metrics_{tag}.csv"
        if f.exists():
            parts.append(table(pd.read_csv(f), title))
    md = "\n".join(parts)
    (d / "comparison.md").write_text(md, encoding="utf-8")
    return md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="real")
    ap.add_argument("--root", default="runs")
    a = ap.parse_args()
    md = build(a.run, a.root)
    import sys
    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    print(md)


if __name__ == "__main__":
    main()
