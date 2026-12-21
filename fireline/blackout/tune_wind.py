"""Time-boxed test of staleness-widened per-particle wind (physics r3) on the step-54 weakness.

CAL01 leave-one-checkpoint-out ONLY. For each held-out checkpoint k: sensor fitted without k;
the wind config is chosen by mean raw Brier (sum over targets) on the OTHER checkpoints; the
official calibrator (original + LOCO tail cap/ceiling) is fitted on the others; k is scored.
"before" = feature off through the identical procedure.
KEEP RULE (fixed before running): keep only if checkpoint 54's mean-over-targets Brier improves
and no other checkpoint's mean-over-targets Brier worsens by more than 2% (relative).

python -m fireline.blackout.tune_wind
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import itertools
import json

import numpy as np
import pandas as pd

from fireline.blackout import pipeline, score
from fireline.blackout.contract import TARGETS
from fireline.blackout.stagecal import TailCap

BURN = {18: 6.0, 30: 6.0, 42: 4.0, 54: 4.0, 66: 6.0}   # chosen LOCO by the pipeline (run 3)
OFF = {}
CONFIGS = [OFF] + [{"stale_after_steps": n, "stale_dir_sigma_deg": d, "stale_speed_sigma": 0.2,
                    "shift_prob": sp}
                   for n, d, sp in itertools.product((2, 4), (30.0, 60.0), (0.0, 0.15))]
TOL = 0.02


def _fold(k: int) -> list[dict]:
    data = pipeline.load("data/raw_twist")
    kernel = pipeline.fit_kernel(data)
    sensor = pipeline.fit_sensor(data, exclude=(k,))
    cuts = pipeline.cutoffs_for(data, "CAL01")
    others = [c for c in cuts if c != k]
    mask = data.terrain.burnable.astype(bool)
    truths = {c: score.truth_grids(data.truth, c) for c in cuts}
    base = pipeline._with_burn(pipeline.Config(), BURN[k])
    raw = {}
    for i, conf in enumerate(CONFIGS):
        cfg = pipeline.Config(base.n_particles, base.seed, base.horizons,
                              {**base.pf_kwargs, **conf})
        raw[i] = {c: pipeline.filter_predict(data, "CAL01", c, kernel, sensor, cfg)[0]
                  for c in cuts}
    rows = []
    for label, cand in (("before", [0]), ("after", list(range(len(CONFIGS))))):
        best = min(cand, key=lambda i: np.mean([pipeline._total_brier(raw[i][c], truths[c], mask)
                                                for c in others]))
        cal = pipeline._calibrate([raw[best][c] for c in others], [truths[c] for c in others],
                                  raw[best][k], mask)
        cal_others = [pipeline._calibrate([raw[best][c2] for c2 in others],
                                          [truths[c2] for c2 in others], raw[best][c], mask)
                      for c in others]
        cal = TailCap().fit(cal_others, [truths[c] for c in others], mask).apply(cal)
        for t, s in score.score_checkpoint(cal, truths[k], mask).items():
            rows.append({"variant": label, "cutoff": k, "target": t, "config": best, **s})
    return rows


def main() -> None:
    with ProcessPoolExecutor(5) as ex:
        rows = [r for rs in ex.map(_fold, (18, 30, 42, 54, 66)) for r in rs]
    df = pd.DataFrame(rows)
    out = pipeline.OUT_DIR / "wind_uncertainty_loco.csv"
    df.to_csv(out, index=False)
    m = df.groupby(["variant", "cutoff"])[["brier", "auc"]].mean().unstack(0)
    print(df.pivot_table(index=["target", "cutoff"], columns="variant",
                         values=["brier", "auc"]).round(4).to_string())
    print(m.round(4).to_string())
    print("configs chosen (after):", df[df.variant == "after"].groupby("cutoff")["config"].first()
          .map(lambda i: CONFIGS[i]).to_dict())
    b, a = m["brier"]["before"], m["brier"]["after"]
    keep = a[54] < b[54] and all(a[c] <= b[c] * (1 + TOL) for c in b.index if c != 54)
    print("KEEP" if keep else "REVERT", {int(c): (round(b[c], 4), round(a[c], 4)) for c in b.index})
    (pipeline.OUT_DIR / "wind_uncertainty_verdict.json").write_text(json.dumps(
        {"keep": bool(keep), "mean_brier_before": {int(c): float(b[c]) for c in b.index},
         "mean_brier_after": {int(c): float(a[c]) for c in a.index},
         "rule": "keep iff cp54 mean Brier improves and no other cp worsens > 2% relative"},
        indent=1))


if __name__ == "__main__":
    main()
