"""Blackout sanity checks (pass criteria fixed BEFORE looking at results).

(1) Front vs wind, BLIND01/02 every checkpoint: bearing of (centroid of p_new_affected_6) minus
    (centroid of p_affected_now) vs the downwind bearing (wind FROM + 180) of the domain-mean
    wind available at the cutoff. PASS if |angle| <= 60 deg. Fronts moving < 1 cell are
    reported as WEAK (direction not meaningful), not as pass/fail.
(2) +90 deg wind rotation, CAL01 every checkpoint: add 90 deg to every weather packet's
    wind_from_deg, rerun filter + forecast; the front bearing must rotate by +90 +/- 45 deg.
(3) Calibration of p_new_affected_3 / _6 on CAL01 LOCO predictions (outputs/blackout/
    predictions_CAL01.csv): reliability bins; PASS if every bin with n >= 50 has
    |mean predicted - observed| <= 0.10. ECE reported.
Convention: x east, y north (y_m = y*100 increases north); bearings clockwise from north.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from fireline.blackout import pipeline, score
from fireline.blackout.baselines import _mean_wind
from fireline.blackout.contract import N, available, cell_xy

FRONT_TOL, ROT_TOL, CAL_TOL, MIN_SHIFT = 60.0, 45.0, 0.10, 1.0
BINS = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0001])
MARK_A, MARK_B = "<!-- BLACKOUT-SANITY:BEGIN -->", "<!-- BLACKOUT-SANITY:END -->"


def _centroid(p: np.ndarray) -> np.ndarray | None:
    s = float(p.sum())
    if s < 1e-6:
        return None
    ys, xs = np.mgrid[0:N, 0:N]
    return np.array([(p * xs).sum() / s, (p * ys).sum() / s])


def front_vector(pred: dict) -> tuple[float, float] | None:
    """(bearing deg, shift cells) from affected-now centroid to new-affected-60 centroid."""
    a, b = _centroid(pred["p_affected_now"]), _centroid(pred["p_new_affected_6"])
    if a is None or b is None:
        return None
    dx, dy = b - a
    return float(np.degrees(np.arctan2(dx, dy)) % 360), float(np.hypot(dx, dy))


def ang(a: float, b: float) -> float:
    """Signed smallest angle b - a in (-180, 180]."""
    return float((b - a + 180) % 360 - 180)


def downwind(data, scen: str, cutoff: int) -> tuple[float, float]:
    we = available(data.weather, scen, cutoff)
    sp, frm = _mean_wind(pipeline.wind_fn_for(we)(cutoff))
    return (frm + 180) % 360, sp


def grids_from_csv(path: Path) -> dict[int, dict[str, np.ndarray]]:
    df = pd.read_csv(path)
    xy = np.array([cell_xy(c) for c in df["cell_id"].iloc[:N * N]])
    out = {}
    for c, g in df.groupby("cutoff_step"):
        out[int(c)] = {}
        for t in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6"):
            a = np.zeros((N, N), np.float32)
            a[xy[:, 1], xy[:, 0]] = g[t].to_numpy()
            out[int(c)][t] = a
    return out


def check_front(data, out_dir: Path) -> list[dict]:
    rows = []
    for scen in ("BLIND01", "BLIND02"):
        preds = grids_from_csv(out_dir / f"predictions_{scen}.csv")
        for c, p in sorted(preds.items()):
            dw, sp = downwind(data, scen, c)
            fv = front_vector(p)
            if fv is None:
                rows.append({"scenario": scen, "cutoff": c, "status": "NO FIRE"})
                continue
            bear, shift = fv
            d = ang(dw, bear)
            status = "WEAK" if shift < MIN_SHIFT else ("PASS" if abs(d) <= FRONT_TOL else "FAIL")
            rows.append({"scenario": scen, "cutoff": c, "wind_speed_ms": sp, "downwind_deg": dw,
                         "front_deg": bear, "shift_cells": shift, "diff_deg": d,
                         "status": status})
    return rows


def check_rotation(data, kernel, sensor, cfg) -> list[dict]:
    we = data.weather.copy()
    m = we["scenario_id"] == "CAL01"
    we.loc[m, "wind_from_deg"] = (we.loc[m, "wind_from_deg"] + 90.0) % 360.0
    rot = replace(data, weather=we)
    rows = []
    for c in pipeline.cutoffs_for(data, "CAL01"):
        base, _ = pipeline.filter_predict(data, "CAL01", c, kernel, sensor, cfg)
        turned, _ = pipeline.filter_predict(rot, "CAL01", c, kernel, sensor, cfg)
        f0, f1 = front_vector(base), front_vector(turned)
        if f0 is None or f1 is None:
            rows.append({"cutoff": c, "status": "NO FIRE"})
            continue
        d = ang(f0[0], f1[0])
        weak = min(f0[1], f1[1]) < MIN_SHIFT
        rows.append({"cutoff": c, "front_deg": f0[0], "front_rot_deg": f1[0], "rotation_deg": d,
                     "shift_cells": (f0[1], f1[1]),
                     "status": "WEAK" if weak else ("PASS" if abs(d - 90) <= ROT_TOL else "FAIL")})
    return rows


def check_calibration(data, out_dir: Path) -> dict:
    preds = grids_from_csv(out_dir / "predictions_CAL01.csv")
    mask = data.terrain.burnable.astype(bool)
    res = {}
    for t in ("p_new_affected_3", "p_new_affected_6"):
        p = np.concatenate([preds[c][t][mask] for c in sorted(preds)])
        y = np.concatenate([score.truth_grids(data.truth, c)[t][mask] for c in sorted(preds)])
        idx = np.clip(np.digitize(p, BINS) - 1, 0, len(BINS) - 2)
        bins, ece, worst = [], 0.0, 0.0
        for b in range(len(BINS) - 1):
            sel = idx == b
            n = int(sel.sum())
            if not n:
                continue
            mp, ob = float(p[sel].mean()), float(y[sel].mean())
            ece += n / len(p) * abs(mp - ob)
            if n >= 50:
                worst = max(worst, abs(mp - ob))
            bins.append({"bin": f"{BINS[b]:.2f}-{min(BINS[b + 1], 1):.2f}", "n": n,
                         "mean_pred": mp, "observed": ob})
        res[t] = {"bins": bins, "ece": ece, "worst_gap_n50": worst,
                  "status": "PASS" if worst <= CAL_TOL else "FAIL"}
    return res


def results_md(front, rot, cal) -> str:
    L = [MARK_A, "### Blackout sanity checks (criteria fixed before running)", "",
         f"Front vs wind (BLIND): bearing from the p_affected_now centroid to the "
         f"p_new_affected_6 centroid vs the downwind bearing of the wind available at the "
         f"cutoff; PASS if within {FRONT_TOL:.0f} deg; WEAK if the front moves < {MIN_SHIFT:.0f} "
         "cell. x east, y north; bearings clockwise from north.", "",
         "| scenario | cutoff | wind m/s | downwind deg | front deg | shift cells | diff deg | "
         "result |", "|---|---|---|---|---|---|---|---|"]
    for r in front:
        if "front_deg" in r:
            L.append(f"| {r['scenario']} | {r['cutoff']} | {r['wind_speed_ms']:.1f} | "
                     f"{r['downwind_deg']:.0f} | {r['front_deg']:.0f} | {r['shift_cells']:.2f} | "
                     f"{r['diff_deg']:+.0f} | {r['status']} |")
        else:
            L.append(f"| {r['scenario']} | {r['cutoff']} | | | | | | {r['status']} |")
    L += ["", f"+90 deg wind rotation (CAL01): every weather packet's direction +90 deg; the "
          f"forecast front must rotate +90 +/- {ROT_TOL:.0f} deg.", "",
          "| cutoff | front deg | rotated front deg | rotation deg | shift cells | result |",
          "|---|---|---|---|---|---|"]
    for r in rot:
        if "rotation_deg" in r:
            L.append(f"| {r['cutoff']} | {r['front_deg']:.0f} | {r['front_rot_deg']:.0f} | "
                     f"{r['rotation_deg']:+.0f} | {r['shift_cells'][0]:.2f} / "
                     f"{r['shift_cells'][1]:.2f} | {r['status']} |")
        else:
            L.append(f"| {r['cutoff']} | | | | | {r['status']} |")
    for t, v in cal.items():
        L += ["", f"Calibration {t} (CAL01 LOCO, burnable cells, 5 checkpoints pooled): "
              f"ECE {v['ece']:.4f}, worst gap in bins with n >= 50 = {v['worst_gap_n50']:.3f} "
              f"(PASS if <= {CAL_TOL}) -> **{v['status']}**", "",
              "| bin | n | mean predicted | observed |", "|---|---|---|---|"]
        for b in v["bins"]:
            L.append(f"| {b['bin']} | {b['n']} | {b['mean_pred']:.3f} | {b['observed']:.3f} |")
    L.append(MARK_B)
    return "\n".join(L)


def write_results(md: str, path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if MARK_A in text:
        pre, rest = text.split(MARK_A, 1)
        text = pre + md + rest.split(MARK_B, 1)[1]
    elif "<!-- BLACKOUT:END -->" in text:
        text = text.replace("<!-- BLACKOUT:END -->", md + "\n<!-- BLACKOUT:END -->")
    else:
        text = text.rstrip() + "\n\n" + md + "\n"
    path.write_text(text, encoding="utf-8")


def main() -> None:
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw_twist")
    ap.add_argument("--particles", type=int, default=300)
    a = ap.parse_args()
    data = pipeline.load(a.raw)
    kernel = pipeline.fit_kernel(data)
    sensor = pipeline.fit_sensor(data, exclude=())
    cfg = pipeline._with_burn(pipeline.Config(n_particles=a.particles), 6.0)
    out = pipeline.OUT_DIR
    front = check_front(data, out)
    rot = check_rotation(data, kernel, sensor, cfg)
    cal = check_calibration(data, out)
    (out / "sanity.json").write_text(json.dumps({"front": front, "rotation": rot,
                                                 "calibration": cal}, indent=1, default=float))
    write_results(results_md(front, rot, cal), pipeline.ROOT / "docs" / "RESULTS.md")
    fails = [f"front {r['scenario']}@{r['cutoff']}" for r in front if r["status"] == "FAIL"]
    fails += [f"rotation @{r['cutoff']}" for r in rot if r["status"] == "FAIL"]
    fails += [f"calibration {t}" for t, v in cal.items() if v["status"] == "FAIL"]
    print(results_md(front, rot, cal))
    print("FAILS:", fails or "none")


if __name__ == "__main__":
    main()
