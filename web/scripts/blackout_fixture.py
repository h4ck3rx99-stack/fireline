"""Deterministic synthetic fixtures for the Blackout tab (schema = fireline.blackout.contract.DASHBOARD_SCHEMA).

    python web/scripts/blackout_fixture.py [--out runs/blackout_fixture]

Writes dashboard_CAL01.json, dashboard_BLIND01.json, dashboard_BLIND02.json with "fixture": true.
Numbers are made up (an anisotropic arrival-time field turned into probabilities); they only exercise the UI.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

N = 64
CUTOFFS = (18, 30, 42, 54, 66)
SOURCES = ("DRONE_A", "DRONE_B", "SAT_A", "GROUND_A")
SCENARIOS = {"CAL01": (270.0, 4.5, 1), "BLIND01": (225.0, 6.0, 2), "BLIND02": (315.0, 5.0, 3)}  # wind_from, speed, seed
TARGETS = ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6")


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def _terrain(rng):
    yy, xx = np.mgrid[0:N, 0:N].astype(float)
    elev = 900 + 120 * np.sin(xx / 11.0) + 90 * np.cos(yy / 9.0) + 2.0 * rng.normal(size=(N, N))
    cover = np.where(rng.random((N, N)) < 0.18, 1, 0) + np.where(rng.random((N, N)) < 0.1, 2, 0)
    cover = np.clip(cover, 0, 2)
    rock = ((xx - 12) ** 2 + (yy - 48) ** 2 < 30) | ((xx - 52) ** 2 + (yy - 14) ** 2 < 22) | (np.abs(xx - yy - 10) < 1.2) & (xx > 40)
    cover[rock] = 3
    return elev, cover, (cover != 3)


def _arrival(wind_from, speed, burnable, rng):
    """Step at which each cell ignites (inf for non-burnable); fire starts at (31, 31) at step 0."""
    yy, xx = np.mgrid[0:N, 0:N].astype(float)
    dx, dy = xx - 31, yy - 31
    to = math.radians((wind_from + 180) % 360)
    ux, uy = math.sin(to), -math.cos(to)             # unit vector the wind blows towards (y grows south)
    along = dx * ux + dy * uy
    across = -dx * uy + dy * ux
    k = 1 + 0.16 * speed
    dist = np.sqrt((np.where(along > 0, along / k, along * 1.4)) ** 2 + across ** 2)
    t = dist / 0.42 + 2.0 * rng.normal(size=(N, N)).cumsum(0).cumsum(1) / (N * 3)
    t = np.where(burnable, t, np.inf)
    return t


def _r(a, d=3):
    return np.round(np.nan_to_num(a, posinf=0.0), d).tolist()


def build(scenario_id: str) -> dict:
    wind_from, speed, seed = SCENARIOS[scenario_id]
    rng = np.random.default_rng(seed)
    elev, cover, burnable = _terrain(rng)
    T = _arrival(wind_from, speed, burnable, rng)
    burn_len = 7.0
    units = [{"unit_id": f"U{i + 1}", "x": x, "y": y} for i, (x, y) in enumerate([(0, 0), (63, 0), (0, 63), (63, 63), (31, 4), (4, 31)])]
    cps = []
    for c in CUTOFFS:
        w = 2.2 + 0.05 * c                                 # growing uncertainty about timing
        ok = np.isfinite(T)
        z = lambda s: _sig((s - T) / w) * ok
        aff = z(c)
        burning = aff * _sig((T + burn_len - c) / 1.5)
        new3 = np.clip(z(c + 3) - aff, 0, 1)
        new6 = np.clip(z(c + 6) - aff, 0, 1)
        unc = np.sqrt(np.clip(aff * (1 - aff), 0, 1)) * ok
        pk = []
        for i in range(34 + int(rng.integers(0, 8))):
            x, y = int(rng.integers(0, N)), int(rng.integers(0, N))
            if i % 3 == 0 and np.isfinite(T[y, x]):          # bias some packets to the front
                x = int(np.clip(31 + (x - 31) * 0.4, 0, N - 1)); y = int(np.clip(31 + (y - 31) * 0.4, 0, N - 1))
            src = SOURCES[int(rng.integers(0, 4))]
            age = int(rng.integers(0, 4 if src == "GROUND_A" else (13 if src == "SAT_A" else 8)))
            truth = float(aff[y, x] > 0.5) * float(np.clip(0.55 + 0.4 * rng.random(), 0, 1))
            val = float(np.clip(truth + 0.12 * rng.normal(), 0, 1))
            wgt = float(np.clip(0.9 - 0.045 * age - (0.35 if src == "DRONE_B" else 0) + 0.1 * rng.normal(), 0, 1))
            if rng.random() < 0.12: wgt = 0.0                  # dropped by the filter
            pk.append({"x": x, "y": y, "source_id": src, "value": round(val, 3), "age_steps": age, "weight": round(wgt, 3)})
        spd = float(np.clip(speed + 0.8 * rng.normal(), 0.5, 15)); frm = float((wind_from + 6 * rng.normal()) % 360)
        front = np.argwhere((aff > 0.4) & (aff < 0.7))
        cps.append({
            "cutoff_step": c, "packets": pk, "wind": {"speed_ms": round(spd, 2), "from_deg": round(frm, 1)},
            "p_burning_now": _r(burning), "p_affected_now": _r(aff), "p_new_affected_3": _r(new3), "p_new_affected_6": _r(new6),
            "uncertainty": _r(unc),
            "plan": {"optimised": _plan(units, front, rng, True), "greedy": _plan(units, front, rng, False)},
        })
    out = {
        "scenario_id": scenario_id, "fixture": True,
        "terrain": {"burnable": burnable.astype(int).tolist(), "elevation_m": np.round(elev, 1).tolist(), "land_cover": cover.tolist()},
        "units": units, "checkpoints": cps, "scores": None,
        "containment": {
            "greedy": {"burned_area_ha": 412.0, "containment_time_min": 540, "resources_used": 31, "total_travel_km": 96.2},
            "optimised": {"burned_area_ha": 338.0, "containment_time_min": 470, "resources_used": 26, "total_travel_km": 71.4}},
    }
    if scenario_id == "CAL01":
        out["scores"] = {t: {str(c): {"brier": round(0.03 + 0.012 * i + 0.002 * j, 4), "logloss": round(0.14 + 0.05 * i + 0.01 * j, 4),
                                      "auc": round(0.97 - 0.035 * i - 0.004 * j, 4)} for j, c in enumerate(CUTOFFS)}
                         for i, t in enumerate(TARGETS)}
    return out


def _plan(units, front, rng, smart):
    acts = []
    for k, u in enumerate(units):
        if len(front) == 0:
            continue
        py, px = front[int(rng.integers(0, len(front)))] if not smart else front[(k * len(front)) // len(units)]
        acts.append({"unit_id": u["unit_id"], "action": "firebreak" if smart and k % 2 == 0 else ("wet_line" if smart else "direct_attack"), "x": int(px), "y": int(py)})
    return acts


def write_all(out_dir) -> list[Path]:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for sid in SCENARIOS:
        p = out_dir / f"dashboard_{sid}.json"
        p.write_text(json.dumps(build(sid), separators=(",", ":")), encoding="utf-8"); paths.append(p)
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="runs/blackout_fixture")
    for p in write_all(ap.parse_args().out):
        print(p, p.stat().st_size // 1024, "KB")
