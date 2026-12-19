"""Calibrate the physics parameters (p_h, c1, c2, a) against observed fires (OWNER: physics).

    python -m fireline.sim.calibrate                 # real FIRMS detections if available, else self-check
    python -m fireline.sim.calibrate --synthetic     # force the synthetic self-check, never edits yaml
    python -m fireline.sim.calibrate --no-write      # score only
    python -m fireline.sim.calibrate --ros           # measure default params vs ROS targets -> runs/calibration.json

Data sources (canonical interfaces only; no raw dataset column names live here):
  * fires:   data/processed/fires.csv with FIRE_COLUMNS, or fireline.data.ingest.load_fires
  * grid:    fireline.data.ingest.load_world  (falls back to testworld for the self-check)
  * weather: fireline.data.ingest.load_weather (falls back to a dry-season afternoon)

Historical fires are FIRMS detections, not perimeters. We turn them into calibration events:
detections on the same UTC day that chain within 2 cells (Chebyshev) form one event; the
earliest detection is the ignition cell; the detection footprint dilated by 1 cell (clipped
to burnable ground) is the observed burned area. If true perimeters / burned-cell masks are ever supplied
(FireEvent.observed), the same search maximises IoU against them directly.

Objective: mean IoU(simulated burned cells, observed burned footprint) over events, with
common random numbers (one fixed sim seed per event) so every parameter trial is compared on
the same weather and noise. Search: staged coordinate search over p_h, c1, c2, a.
Best params are written back to fireline/config/physics.yaml (comments preserved) and the
score + full history to runs/calibration.json.
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from fireline.contracts import FIRE_COLUMNS, DT_MIN, CellState, GridState, Weather
from fireline.sim import engine

__all__ = [
    "FireEvent", "events_from_fires", "synthetic_events", "evaluate", "search",
    "calibrate", "write_param_yaml", "dilate", "erode", "iou", "main",
    "measure_ros", "ros_report", "ROS_TARGETS",
]

REPO = Path(__file__).resolve().parents[2]
DEFAULT_RAW = REPO / "data" / "raw"
DEFAULT_FIRES = REPO / "data" / "processed" / "fires.csv"
DEFAULT_OUT = REPO / "runs" / "calibration.json"

# Ordered around the physically plausible Nilgiris regime (see ROS targets below / HANDOFF).
SEARCH_GRID: dict[str, tuple[float, ...]] = {
    "p_h": (0.012, 0.020, 0.028, 0.038, 0.055, 0.08),
    "c1": (0.25, 0.40, 0.52, 0.62, 0.75, 0.90),
    "c2": (0.45, 0.65, 0.80, 0.95, 1.15),
    "a": (0.0, 0.03, 0.06, 0.09, 0.14),
}

# Dry-season Ooty afternoon, used only when no weather series is available.
DEFAULT_WEATHER = Weather(wind_speed_ms=4.0, wind_dir_deg=270.0, temp_c=26.0, rh_pct=35.0)

# Synthetic ground truth for the self-check: deliberately NOT the shipped defaults, but in the
# same plausible regime, so recovery is a real test.
SYNTHETIC_TRUTH = {"p_h": 0.034, "c1": 0.52, "c2": 0.78, "a": 0.07}

# Rate-of-spread targets for the DEFAULT parameters (requested by the lead; locked by tests).
# 1 cell per 10-min step = 100 m / (1/6 h) = 0.6 km/h.
CELL_KMH = 100.0 / (DT_MIN / 60.0) / 1000.0
ROS_TARGETS: dict[str, Any] = {
    "flat_grass_no_wind_radial_kmh": [0.1, 0.2],
    "flat_grass_5ms_head_kmh": [0.6, 1.2],
    "flat_grass_5ms_backing_kmh_max": 0.1,
    "tree_slower_than_grass": True,
    "hills_seeds_0_4_72steps_5ms_median_ha": [150, 800],
}


# ------------------------------------------------------------------ events
@dataclass
class FireEvent:
    """One observed fire to reproduce from a single ignition cell."""
    name: str
    seed_xy: tuple[int, int]          # (col, row) ignition cell
    observed: np.ndarray              # bool (N, N) observed burned footprint
    n_detections: int                 # FIRMS detections behind the footprint (0 for a perimeter)
    weather: list[Weather]
    steps: int
    date: str | None = None


def _shift(mask: np.ndarray, dr: int, dc: int, fill: bool = False) -> np.ndarray:
    n0, n1 = mask.shape
    p = np.pad(mask, 1, mode="constant", constant_values=fill)
    return p[1 + dr:1 + dr + n0, 1 + dc:1 + dc + n1]


def dilate(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Chebyshev dilation by `radius` cells (8-connected)."""
    out = np.array(mask, dtype=bool, copy=True)
    for _ in range(max(radius, 0)):
        cur = out.copy()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr or dc:
                    out |= _shift(cur, dr, dc, False)
    return out


def erode(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Chebyshev erosion (mask shrinks by `radius` cells)."""
    return ~dilate(~np.asarray(mask, dtype=bool), radius)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    union = int((a | b).sum())
    return float(int((a & b).sum()) / union) if union else 0.0


def _default_weather(steps: int) -> list[Weather]:
    return [DEFAULT_WEATHER] * max(int(steps), 1)


def _label_clusters(cells: np.ndarray, gap: int = 2) -> list[list[tuple[int, int]]]:
    """Single-linkage clusters of (row, col) cells within Chebyshev distance `gap`."""
    pts = [(int(r), int(c)) for r, c in cells]
    index = {p: i for i, p in enumerate(pts)}
    parent = list(range(len(pts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (r, c) in enumerate(pts):
        for dr in range(-gap, gap + 1):
            for dc in range(-gap, gap + 1):
                if dr == 0 and dc == 0:
                    continue
                j = index.get((r + dr, c + dc))
                if j is not None and j > i:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri
    groups: dict[int, list[tuple[int, int]]] = {}
    for i, p in enumerate(pts):
        groups.setdefault(find(i), []).append(p)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def events_from_fires(
    fires: pd.DataFrame,
    grid: GridState,
    weather: Sequence[Weather] | None = None,
    steps: int = 36,
    min_detections: int = 3,
    obs_radius: int = 1,
    max_events: int = 3,
    gap: int = 2,
    weather_for: Callable[[str | None], Sequence[Weather] | None] | None = None,
    weather_steps: int = 36,
) -> tuple[list[FireEvent], list[str]]:
    """Build calibration events from canonical FIRMS detections (FIRE_COLUMNS).

    Returns (events, notes). `weather` is the series used when `weather_for` is None or
    returns None. `weather_for(date)` may return a date-specific series.
    """
    notes: list[str] = []
    n = grid.shape[0]
    df = fires.copy()
    missing = [c for c in FIRE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"fires table is missing canonical FIRE_COLUMNS: {missing}")
    if "in_grid" in df.columns:
        df = df[df["in_grid"].astype(bool)]
    df = df[(df["row"] >= 0) & (df["row"] < n) & (df["col"] >= 0) & (df["col"] < n)].copy()
    if df.empty:
        return [], ["no in-grid FIRMS detections"]
    df["row"] = df["row"].astype(int)
    df["col"] = df["col"].astype(int)
    t = pd.to_datetime(df["time_utc"], utc=True, errors="coerce")
    df["_t"] = t
    df["_date"] = t.dt.strftime("%Y-%m-%d").fillna("unknown")
    df["_conf"] = pd.to_numeric(df.get("confidence", 0.0), errors="coerce").fillna(0.0)
    df["_frp"] = pd.to_numeric(df.get("frp", 0.0), errors="coerce").fillna(0.0)

    events: list[FireEvent] = []
    for date, day in df.groupby("_date", sort=True):
        cells = np.array(sorted(set(zip(day["row"], day["col"]))), dtype=int)
        rowscols = list(zip(day["row"].astype(int), day["col"].astype(int)))
        for k, members in enumerate(_label_clusters(cells, gap=gap)):
            member_set = set(members)
            sub = day[[rc in member_set for rc in rowscols]]
            if len(sub) < min_detections:
                continue
            # ignition = earliest detection; ties: higher confidence, then FRP
            order = sub.sort_values(
                ["_t", "_conf", "_frp"], ascending=[True, False, False], na_position="last"
            )
            seed_row, seed_col = int(order.iloc[0]["row"]), int(order.iloc[0]["col"])
            foot = np.zeros((n, n), dtype=bool)
            for r, c in members:
                foot[r, c] = True
            observed = dilate(foot, obs_radius) & grid.burnable
            w_series: Sequence[Weather] | None = None
            if weather_for is not None and date != "unknown":
                try:
                    w_series = weather_for(date)
                except Exception as exc:  # date-specific weather is best-effort
                    notes.append(f"weather_for({date}) failed: {exc}")
            if w_series is None:
                w_series = weather
            if w_series is None:
                w_series = _default_weather(weather_steps)
            events.append(FireEvent(
                name=f"{date}_{k}", seed_xy=(seed_col, seed_row), observed=observed,
                n_detections=int(len(sub)), weather=list(w_series)[:max(steps, 1)] or _default_weather(steps),
                steps=int(steps), date=str(date),
            ))
    events.sort(key=lambda e: -e.n_detections)
    if len(events) > max_events:
        notes.append(f"kept the {max_events} largest of {len(events)} events")
        events = events[:max_events]
    return events, notes


def synthetic_events(
    grid: GridState | None = None,
    steps: int = 36,
    n_events: int = 2,
    seed: int = 0,
    det_frac: float = 0.35,
    truth: Mapping[str, float] | None = None,
    weather: Sequence[Weather] | None = None,
) -> tuple[list[FireEvent], dict[str, float]]:
    """Ground-truth fired spread -> sparse, perimeter-biased FIRMS-like detections.

    Used when no real detections/perimeters exist (and by the tests). Observed footprint =
    detections dilated by 1 cell; the sim that produced the truth uses a different seed.
    """
    from fireline import testworld as tw

    grid = tw.make_grid(0, "hills") if grid is None else grid
    truth_p = dict(SYNTHETIC_TRUTH if truth is None else truth)
    weather = list(tw.make_weather(steps, seed=0, wind_speed_ms=5.0, wind_dir_deg=250.0)
                   if weather is None else weather)
    n = grid.shape[0]
    # interior, burnable, fully burnable 3x3 neighbourhood: robust ignition cells
    safe = grid.burnable.copy()
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            safe &= _shift(grid.burnable, dr, dc, False)
    safe[: n // 6] = safe[-n // 6:] = safe[:, : n // 6] = safe[:, -n // 6:] = False
    cand = np.argwhere(safe)
    order = np.lexsort((cand[:, 1], cand[:, 0])) if len(cand) else np.array([], int)
    cand = cand[order]
    picks: list[tuple[int, int]] = []
    if len(cand):
        idx = np.linspace(0, len(cand) - 1, num=min(len(cand), 8)).round().astype(int)
        for i in idx:
            r, c = int(cand[i][0]), int(cand[i][1])
            if all(abs(r - pr) + abs(c - pc) > n // 5 for pr, pc in picks):
                picks.append((r, c))
    events: list[FireEvent] = []
    for k, (r, c) in enumerate(picks):
        if len(events) >= n_events:
            break
        truth_mask = simulate(grid, (c, r), weather, steps, truth_p, seed=9000 + k)
        if int(truth_mask.sum()) < 25:
            continue
        rng = np.random.default_rng(seed + 100 + k)
        perimeter = truth_mask & ~erode(truth_mask, 1)
        det = (perimeter | (truth_mask & (rng.random(grid.shape) < det_frac))) & grid.burnable
        if int(det.sum()) < 3:
            continue
        events.append(FireEvent(
            name=f"synthetic_{k}", seed_xy=(c, r), observed=dilate(det, 1) & grid.burnable,
            n_detections=int(det.sum()), weather=list(weather)[:steps], steps=int(steps),
        ))
    return events, truth_p


# ------------------------------------------------------------------ simulation & objective
def simulate(grid: GridState, seed_xy: tuple[int, int], weather: Sequence[Weather],
             steps: int, params: Mapping[str, float] | None, seed: int) -> np.ndarray:
    """Burned-cell mask after `steps` from a single ignition, with early stop when the fire
    is out. Returns all-False for an unwinnable seed (non-burnable / outside the grid)."""
    n = grid.shape[0]
    x, y = int(seed_xy[0]), int(seed_xy[1])
    if not (0 <= x < n and 0 <= y < n) or not bool(grid.burnable[y, x]):
        return np.zeros((n, n), dtype=bool)
    g = grid.copy()
    g.state = np.zeros((n, n), dtype=np.int8)
    g.burn_steps_left = np.zeros((n, n), dtype=np.int16)
    g.wetness = np.zeros((n, n), dtype=np.float32)
    g.state[y, x] = CellState.BURNING
    w = list(weather) if weather else _default_weather(steps)
    rng = np.random.default_rng(int(seed))
    for t in range(int(steps)):
        g = engine.step(g, w[t if t < len(w) else -1], rng, params)
        if not (g.state == CellState.BURNING).any():
            break
    return np.isin(g.state, (CellState.BURNING, CellState.BURNT))


def evaluate(events: Sequence[FireEvent], grid: GridState,
             params: Mapping[str, float], seed: int = 20260301) -> dict[str, Any]:
    """Mean IoU over events with common random numbers (seed + 17 * event index)."""
    per_event: list[dict[str, Any]] = []
    for k, ev in enumerate(events):
        sim = simulate(grid, ev.seed_xy, ev.weather, ev.steps, params, seed + 17 * k)
        per_event.append({
            "name": ev.name, "date": ev.date, "seed_xy": list(ev.seed_xy),
            "n_detections": ev.n_detections,
            "observed_cells": int(ev.observed.sum()),
            "sim_cells": int(sim.sum()),
            "iou": round(iou(sim, ev.observed), 5),
        })
    mean_iou = float(np.mean([e["iou"] for e in per_event])) if per_event else 0.0
    return {"mean_iou": round(mean_iou, 5), "events": per_event}


def search(events: Sequence[FireEvent], grid: GridState,
           start_params: Mapping[str, float] | None = None,
           seed: int = 20260301, passes: int = 2,
           grid_spec: Mapping[str, Sequence[float]] | None = None,
           ) -> tuple[dict[str, float], dict[str, Any], list[dict[str, Any]]]:
    """Coordinate search over p_h, c1, c2, a to maximise mean IoU. Deterministic."""
    if not events:
        raise ValueError("no calibration events")
    spec = dict(SEARCH_GRID if grid_spec is None else grid_spec)
    loaded = engine.load_params()
    start = {k: float((start_params or {}).get(k, loaded[k])) for k in engine.CALIBRATION_KEYS}
    best = dict(start)
    best_eval = evaluate(events, grid, best, seed)
    history: list[dict[str, Any]] = [
        {"key": "start", "value": None, "mean_iou": best_eval["mean_iou"]}
    ]
    for _ in range(max(int(passes), 1)):
        improved = False
        for key in engine.CALIBRATION_KEYS:
            if key not in spec:
                continue
            local_val, local_eval = best[key], best_eval
            for v in spec[key]:
                v = float(v)
                if abs(v - best[key]) < 1e-12:
                    continue
                trial = {**best, key: v}
                ev = evaluate(events, grid, trial, seed)
                history.append({"key": key, "value": v, "mean_iou": ev["mean_iou"]})
                if ev["mean_iou"] > local_eval["mean_iou"] + 1e-9:
                    local_val, local_eval = v, ev
            if local_eval["mean_iou"] > best_eval["mean_iou"] + 1e-9:
                best[key], best_eval, improved = local_val, local_eval, True
        if not improved:
            break
    best = {k: round(float(v), 6) for k, v in best.items()}
    return best, best_eval, history


# ------------------------------------------------------------------ yaml write-back
def write_param_yaml(path: Path | str, updates: Mapping[str, float]) -> None:
    """Update `key: value` lines under `params:` in physics.yaml, preserving everything else."""
    path = Path(path)
    if not path.exists():
        base = engine.load_params()
        lines = ["# FIRELINE physics parameters (written by sim/calibrate.py)", "params:"]
        for k in engine.DEFAULT_PARAMS:
            lines.append(f"  {k}: {engine.DEFAULT_PARAMS[k]}")
        text = "\n".join(lines) + "\n"
    else:
        text = path.read_text(encoding="utf-8")
    for key, val in updates.items():
        val_s = f"{float(val):.4g}"
        pat = re.compile(rf"^(  ){re.escape(key)}(\s*):(\s*)([^#\n]*?)(\s*(?:#.*)?)$", re.M)
        if pat.search(text):
            text = pat.sub(lambda m: f"{m.group(1)}{key}{m.group(2)}:{m.group(3)}{val_s}{m.group(5)}", text)
        else:  # key absent: insert after the `params:` line
            text = re.sub(r"^(params:\s*\n)", lambda m: m.group(1) + f"  {key}: {val_s}\n", text, count=1, flags=re.M)
    path.write_text(text, encoding="utf-8", newline="\n")
    got = engine.load_params(path)
    bad = {k: got[k] for k, v in updates.items() if abs(got[k] - float(v)) > 1e-4}
    if bad:
        raise RuntimeError(f"physics.yaml write-back failed for {bad}")


# ------------------------------------------------------------------ data discovery
def _load_real_inputs(raw_dir: Path, fires_path: Path, steps: int,
                      ) -> tuple[GridState | None, pd.DataFrame | None, Any, list[str]]:
    """Best-effort canonical inputs from the data agent. Never raises."""
    notes: list[str] = []
    grid: GridState | None = None
    fires: pd.DataFrame | None = None
    ingest = None
    try:
        ingest = importlib.import_module("fireline.data.ingest")
    except Exception as exc:  # data layer not landed yet
        notes.append(f"fireline.data.ingest unavailable: {type(exc).__name__}: {exc}")
    if fires_path.exists():
        try:
            fires = pd.read_csv(fires_path)
            notes.append(f"fires <- {fires_path}")
        except Exception as exc:
            notes.append(f"could not read {fires_path}: {exc}")
    if ingest is not None:
        if grid is None:
            try:
                grid = ingest.load_world(Path(raw_dir))
                grid.validate()
                notes.append(f"grid <- fireline.data.ingest.load_world({raw_dir})")
            except Exception as exc:
                grid = None
                notes.append(f"load_world failed: {type(exc).__name__}: {exc}")
        if fires is None:
            try:
                fires = ingest.load_fires(Path(raw_dir))
                notes.append("fires <- fireline.data.ingest.load_fires")
            except Exception as exc:
                notes.append(f"load_fires failed: {type(exc).__name__}: {exc}")
    return grid, fires, ingest, notes


def _weather_for(ingest: Any, raw_dir: Path, steps: int,
                 ) -> Callable[[str | None], Sequence[Weather] | None] | None:
    if ingest is None or not hasattr(ingest, "load_weather"):
        return None

    def fetch(date: str | None) -> Sequence[Weather] | None:
        try:
            w = ingest.load_weather(
                Path(raw_dir), start_utc=f"{date}T00:00:00Z" if date else None, n_steps=steps
            )
            w = list(w)
            return w[:steps] if len(w) >= 1 else None
        except Exception:
            return None

    return fetch


# ------------------------------------------------------------------ orchestrator
def calibrate(
    mode: str = "auto",
    raw_dir: Path | str = DEFAULT_RAW,
    fires_path: Path | str = DEFAULT_FIRES,
    physics_path: Path | str = engine.PARAMS_PATH,
    out_path: Path | str = DEFAULT_OUT,
    steps: int = 36,
    max_events: int = 3,
    passes: int = 2,
    seed: int = 20260301,
    write: bool | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run calibration end-to-end and return the report (also written to out_path).

    mode: "auto" (real FIRMS detections if usable, else synthetic self-check),
          "firms" (force real; raises/falls back with a note if unusable), "synthetic".
    write: True/False overrides; default writes physics.yaml only for real FIRMS data.
    """
    t0 = time.perf_counter()
    raw_dir, fires_path = Path(raw_dir), Path(fires_path)
    physics_path, out_path = Path(physics_path), Path(out_path)
    notes: list[str] = []
    grid: GridState | None = None
    events: list[FireEvent] = []
    source = "synthetic_selfcheck"
    grid_kind = "hills"

    if mode != "synthetic":
        grid, fires, ingest, notes = _load_real_inputs(raw_dir, fires_path, steps)
        if grid is not None and fires is not None:
            try:
                events, ev_notes = events_from_fires(
                    fires, grid, weather=None, steps=steps, max_events=max_events,
                    weather_for=_weather_for(ingest, raw_dir, steps), weather_steps=steps,
                )
                notes.extend(ev_notes)
            except Exception as exc:
                notes.append(f"events_from_fires failed: {type(exc).__name__}: {exc}")
            if events:
                source = "firms_detections"
            else:
                notes.append("no usable FIRMS events; falling back to synthetic self-check")
        else:
            notes.append("real grid/fires incomplete; falling back to synthetic self-check")

    truth: dict[str, float] | None = None
    if not events:
        source = "synthetic_selfcheck"
        from fireline import testworld as tw

        grid = tw.make_grid(0, "hills")
        events, truth = synthetic_events(grid=grid, steps=steps, n_events=2)
        grid_kind = str(grid.meta.get("source", "testworld:hills"))

    start_all = engine.load_params(physics_path)
    start = {k: float(start_all[k]) for k in engine.CALIBRATION_KEYS}
    best, best_eval, history = search(events, grid, start, seed=seed, passes=passes)

    should_write = (source == "firms_detections") if write is None else bool(write)
    yaml_updated = False
    if should_write:
        write_param_yaml(physics_path, best)
        engine.reload_params()
        yaml_updated = True

    report: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": source,
        "objective": "mean IoU(simulated burned cells, observed burned footprint); common random numbers",
        "grid": {"shape": list(grid.shape), "kind": grid_kind,
                 "burnable_frac": round(float(grid.burnable.mean()), 4)},
        "n_events": len(events),
        "steps": int(steps), "dt_min": DT_MIN, "seed": int(seed),
        "events": best_eval["events"],
        "score": best_eval["mean_iou"],
        "start_params": start,
        "start_score": history[0]["mean_iou"],
        "best_params": best,
        "improvement": round(best_eval["mean_iou"] - history[0]["mean_iou"], 5),
        "n_evaluations": len(history) - 1,
        "history": history,
        "yaml_updated": yaml_updated,
        "physics_yaml": str(physics_path),
        "notes": notes,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if truth is not None:
        report["synthetic_truth"] = dict(truth)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if verbose:
        print(f"calibration [{source}] events={len(events)} steps={steps}: "
              f"start IoU {report['start_score']:.3f} -> best {report['score']:.3f} "
              f"in {report['n_evaluations']} evals / {report['elapsed_s']:.1f}s")
        print(f"  best params: {best}")
        for e in report["events"]:
            print(f"  {e['name']}: iou {e['iou']:.3f} (obs {e['observed_cells']} cells, sim {e['sim_cells']} cells)")
        print(f"  wrote {out_path}" + (f" and {physics_path}" if yaml_updated else " (physics.yaml unchanged)"))
        for note in notes:
            print(f"  note: {note}")
    return report


# ------------------------------------------------------------------ ROS targets report
def _ros_radial_slope(params: Mapping[str, float] | None, fuel: int | None, seed: int,
                      steps: int = 80, x: int = 32, y: int = 32) -> float:
    """No-wind radial spread rate (cells/step) from mean cardinal burned extent."""
    from fireline import testworld as tw

    g = tw.make_grid(0, "flat")
    if fuel is not None:
        g.fuel_class[:] = int(fuel)
    g.state[y, x] = CellState.BURNING
    g.burn_steps_left[y, x] = 0            # engine gives the fuel class's full duration
    w = tw.make_weather(steps, seed=0, wind_speed_ms=0.0, wind_dir_deg=270.0)
    states = engine.run(g, w, steps, seed=seed, params=params)
    ts = list(range(10, 51))
    rs: list[float] = []
    for t in ts:
        ys, xs = np.nonzero(np.isin(states[t], (CellState.BURNING, CellState.BURNT)))
        if xs.size == 0:
            rs.append(0.0)
            continue
        rs.append(float(np.mean([xs.max() - x, x - xs.min(), ys.max() - y, y - ys.min()])))
    return float(np.polyfit(np.asarray(ts, float), np.asarray(rs, float), 1)[0])


def _ros_wind_rates(params: Mapping[str, float] | None, fuel: int | None, seed: int,
                    steps: int = 60, x: int = 32, y: int = 32) -> tuple[float, float]:
    """(head, backing) spread rates (cells/step) with 5 m/s wind FROM the west."""
    from fireline import testworld as tw

    g = tw.make_grid(0, "flat")
    if fuel is not None:
        g.fuel_class[:] = int(fuel)
    g.state[y, x] = CellState.BURNING
    g.burn_steps_left[y, x] = 0
    w = tw.make_weather(steps, seed=0, wind_speed_ms=5.0, wind_dir_deg=270.0)
    states = engine.run(g, w, steps, seed=seed, params=params)
    head, back = [], []
    for t in range(steps + 1):
        ys, xs = np.nonzero(np.isin(states[t], (CellState.BURNING, CellState.BURNT)))
        head.append(float(xs.max() - x) if xs.size else 0.0)
        back.append(float(x - xs.min()) if xs.size else 0.0)
    return (float(np.polyfit(np.arange(3, 31), np.asarray(head[3:31]), 1)[0]),
            float(np.polyfit(np.arange(10, 61), np.asarray(back[10:61]), 1)[0]))


def measure_ros(params: Mapping[str, float] | None = None, seeds: Sequence[int] = (0, 1, 2, 3, 4),
                hills_steps: int = 72) -> dict[str, Any]:
    """Measure the ROS sanity targets on testworld flat/hills grids (default params if None)."""
    from fireline import testworld as tw
    from fireline.contracts import FuelClass

    seeds = [int(s) for s in seeds]
    grass_nw = [_ros_radial_slope(params, None, s) for s in seeds]
    tree_nw = [_ros_radial_slope(params, int(FuelClass.TREE), s) for s in seeds]
    gw = [_ros_wind_rates(params, None, s) for s in seeds]
    tw_ = [_ros_wind_rates(params, int(FuelClass.TREE), s) for s in seeds]
    ha: list[int] = []
    for s in seeds:
        g = tw.ignite(tw.make_grid(0, "hills"), seed=s)
        w = tw.make_weather(hills_steps, seed=s, wind_speed_ms=5.0)
        states = engine.run(g, w, hills_steps, seed=s, params=params)
        ha.append(int(np.isin(states[-1], (CellState.BURNING, CellState.BURNT)).sum()))
    grass_speed = float(np.mean(grass_nw))
    tree_speed = float(np.mean(tree_nw))
    head = float(np.mean([h for h, _ in gw]))
    back = float(np.mean([b for _, b in gw]))
    tree_head = float(np.mean([h for h, _ in tw_]))
    measured: dict[str, Any] = {
        "seeds": seeds,
        "flat_grass_no_wind_radial_cells_per_step": round(grass_speed, 4),
        "flat_grass_no_wind_radial_kmh": round(grass_speed * CELL_KMH, 4),
        "flat_grass_no_wind_steps_per_cell": round(1.0 / grass_speed, 3) if grass_speed > 0 else None,
        "flat_grass_5ms_head_cells_per_step": round(head, 4),
        "flat_grass_5ms_head_kmh": round(head * CELL_KMH, 4),
        "flat_grass_5ms_backing_cells_per_step": round(back, 4),
        "flat_grass_5ms_backing_kmh": round(back * CELL_KMH, 4),
        "flat_tree_no_wind_radial_cells_per_step": round(tree_speed, 4),
        "flat_tree_no_wind_radial_kmh": round(tree_speed * CELL_KMH, 4),
        "flat_tree_5ms_head_cells_per_step": round(tree_head, 4),
        "flat_tree_5ms_head_kmh": round(tree_head * CELL_KMH, 4),
        "hills_72steps_5ms_ha_by_seed": ha,
        "hills_median_ha": float(np.median(ha)) if ha else 0.0,
        "per_seed": {
            "grass_no_wind_cells_per_step": [round(v, 4) for v in grass_nw],
            "tree_no_wind_cells_per_step": [round(v, 4) for v in tree_nw],
            "grass_5ms_head_cells_per_step": [round(h, 4) for h, _ in gw],
            "grass_5ms_backing_cells_per_step": [round(b, 4) for _, b in gw],
            "tree_5ms_head_cells_per_step": [round(h, 4) for h, _ in tw_],
            "hills_ha": ha,
        },
    }
    g_kmh = measured["flat_grass_no_wind_radial_kmh"]
    h_kmh = measured["flat_grass_5ms_head_kmh"]
    b_kmh = measured["flat_grass_5ms_backing_kmh"]
    t_kmh = measured["flat_tree_no_wind_radial_kmh"]
    med = measured["hills_median_ha"]
    checks = {
        "no_wind_radial_in_range": ROS_TARGETS["flat_grass_no_wind_radial_kmh"][0] <= g_kmh <= ROS_TARGETS["flat_grass_no_wind_radial_kmh"][1],
        "head_in_range": ROS_TARGETS["flat_grass_5ms_head_kmh"][0] - 1e-6 <= h_kmh <= ROS_TARGETS["flat_grass_5ms_head_kmh"][1],
        "backing_below_max": b_kmh < ROS_TARGETS["flat_grass_5ms_backing_kmh_max"],
        "tree_slower_than_grass": (t_kmh < g_kmh) and (tree_head <= head + 1e-9),
        "hills_median_in_range": ROS_TARGETS["hills_seeds_0_4_72steps_5ms_median_ha"][0] <= med <= ROS_TARGETS["hills_seeds_0_4_72steps_5ms_median_ha"][1],
    }
    measured["checks"] = checks
    measured["passed"] = bool(all(checks.values()))
    return measured


def ros_report(physics_path: Path | str = engine.PARAMS_PATH,
               out_path: Path | str = DEFAULT_OUT,
               params: Mapping[str, float] | None = None,
               verbose: bool = True) -> dict[str, Any]:
    """Measure the default (or supplied) params against ROS_TARGETS and write the report."""
    t0 = time.perf_counter()
    physics_path, out_path = Path(physics_path), Path(out_path)
    chosen_all = engine.load_params(physics_path)
    if params is None:
        params = chosen_all
    measured = measure_ros(params)
    chosen_keys = [k for k in chosen_all if k in (
        "p_h", "c1", "c2", "a", "moist_exp", "p_den_scale",
        "p_veg_GRASS", "p_veg_SHRUB", "p_veg_TREE", "p_veg_CROP", "p_veg_WETLAND",
        "burn_steps_GRASS", "burn_steps_SHRUB", "burn_steps_TREE",
        "burn_steps_CROP", "burn_steps_WETLAND",
    )]
    report: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "ros_targets",
        "objective": "default physics params match plausible Nilgiris rate-of-spread and 72-step burned area",
        "params": {k: float(chosen_all[k]) for k in chosen_keys},
        "targets": ROS_TARGETS,
        "cell_kmh": CELL_KMH,
        "measured": measured,
        "passed": measured["passed"],
        "physics_yaml": str(physics_path),
        "notes": [
            "ROS measured from burned extent along the wind axis (flat grass/tree, wind FROM west)",
            "hills = testworld.make_grid(0,'hills'), tw.ignite(seed), 5 m/s wind, 72 steps, 1 cell = 1 ha",
            "no-wind radial and tree/grass rates are means over seeds 0..4",
        ],
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if verbose:
        m = measured
        print(f"ROS targets [{report['source']}] passed={report['passed']}: "
              f"grass nw {m['flat_grass_no_wind_radial_kmh']:.3f} km/h "
              f"({m['flat_grass_no_wind_steps_per_cell']} steps/cell), "
              f"5 m/s head {m['flat_grass_5ms_head_kmh']:.3f} km/h "
              f"backing {m['flat_grass_5ms_backing_kmh']:.3f} km/h, "
              f"tree nw {m['flat_tree_no_wind_radial_kmh']:.3f} km/h, "
              f"hills median {m['hills_median_ha']:.0f} ha {m['hills_72steps_5ms_ha_by_seed']}")
        print(f"  wrote {out_path} ({report['elapsed_s']:.1f}s)")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Calibrate FIRELINE physics params (p_h, c1, c2, a).")
    ap.add_argument("--synthetic", action="store_true", help="force the synthetic self-check")
    ap.add_argument("--ros", action="store_true",
                    help="measure the default params against ROS targets (source: ros_targets)")
    ap.add_argument("--raw", default=str(DEFAULT_RAW))
    ap.add_argument("--fires", default=str(DEFAULT_FIRES))
    ap.add_argument("--physics", default=str(engine.PARAMS_PATH))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--steps", type=int, default=36)
    ap.add_argument("--max-events", type=int, default=3)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20260301)
    ap.add_argument("--write", dest="write", action="store_true", default=None)
    ap.add_argument("--no-write", dest="write", action="store_false")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    if a.ros:
        ros_report(physics_path=a.physics, out_path=a.out, verbose=not a.quiet)
        return 0
    calibrate(
        mode="synthetic" if a.synthetic else "auto", raw_dir=a.raw, fires_path=a.fires,
        physics_path=a.physics, out_path=a.out, steps=a.steps, max_events=a.max_events,
        passes=a.passes, seed=a.seed, write=a.write, verbose=not a.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
