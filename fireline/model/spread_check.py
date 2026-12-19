"""FIRMS multi-day spread check: seed sim at day-1 pixels, score day-2 at 375 m.

Replaces the skipped NDWS spread validation. Uses the CANONICAL sim engine when
available (fireline.sim.engine.run), otherwise the model's fallback CA, and
reports that choice explicitly. FIRMS multi-day clusters in the 64x64 grid are
rare (145 in-grid detections in 2018-2026), so weak/absent results are reported
rather than hidden.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fireline.contracts import CellState
from fireline.model.apply import load_real_grid, load_real_weather_series
from fireline.model.loader import FIRES_CSV, load_fires
from fireline.model.spread import fallback_run, load_run_fn

try:  # ROS-tuned physics engine landed in main; report it alongside the fallback.
    from fireline.sim.engine import run as real_sim_run
except Exception:  # pragma: no cover - keeps the module importable before it lands
    real_sim_run = None

REPORT = Path("runs/model_report/spread_check.json")
BUFFER_CELLS = 4          # 375 m footprint / 100 m cell, rounded up
RADIUS_CELLS = 10         # day-1 -> day-2 association radius (1 km)
MAX_CLUSTERS = 10
N_STEPS = 144             # 24 h at 10 min/step


def find_multiday_clusters(
    fires: pd.DataFrame, *, radius_cells: int = RADIUS_CELLS,
    max_gap_days: int = 1,
) -> list[dict[str, Any]]:
    """Day-2 detections with a day-1 detection within `radius_cells` cells."""
    inside = fires[fires["in_grid"]].copy()
    if inside.empty:
        return []
    times = pd.to_datetime(inside["time_utc"], utc=True, errors="coerce")
    inside = inside.dropna(subset=["time_utc"]).copy()
    inside["day"] = times.dt.normalize().reindex(inside.index)
    by_day: dict[pd.Timestamp, pd.DataFrame] = dict(list(inside.groupby("day")))
    out: list[dict[str, Any]] = []
    for day, g1 in sorted(by_day.items()):
        for gap in range(1, max_gap_days + 1):
            next_day = day + pd.Timedelta(days=gap)
            if next_day not in by_day:
                continue
            g2 = by_day[next_day]
            a = g1[["row", "col"]].to_numpy(dtype=np.int64)
            b = g2[["row", "col"]].to_numpy(dtype=np.int64)
            d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
            for j, (_, row2) in enumerate(g2.iterrows()):
                k = int(np.argmin(d[:, j]))
                if d[k, j] > radius_cells:
                    continue
                row1 = g1.iloc[k]
                out.append({
                    "day1": str(day.date()), "day2": str(next_day.date()),
                    "start_utc": pd.Timestamp(row1["time_utc"]).isoformat(),
                    "day1_cell": [int(row1["row"]), int(row1["col"])],
                    "day2_cell": [int(row2["row"]), int(row2["col"])],
                    "distance_cells": round(float(d[k, j]), 2),
                    "day1_detections": int(len(g1)), "day2_detections": int(len(g2)),
                })
    return sorted(out, key=lambda c: (c["distance_cells"], -c["day2_detections"]))


def _buffer(cells: list[tuple[int, int]], shape: tuple[int, int]) -> np.ndarray:
    m = np.zeros(shape, dtype=bool)
    h, w = shape
    for r, c in cells:
        r0, r1 = max(0, r - BUFFER_CELLS), min(h, r + BUFFER_CELLS + 1)
        c0, c1 = max(0, c - BUFFER_CELLS), min(w, c + BUFFER_CELLS + 1)
        m[r0:r1, c0:c1] = True
    return m


def evaluate_cluster(cluster: dict[str, Any], seed: int = 0,
                     run_fn: Any = None, sim_source: str | None = None) -> dict[str, Any]:
    grid = load_real_grid()
    weather = load_real_weather_series(cluster["start_utc"], N_STEPS)
    g = grid.copy()
    g.state[:] = CellState.UNBURNT
    g.burn_steps_left[:] = 0
    r, c = cluster["day1_cell"]
    if g.burnable[r, c]:
        g.state[r, c] = CellState.BURNING
        g.burn_steps_left[r, c] = 3

    if run_fn is None:
        run_fn, source = load_run_fn()
    else:
        source = sim_source or getattr(run_fn, "__module__", "injected")
    try:
        states = run_fn(g, weather, N_STEPS, seed=seed)
    except TypeError:
        states = run_fn(g, weather, N_STEPS, seed)
    sim = np.isin(states[-1], [CellState.BURNING, CellState.BURNT])
    obs = _buffer([tuple(cluster["day2_cell"])], grid.shape)
    inter = int((sim & obs).sum())
    union = int((sim | obs).sum())
    return {**cluster, "sim_source": source, "sim_burned_cells": int(sim.sum()),
            "observed_cells": int(obs.sum()), "intersection": inter,
            "iou": round(inter / max(union, 1), 4),
            "hit_rate": round(inter / max(int(obs.sum()), 1), 4)}


def run_spread_check(*, radius_cells: int = RADIUS_CELLS,
                     max_clusters: int = MAX_CLUSTERS,
                     out_path: Path | None = None) -> dict[str, Any]:
    fires, fsource = load_fires()
    clusters = find_multiday_clusters(fires, radius_cells=radius_cells)
    sims: dict[str, Any] = {"model.fallback_ca": fallback_run}
    if real_sim_run is not None:
        sims["fireline.sim.engine"] = real_sim_run
    else:
        chosen, chosen_name = load_run_fn()
        sims[chosen_name] = chosen

    results: list[dict[str, Any]] = []
    by_sim: dict[str, dict[str, Any]] = {}
    for name, fn in sims.items():
        scores = [evaluate_cluster(c, run_fn=fn, sim_source=name)
                  for c in clusters[:max_clusters]]
        by_sim[name] = {
            "n": len(scores),
            "mean_iou": round(float(np.mean([s["iou"] for s in scores])), 4) if scores else None,
            "mean_hit_rate": round(float(np.mean([s["hit_rate"] for s in scores])), 4) if scores else None,
        }
        for s in scores:
            results.append({k: s[k] for k in ("day1", "day2", "start_utc", "day1_cell",
                                              "day2_cell", "sim_source", "iou", "hit_rate",
                                              "sim_burned_cells", "observed_cells")})

    primary = "fireline.sim.engine" if "fireline.sim.engine" in by_sim else next(iter(by_sim))
    summary = {
        "fires_source": fsource, "in_grid_detections": int(fires["in_grid"].sum()),
        "total_detections": int(len(fires)), "association_radius_cells": radius_cells,
        "buffer_cells": BUFFER_CELLS, "sim_steps": N_STEPS,
        "n_clusters_found": len(clusters), "n_clusters_evaluated": min(max_clusters, len(clusters)),
        "primary_sim": primary,
        "mean_iou": by_sim[primary]["mean_iou"],
        "mean_hit_rate": by_sim[primary]["mean_hit_rate"],
        "by_sim": by_sim, "clusters": results,
        "note": ("FIRMS multi-day clusters are sparse; IoU/hit rate are reported even "
                 "when weak. Both the ROS-tuned physics engine and the model's "
                 "fallback CA are evaluated on the same cluster set."),
    }
    path = out_path or REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":  # smoke run (<20 s)
    s = run_spread_check(max_clusters=3)
    print(f"spread check ok: clusters={s['n_clusters_found']} evaluated={s['n_clusters_evaluated']} "
          f"primary={s['primary_sim']} IoU={s['mean_iou']} hit={s['mean_hit_rate']} | " +
          " ".join(f"{k}: IoU={v['mean_iou']} hit={v['mean_hit_rate']}"
                   for k, v in s["by_sim"].items()))
