"""Apply the trained model to the real 64x64 grid from data/processed/.

Read-only with respect to fireline.data: loads the canonical GridState saved by
ingest, restores optional history layers from features.csv, builds a real
WeatherSeries from weather_10min.csv, and calls `predict`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fireline.contracts import DT_MIN, GRID_N, GridState, Weather
from fireline.model.bundle import ARTIFACT_DIR
from fireline.model.inference import predict

PROCESSED = Path("data/processed")
GRID_NPZ = PROCESSED / "grid.npz"
FEATURES_CSV = PROCESSED / "features.csv"
WEATHER_CSV = PROCESSED / "weather_10min.csv"
REPORT = Path("runs/model_report/real_predict.json")


def load_real_grid() -> GridState:
    """Canonical GridState from the processed NPZ (no raw columns handled here)."""
    with np.load(GRID_NPZ) as z:
        kw = {k: z[k].copy() for k in z.files}
    grid = GridState(**kw)
    if FEATURES_CSV.exists():
        try:
            f = pd.read_csv(FEATURES_CSV)
            for name in ("dist_to_past_fire_m", "hist_burn_freq"):
                if name in f.columns:
                    grid.meta[name] = f[name].to_numpy(np.float32).reshape(grid.shape)
        except Exception:  # pragma: no cover - optional enhancement
            pass
    grid.validate()
    return grid


def load_real_weather_series(start_utc: str | None = None, n_steps: int = 36) -> list[Weather]:
    """n_steps consecutive 10-min Weather objects from the processed weather table."""
    w = pd.read_csv(WEATHER_CSV)
    t = pd.to_datetime(w["time_utc"], utc=True)
    if start_utc is not None:
        start = pd.Timestamp(start_utc)
        if start.tzinfo is None:
            start = start.tz_localize("UTC")
        pos = int(t.searchsorted(start))  # pandas handles the timestamp unit (ns/us)
        pos = int(np.clip(pos, 0, max(0, len(w) - n_steps)))
    else:
        pos = 0
    out: list[Weather] = []
    for i, row in enumerate(w.iloc[pos:pos + n_steps].itertuples(index=False)):
        out.append(Weather(
            wind_speed_ms=float(row.wind_speed_ms), wind_dir_deg=float(row.wind_dir_deg),
            temp_c=float(row.temp_c), rh_pct=float(row.rh_pct), rain_mm=float(row.rain_mm),
            t_min=i * DT_MIN,
            timestamp_utc=pd.Timestamp(row.time_utc).isoformat(),
        ))
    return out


def apply_to_real_grid(*, seed: int = 0, n_steps: int = 36, n_seeds: int = 8,
                       start_utc: str | None = "2026-04-16T08:00:00Z",
                       model_path: Path = ARTIFACT_DIR,
                       out_path: Path | None = None) -> dict[str, Any]:
    """Run `predict` on the real grid and write a small JSON summary to runs/."""
    grid = load_real_grid()
    weather = load_real_weather_series(start_utc, n_steps)
    risk = predict(grid, weather, seed=seed, n_seeds=n_seeds, model_path=model_path)
    summary = {
        "grid": list(grid.shape), "burnable_cells": int(grid.burnable.sum()),
        "weather_start": weather[0].timestamp_utc if weather else None,
        "weather_steps": len(weather), "model_path": str(model_path),
        "ignition_prob": _stats(risk.ignition_prob),
        "burn_prob_1h": _stats(risk.burn_prob_1h),
        "burn_prob_3h": _stats(risk.burn_prob_3h),
        "burn_prob_6h": _stats(risk.burn_prob_6h),
        "vulnerability": _stats(risk.vulnerability),
        "top_zones": risk.top_zones,
    }
    path = out_path or REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2))
    return summary


def _stats(a: np.ndarray) -> dict[str, float]:
    return {"min": float(a.min()), "mean": float(a.mean()),
            "p95": float(np.percentile(a, 95)), "max": float(a.max())}


if __name__ == "__main__":  # smoke run (<20 s)
    s = apply_to_real_grid(n_seeds=3)
    print(f"real predict ok: grid={s['grid']}, burnable={s['burnable_cells']}, "
          f"ign mean={s['ignition_prob']['mean']:.3f}, "
          f"burn6 mean={s['burn_prob_6h']['mean']:.3f}, zones={len(s['top_zones'])}")
