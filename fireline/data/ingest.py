"""One-command offline ingest: canonical grid, weather, fires and features."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fireline.contracts import Weather
from fireline.data.clean import _report_update, clean_terrain, clean_weather, load_fires
from fireline.data.features import build_features
from fireline.data.grid import load_weather, load_world, resample_weather


def ingest(raw_dir: str | Path = "data/raw", out_dir: str | Path = "data/processed",
           schema_path: str | Path | None = None,
           report_path: str | Path = "runs/cleaning_report.json") -> dict[str, Path]:
    raw, out = Path(raw_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    terrain = clean_terrain(raw, schema_path, report_path)
    weather_hourly = clean_weather(raw, schema_path, report_path)
    grid = load_world(raw, schema_path)
    _report_update(report_path, "fuel_moisture", grid.meta["fuel_moisture_source"])
    wide_npz = raw / "wide" / "wide_terrain.npz"
    fires = load_fires(raw, schema_path, terrain, wide_npz, report_path)
    weather_10min = resample_weather(weather_hourly)
    direction = np.radians(weather_hourly["wind_dir_deg"].to_numpy(float) + 180.0)
    wind_to = float((np.degrees(np.arctan2(np.sin(direction).mean(), np.cos(direction).mean())) + 360) % 360)
    features = build_features(grid, fires, [Weather(0.0, (wind_to + 180) % 360, 0.0, 50.0)])
    paths = {"grid": out / "grid.npz", "weather": out / "weather_10min.csv",
             "fires": out / "fires.csv", "features": out / "features.csv"}
    np.savez_compressed(paths["grid"], **{k: v for k, v in grid.__dict__.items()
                                         if isinstance(v, np.ndarray)})
    weather_10min.to_csv(paths["weather"], index=False)
    fires.to_csv(paths["fires"], index=False)
    features.to_csv(paths["features"], index=False)
    print(f"ingest ok: grid={grid.shape}, weather={len(weather_10min)}, fires={len(fires)}, features={len(features)}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    parser.add_argument("--schema", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=Path("runs/cleaning_report.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        from fireline.testworld import make_fires, make_grid
        g = make_grid(seed=0)
        f = build_features(g, make_fires(g, seed=0))
        print(f"ingest smoke ok: {g.shape}, {len(f)} feature rows")
    else:
        ingest(args.raw, args.out, args.schema, args.report)


if __name__ == "__main__":
    main()
