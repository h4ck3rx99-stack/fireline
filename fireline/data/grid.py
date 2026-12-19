"""Build canonical GridState and 10-minute weather using offline NumPy/pandas."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from fireline.contracts import (CELL_M, DT_MIN, GRID_N, CellState, FuelClass,
                                GridState, Weather)
from fireline.data.clean import clean_terrain, clean_weather, read_schema


def slope_aspect(elevation_m: np.ndarray, cell_m: float = CELL_M) -> tuple[np.ndarray, np.ndarray]:
    dz_drow, dz_dcol = np.gradient(elevation_m.astype(np.float64), cell_m)
    dz_dn, dz_de = -dz_drow, dz_dcol
    slope = np.degrees(np.arctan(np.hypot(dz_de, dz_dn)))
    aspect = (np.degrees(np.arctan2(-dz_de, -dz_dn)) + 360.0) % 360.0
    return slope.astype(np.float32), aspect.astype(np.float32)


def load_world(raw_dir: str | Path, schema_path: str | Path | None = None,
               report_path: str | Path = "runs/cleaning_report.json") -> GridState:
    terrain = clean_terrain(raw_dir, schema_path, report_path)
    schema = read_schema(schema_path)
    h = int(terrain["row"].max()) + 1
    w = int(terrain["col"].max()) + 1
    if (h, w) != (GRID_N, GRID_N):
        raise ValueError(f"simulation terrain must be {GRID_N}x{GRID_N}, got {(h, w)}")
    rr = terrain["row"].to_numpy(int)
    cc = terrain["col"].to_numpy(int)
    elevation = np.full((h, w), np.nan, dtype=np.float32)
    landcover = np.zeros((h, w), dtype=np.int16)
    lat = np.full((h, w), np.nan, dtype=np.float32)
    lon = np.full((h, w), np.nan, dtype=np.float32)
    elevation[rr, cc] = terrain["elevation_m"].to_numpy(np.float32)
    landcover[rr, cc] = terrain["landcover_class"].to_numpy(np.int16)
    lat[rr, cc] = terrain["lat"].to_numpy(np.float32)
    lon[rr, cc] = terrain["lon"].to_numpy(np.float32)
    if np.isnan(elevation).any():
        raise ValueError("terrain input is missing one or more row/col cells")
    mapping = {int(k): int(v) for k, v in schema["fuel_mapping"].items()}
    fuel = np.zeros((h, w), dtype=np.int8)
    for code, canonical in mapping.items():
        fuel[landcover == code] = canonical
    density_table = np.array([schema["fuel_density"][str(i)] for i in range(6)], dtype=np.float32)
    density = density_table[fuel]
    burnable = fuel != FuelClass.NONE
    slope, aspect = slope_aspect(elevation)
    weather = clean_weather(raw_dir, schema_path, report_path)
    moisture_value = float(weather["soil_moisture"].median()) if len(weather) else 0.3
    moisture = np.full((h, w), np.clip(moisture_value, 0, 1), dtype=np.float32)
    moisture[~burnable] = 1.0
    ignition = density * (1.0 - moisture) * (0.5 + 0.5 * slope / max(float(slope.max()), 1e-6))
    if ignition.max() > 0:
        ignition /= ignition.max()
    grid = GridState(elevation_m=elevation, slope_deg=slope, aspect_deg=aspect,
                     fuel_density=density.astype(np.float32), fuel_moisture=moisture,
                     burnable=burnable.astype(bool), state=np.zeros((h, w), np.int8),
                     ignition_prob=np.clip(ignition, 0, 1).astype(np.float32),
                     fuel_class=fuel, lat=lat, lon=lon,
                     meta={"source": "data/raw", "cell_m": CELL_M,
                           "water_mask": (landcover == 80)})
    grid.validate()
    return grid


def resample_weather(df: pd.DataFrame, start_utc: str | None = None,
                     n_steps: int | None = None) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["time_utc", "wind_speed_ms", "wind_dir_deg", "temp_c",
                                     "rh_pct", "rain_mm", "wind_gust_ms", "soil_moisture", "vpd_kpa"])
    source = df.copy().set_index("time_utc").sort_index()
    start = pd.Timestamp(start_utc) if start_utc else source.index.min()
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    else:
        start = start.tz_convert("UTC")
    if n_steps is None:
        end = source.index.max()
        n_steps = max(1, int((end - start).total_seconds() // (DT_MIN * 60)) + 1)
    target = pd.date_range(start=start, periods=n_steps, freq=f"{DT_MIN}min", tz="UTC")
    source_idx = source.index.union(target)
    numeric = ["wind_speed_ms", "temp_c", "rh_pct", "wind_gust_ms", "soil_moisture", "vpd_kpa"]
    out = source.reindex(source_idx).sort_index()[numeric].interpolate(method="time", limit_direction="both")
    direction = np.radians(source["wind_dir_deg"] % 360)
    uv = pd.DataFrame({"sin": np.sin(direction), "cos": np.cos(direction)}, index=source.index)
    uv = uv.reindex(source_idx).sort_index().interpolate(method="time", limit_direction="both")
    out["wind_dir_deg"] = (np.degrees(np.arctan2(uv["sin"], uv["cos"])) + 360) % 360
    # Hourly precipitation is apportioned over the six corresponding 10-minute steps.
    rain = source["rain_mm_hour"].reindex(source_idx).sort_index().ffill().fillna(0.0) / (60.0 / DT_MIN)
    out = out.loc[target].copy()
    out["rain_mm"] = rain.loc[target].to_numpy()
    out = out.loc[target].reset_index(names="time_utc")
    direction_rad = np.radians(out["wind_dir_deg"].to_numpy(float))
    speed = out["wind_speed_ms"].to_numpy(float)
    # Meteorological direction is FROM; u/v describe the wind vector blowing TO.
    out["wind_u_ms"] = -speed * np.sin(direction_rad)
    out["wind_v_ms"] = -speed * np.cos(direction_rad)
    out["wind_speed_ms"] = out["wind_speed_ms"].clip(lower=0)
    out["rh_pct"] = out["rh_pct"].clip(0, 100)
    out["rain_mm"] = out["rain_mm"].clip(lower=0)
    out["soil_moisture"] = out["soil_moisture"].clip(0, 1)
    return out


def load_weather(raw_dir: str | Path, schema_path: str | Path | None = None,
                 start_utc: str | None = None, n_steps: int | None = None,
                 report_path: str | Path = "runs/cleaning_report.json") -> list[Weather]:
    clean = clean_weather(raw_dir, schema_path, report_path)
    ten_min = resample_weather(clean, start_utc, n_steps)
    out = []
    for i, row in ten_min.iterrows():
        out.append(Weather(wind_speed_ms=float(row.wind_speed_ms), wind_dir_deg=float(row.wind_dir_deg),
                           temp_c=float(row.temp_c), rh_pct=float(row.rh_pct), rain_mm=float(row.rain_mm),
                           t_min=i * DT_MIN, timestamp_utc=row.time_utc.isoformat()))
    return out


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--steps", type=int, default=12)
    a = p.parse_args()
    grid = load_world(a.raw)
    weather = load_weather(a.raw, n_steps=a.steps)
    print(f"grid smoke ok {grid.shape}; {len(weather)} weather steps; {grid.burnable.mean():.1%} burnable")
