"""Build canonical GridState and 10-minute weather using offline NumPy/pandas."""
from __future__ import annotations

import json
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


def _simard_emc_percent(temp_c: float | np.ndarray, rh_pct: float | np.ndarray) -> float | np.ndarray:
    """Simard (1968) EMC regression; its published NFDRS form uses temperature in °F."""
    temp_c_arr, rh_arr = np.broadcast_arrays(np.asarray(temp_c, dtype=np.float64),
                                              np.asarray(rh_pct, dtype=np.float64))
    temp_f = temp_c_arr * (9.0 / 5.0) + 32.0
    rh = np.clip(np.nan_to_num(rh_arr, nan=50.0), 0.0, 100.0)
    temp_f = np.nan_to_num(temp_f, nan=68.0)
    low = 0.03229 + 0.281073 * rh - 0.000578 * rh * temp_f
    moderate = 2.22749 + 0.160107 * rh - 0.01478 * temp_f
    high = 21.0606 + 0.005565 * rh**2 - 0.00035 * rh * temp_f - 0.483199 * rh
    emc = np.where(rh < 10.0, low, np.where(rh < 50.0, moderate, high))
    emc = np.clip(emc, 0.0, 30.0)
    return float(emc) if emc.ndim == 0 else emc


def fuel_moisture_from_weather(temp_c: float, rh_pct: float,
                               rain_mm_24h: float = 0.0) -> float:
    """Estimate dead fine-fuel moisture as EMC/30%, with rain saturation at 10 mm.

    Simard's EMC is on a dry-fuel percent basis. Dividing by the 30% grass
    moisture of extinction gives the spread-model's 0..1 relative moisture.
    Recent rain blends that estimate toward saturation, reaching 1 at 10 mm.
    """
    emc_pct = float(_simard_emc_percent(temp_c, rh_pct))
    base = float(np.clip(emc_pct / 30.0, 0.0, 1.0))
    rain = float(np.clip(np.nan_to_num(rain_mm_24h, nan=0.0), 0.0, 10.0))
    return float(np.clip(base + (1.0 - base) * (rain / 10.0), 0.0, 1.0))


def _moisture_conditions(weather: pd.DataFrame, at_utc: str | None) -> dict:
    if weather.empty:
        return {"selection": "fallback_empty_weather", "temp_c": 20.0,
                "rh_pct": 50.0, "rain_mm_24h": 0.0, "sample_count": 0}
    indexed = weather.set_index("time_utc").sort_index()
    rain_24 = indexed["rain_mm_hour"].rolling("24h", closed="right", min_periods=1).sum()
    if at_utc is not None:
        target = pd.Timestamp(at_utc)
        target = target.tz_localize("UTC") if target.tzinfo is None else target.tz_convert("UTC")
        if target < indexed.index.min() or target > indexed.index.max():
            raise ValueError(f"at_utc {target.isoformat()} is outside the available weather range")
        target_index = indexed.index.union(pd.DatetimeIndex([target])).sort_values()
        interp = indexed[["temp_c", "rh_pct"]].reindex(target_index).interpolate(
            method="time", limit_direction="both")
        recent = indexed.loc[(indexed.index > target - pd.Timedelta(hours=24)) &
                             (indexed.index <= target), "rain_mm_hour"]
        return {"selection": "requested_at_utc", "at_utc": target.isoformat(),
                "temp_c": float(interp.loc[target, "temp_c"]),
                "rh_pct": float(interp.loc[target, "rh_pct"]),
                "rain_mm_24h": float(recent.sum()), "sample_count": 1}

    local = indexed.index.tz_convert("Asia/Kolkata")
    dry_mask = (local.month >= 2) & (local.month <= 4) & (local.hour >= 12) & (local.hour < 16)
    chosen = indexed.loc[dry_mask]
    selection = "median_Feb-Apr_12:00-16:00_Asia-Kolkata"
    rain_values = rain_24.loc[chosen.index]
    if chosen.empty:
        chosen = indexed
        rain_values = rain_24
        selection = "fallback_no_dry-season-hours_median_all_weather"
    return {"selection": selection, "timezone": "Asia/Kolkata",
            "temp_c": float(chosen["temp_c"].median()),
            "rh_pct": float(chosen["rh_pct"].median()),
            "rain_mm_24h": float(rain_values.median()),
            "sample_count": int(len(chosen))}


def load_world(raw_dir: str | Path, schema_path: str | Path | None = None,
               at_utc: str | None = None,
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
    moisture_inputs = _moisture_conditions(weather, at_utc)
    base_moisture = fuel_moisture_from_weather(moisture_inputs["temp_c"],
                                               moisture_inputs["rh_pct"],
                                               moisture_inputs["rain_mm_24h"])
    # South- and west-facing slopes dry modestly faster; flat cells are unchanged.
    aspect_rad = np.radians(aspect)
    aspect_score = np.clip((-np.cos(aspect_rad) - np.sin(aspect_rad)) / np.sqrt(2.0), -1.0, 1.0)
    aspect_score = np.where(slope >= 1.0, aspect_score, 0.0)
    aspect_multiplier = 1.0 + 0.10 * aspect_score
    moisture = np.clip(base_moisture * aspect_multiplier, 0.0, 1.0).astype(np.float32)
    moisture[~burnable] = 1.0
    soil_moisture_value = float(weather["soil_moisture"].median()) if len(weather) else 0.3
    moisture_source = {"method": "Simard_1968_EMC_percent_divided_by_30_percent",
                       **moisture_inputs, "emc_pct": float(_simard_emc_percent(
                           moisture_inputs["temp_c"], moisture_inputs["rh_pct"])),
                       "base_fuel_moisture": base_moisture,
                       "aspect_adjustment_pct": 10.0,
                       "nonwater_grid_min": float(moisture[burnable].min()) if burnable.any() else 1.0,
                       "nonwater_grid_max": float(moisture[burnable].max()) if burnable.any() else 1.0,
                       "water_cell_count": int((landcover == 80).sum()),
                       "water_cells_set_to": 1.0,
                       "soil_moisture_feature_value": soil_moisture_value,
                       "soil_moisture_is_separate_feature": True}
    ignition = density * (1.0 - moisture) * (0.5 + 0.5 * slope / max(float(slope.max()), 1e-6))
    if ignition.max() > 0:
        ignition /= ignition.max()
    grid = GridState(elevation_m=elevation, slope_deg=slope, aspect_deg=aspect,
                     fuel_density=density.astype(np.float32), fuel_moisture=moisture,
                     burnable=burnable.astype(bool), state=np.zeros((h, w), np.int8),
                     ignition_prob=np.clip(ignition, 0, 1).astype(np.float32),
                     fuel_class=fuel, lat=lat, lon=lon,
                     meta={"source": "data/raw", "cell_m": CELL_M,
                           "water_mask": (landcover == 80),
                           "soil_moisture": soil_moisture_value,
                           "fuel_moisture_source": moisture_source})
    grid.validate()
    report_file = Path(report_path)
    report = json.loads(report_file.read_text(encoding="utf-8")) if report_file.exists() else {}
    report["fuel_moisture"] = moisture_source
    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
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
