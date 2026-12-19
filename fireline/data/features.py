"""Build canonical cell-level terrain, fuel, dryness and fire-history features."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree

from fireline.contracts import CELL_M, FEATURE_COLUMNS, FuelClass, GridState, Weather
from fireline.data.clean import read_schema
from fireline.data.grid import slope_aspect


def _distance_map(shape: tuple[int, int], points: np.ndarray) -> np.ndarray:
    h, w = shape
    if len(points) == 0:
        return np.full(shape, 10_000.0, dtype=np.float32)
    rr, cc = np.mgrid[0:h, 0:w]
    cells = np.column_stack((rr.ravel(), cc.ravel())).astype(np.float64) * CELL_M
    tree = KDTree(points.astype(np.float64) * CELL_M)
    distances, _ = tree.query(cells, k=1)
    return distances[:, 0].reshape(shape).astype(np.float32)


def _fire_arrays(fires: pd.DataFrame | None, row_name: str, col_name: str,
                 shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    counts = np.zeros(shape, dtype=np.float32)
    if fires is None or fires.empty or row_name not in fires or col_name not in fires:
        return counts, np.empty((0, 2), dtype=np.float64)
    inside = fires[(fires[row_name] >= 0) & (fires[col_name] >= 0)]
    if inside.empty:
        return counts, np.empty((0, 2), dtype=np.float64)
    r = inside[row_name].to_numpy(int)
    c = inside[col_name].to_numpy(int)
    valid = (r < shape[0]) & (c < shape[1])
    np.add.at(counts, (r[valid], c[valid]), 1)
    return counts, np.column_stack((r[valid], c[valid])).astype(np.float64)


def _history_years(fires: pd.DataFrame | None) -> float:
    if fires is None or fires.empty or "time_utc" not in fires:
        return 1.0
    times = pd.to_datetime(fires["time_utc"], utc=True, errors="coerce").dropna()
    return max(1.0, float(times.dt.year.max() - times.dt.year.min() + 1)) if len(times) else 1.0


def _wind_to(weather: Sequence[Weather] | None) -> float:
    if not weather:
        return 90.0  # retains testworld's documented assumed westerly wind-to direction
    angles = np.radians([w.wind_to_deg for w in weather])
    return float((np.degrees(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())) + 360) % 360)


def build_features(grid: GridState, fires: pd.DataFrame | None = None,
                   weather: Sequence[Weather] | None = None) -> pd.DataFrame:
    h, w = grid.shape
    rr, cc = np.mgrid[0:h, 0:w]
    counts, fire_cells = _fire_arrays(fires, "row", "col", grid.shape)
    water_mask = np.asarray(grid.meta.get("water_mask", ~grid.burnable), dtype=bool)
    water_cells = np.argwhere(water_mask).astype(np.float64)
    aspect = np.radians(grid.aspect_deg)
    upslope = (grid.aspect_deg + 180.0) % 360.0
    align = np.cos(np.radians(upslope - _wind_to(weather)))
    soil_value = np.asarray(grid.meta.get("soil_moisture", 0.0), dtype=np.float32)
    soil = (np.full(grid.shape, float(soil_value), dtype=np.float32) if soil_value.ndim == 0
            else np.broadcast_to(soil_value, grid.shape).astype(np.float32))
    features = pd.DataFrame({
        "row": rr.ravel(), "col": cc.ravel(), "elevation_m": grid.elevation_m.ravel(),
        "slope_deg": grid.slope_deg.ravel(), "aspect_sin": np.sin(aspect).ravel(),
        "aspect_cos": np.cos(aspect).ravel(), "fuel_class": grid.fuel_class.ravel(),
        "fuel_density": grid.fuel_density.ravel(), "fuel_moisture": grid.fuel_moisture.ravel(),
        "dryness_index": (1.0 - grid.fuel_moisture).ravel(), "wind_upslope_align": align.ravel(),
        "dist_to_past_fire_m": _distance_map(grid.shape, fire_cells).ravel(),
        "hist_burn_freq": (counts / _history_years(fires)).ravel(),
        "dist_to_water_m": _distance_map(grid.shape, water_cells).ravel(),
        "soil_moisture": soil.ravel(),
        "label": (counts > 0).astype(np.int8).ravel(),
    })
    return features


def load_wide_features(wide_path: str | Path = "data/raw/wide/wide_terrain.npz",
                       fires: pd.DataFrame | None = None,
                       schema_path: str | Path | None = None,
                       fuel_moisture: float = 0.3,
                       weather: Sequence[Weather] | None = None,
                       soil_moisture: float = 0.3) -> pd.DataFrame:
    """Return the same FEATURE_COLUMNS for every 100 m cell of the wide raster."""
    schema = read_schema(schema_path)
    with np.load(wide_path) as data:
        elevation = data["elevation_m"].astype(np.float32)
        landcover = data["landcover_class"].astype(np.int16)
    shape = elevation.shape
    h, w = shape
    mapping = {int(k): int(v) for k, v in schema["fuel_mapping"].items()}
    fuel = np.zeros(shape, dtype=np.int8)
    for code, value in mapping.items():
        fuel[landcover == code] = value
    density_table = np.array([schema["fuel_density"][str(i)] for i in range(6)], dtype=np.float32)
    density = density_table[fuel]
    moisture = np.full(shape, np.clip(fuel_moisture, 0, 1), dtype=np.float32)
    soil = np.full(shape, np.clip(soil_moisture, 0, 1), dtype=np.float32)
    moisture[fuel == FuelClass.NONE] = 1.0
    slope, aspect_deg = slope_aspect(elevation)
    rr, cc = np.mgrid[0:h, 0:w]
    counts, fire_cells = _fire_arrays(fires, "wide_row", "wide_col", shape)
    water_cells = np.argwhere(landcover == 80).astype(np.float64)
    aspect = np.radians(aspect_deg)
    upslope = (aspect_deg + 180) % 360
    features = pd.DataFrame({
        "row": rr.ravel(), "col": cc.ravel(), "elevation_m": elevation.ravel(),
        "slope_deg": slope.ravel(), "aspect_sin": np.sin(aspect).ravel(),
        "aspect_cos": np.cos(aspect).ravel(), "fuel_class": fuel.ravel(),
        "fuel_density": density.ravel(), "fuel_moisture": moisture.ravel(),
        "dryness_index": (1 - moisture).ravel(),
        "wind_upslope_align": np.cos(np.radians(upslope - _wind_to(weather))).ravel(),
        "dist_to_past_fire_m": _distance_map(shape, fire_cells).ravel(),
        "hist_burn_freq": (counts / _history_years(fires)).ravel(),
        "dist_to_water_m": _distance_map(shape, water_cells).ravel(),
        "soil_moisture": soil.ravel(),
        "label": (counts > 0).astype(np.int8).ravel(),
    })
    # Preserve exact contract ordering; label is the optional supervised target.
    return features[[*FEATURE_COLUMNS, "soil_moisture", "label"]]


if __name__ == "__main__":
    from fireline.testworld import make_grid, make_fires
    g = make_grid(seed=0)
    f = build_features(g, make_fires(g, seed=0))
    assert list(FEATURE_COLUMNS) == list(f.columns[:len(FEATURE_COLUMNS)])
    print(f"features smoke ok: {f.shape}")
