"""Blackout raw-data loader and offline wind interpolation helpers."""
from __future__ import annotations

import argparse
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fireline.blackout.contract import (
    CELL_M,
    LAND_COVER,
    N,
    THERMAL_COLS,
    WEATHER_COLS,
    BlackoutData,
    Resource,
    Terrain,
    WindField,
    cell_xy,
)

_SCENARIO_START_HOUR = 12  # assumed local hour; climatology hour advances every six steps
_WIND_CACHE: OrderedDict[int, tuple[pd.DataFrame, dict[int, WindField]]] = OrderedDict()
_WIND_CACHE_DATASETS = 8


def _resolve_raw_dir(raw_dir: str | Path) -> Path:
    path = Path(raw_dir).expanduser()
    if path.exists():
        return path.resolve()
    # The shared twist bundle is outside the agent worktrees. Keep the public
    # relative default useful when a worker is run from its own worktree.
    if str(raw_dir) == "data/raw_twist":
        shared = Path(__file__).resolve().parents[2].parent / "fireline" / "data" / "raw_twist"
        if shared.exists():
            return shared
    raise FileNotFoundError(f"Blackout raw directory does not exist: {path}")


def _read(raw_dir: Path, relative: str) -> pd.DataFrame:
    path = raw_dir / relative
    if not path.is_file():
        raise FileNotFoundError(f"Required Blackout input is missing: {path}")
    return pd.read_csv(path)


def _cell_coordinates(cell_values: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    coords = [cell_xy(value) for value in cell_values]
    x = np.fromiter((item[0] for item in coords), dtype=np.int16, count=len(coords))
    y = np.fromiter((item[1] for item in coords), dtype=np.int16, count=len(coords))
    if ((x < 0) | (x >= N) | (y < 0) | (y >= N)).any():
        raise ValueError("Cell id is outside the 64x64 grid")
    return x, y


def _duplicate_counts(frame: pd.DataFrame, key: str | list[str]) -> tuple[int, int, int]:
    duplicate_rows = int(frame.duplicated(key).sum())
    duplicated = frame[frame.duplicated(key, keep=False)]
    conflicting_groups = 0
    for _, group in duplicated.groupby(key, sort=False, dropna=False):
        if len(group.drop_duplicates()) > 1:
            conflicting_groups += 1
    exact_duplicate_rows = int(frame.duplicated().sum())
    return duplicate_rows, exact_duplicate_rows, conflicting_groups


def _dedupe_packets(frame: pd.DataFrame, key: str, quality_col: str | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    duplicate_rows, exact_rows, conflict_groups = _duplicate_counts(frame, key)
    work = frame.copy()
    work["__source_order"] = np.arange(len(work))
    if quality_col and quality_col in work:
        work["__quality"] = pd.to_numeric(work[quality_col], errors="coerce").fillna(-np.inf)
        work = work.sort_values([key, "__quality", "__source_order"], ascending=[True, False, True], kind="stable")
    else:
        completeness = work.notna().sum(axis=1)
        work["__completeness"] = completeness
        work = work.sort_values([key, "__completeness", "__source_order"], ascending=[True, False, True], kind="stable")
    out = work.drop_duplicates(key, keep="first").sort_values("__source_order", kind="stable")
    out = out.drop(columns=[col for col in ("__source_order", "__quality", "__completeness") if col in out])
    return out.reset_index(drop=True), {
        "duplicate_rows_removed": duplicate_rows,
        "exact_duplicate_rows_removed": exact_rows,
        "conflicting_duplicate_groups": conflict_groups,
    }


def _clean_terrain(raw: pd.DataFrame, report: dict[str, Any]) -> Terrain:
    required = {"cell_id", "x_m", "y_m", "elevation", "elevation_unit", "fuel_density", "fuel_moisture", "land_cover"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"terrain.csv is missing columns: {sorted(missing)}")
    work = raw.copy()
    x, y = _cell_coordinates(work["cell_id"])
    expected_x = x.astype(float) * CELL_M
    expected_y = y.astype(float) * CELL_M
    x_origin = int(np.isclose(pd.to_numeric(work["x_m"], errors="coerce"), expected_x).sum())
    x_center = int(np.isclose(pd.to_numeric(work["x_m"], errors="coerce"), expected_x + CELL_M / 2).sum())
    y_origin = int(np.isclose(pd.to_numeric(work["y_m"], errors="coerce"), expected_y).sum())
    y_center = int(np.isclose(pd.to_numeric(work["y_m"], errors="coerce"), expected_y + CELL_M / 2).sum())
    report["terrain.x_m_origin_aligned_rows"] = x_origin
    report["terrain.x_m_center_aligned_rows"] = x_center
    report["terrain.y_m_origin_aligned_rows"] = y_origin
    report["terrain.y_m_center_aligned_rows"] = y_center
    report["terrain.coordinate_convention"] = "x_m=x*100 and y_m=y*100 (origin-aligned), not cell-centre coordinates"

    work["x"] = x
    work["y"] = y
    work["elevation"] = pd.to_numeric(work["elevation"], errors="coerce")
    units = work["elevation_unit"].astype(str).str.strip().str.lower()
    feet = units.isin(["ft", "feet", "foot"])
    unknown_units = int((~(feet | units.isin(["m", "meter", "meters", "metre", "metres"]))).sum())
    if unknown_units:
        raise ValueError(f"terrain.csv contains {unknown_units} unsupported elevation units")
    report["terrain.elevation_ft_to_m"] = int(feet.sum())
    work.loc[feet, "elevation"] *= 0.3048
    work["land_cover"] = work["land_cover"].astype(str).str.strip().str.lower()
    unknown_land = sorted(set(work["land_cover"]) - set(LAND_COVER))
    if unknown_land:
        raise ValueError(f"Unknown land_cover values: {unknown_land}")
    work["fuel_density"] = pd.to_numeric(work["fuel_density"], errors="coerce")
    work["fuel_moisture"] = pd.to_numeric(work["fuel_moisture"], errors="coerce")
    density_sentinel = work["fuel_density"].eq(-999)
    report["terrain.fuel_density_minus_999"] = int(density_sentinel.sum())
    work.loc[density_sentinel, "fuel_density"] = np.nan
    report["terrain.fuel_density_nan"] = int(work["fuel_density"].isna().sum())
    report["terrain.fuel_moisture_nan"] = int(work["fuel_moisture"].isna().sum())

    dup_rows, exact_dup_rows, conflict_groups = _duplicate_counts(work, "cell_id")
    report["terrain.duplicate_rows_removed"] = dup_rows
    report["terrain.duplicate_exact_rows_removed"] = exact_dup_rows
    report["terrain.duplicate_conflicting_groups"] = conflict_groups
    # Numeric duplicates are averaged after unit conversion; categorical ties use
    # LAND_COVER order. Exact duplicate rows therefore have no effect.
    def mode_cover(values: pd.Series) -> str:
        counts = values.value_counts()
        best = counts.max()
        return next(name for name in LAND_COVER if counts.get(name, 0) == best)

    deduped = work.groupby("cell_id", sort=False, as_index=False).agg({
        "x": "first", "y": "first", "elevation": "mean", "fuel_density": "mean",
        "fuel_moisture": "mean", "land_cover": mode_cover,
    })
    if len(deduped) != N * N:
        raise ValueError(f"terrain.csv resolves to {len(deduped)} cells; expected {N*N}")
    deduped = deduped.set_index(["y", "x"]).reindex(pd.MultiIndex.from_product([range(N), range(N)], names=["y", "x"]))
    if deduped["elevation"].isna().any():
        raise ValueError("terrain.csv has missing elevation after duplicate resolution")

    land = deduped["land_cover"].to_numpy(dtype=object).reshape(N, N)
    imputation_fallbacks: dict[str, int] = {name: 0 for name in LAND_COVER}
    for field in ("fuel_density", "fuel_moisture"):
        values = deduped[field].to_numpy(dtype=float).reshape(N, N).copy()
        missing_mask = ~np.isfinite(values)
        report[f"terrain.{field}_imputed_cells"] = int(missing_mask.sum())
        global_median = float(np.nanmedian(values)) if np.isfinite(values).any() else 0.3
        for cover in LAND_COVER:
            mask = missing_mask & (land == cover)
            if not mask.any():
                continue
            cover_values = values[(land == cover) & np.isfinite(values)]
            replacement = float(np.median(cover_values)) if len(cover_values) else global_median
            if not len(cover_values):
                imputation_fallbacks[cover] += int(mask.sum())
            values[mask] = replacement
        deduped[field] = values.reshape(-1)
    report["terrain.fuel_imputation_global_fallback_cells"] = int(sum(imputation_fallbacks.values()))

    elevation = deduped["elevation"].to_numpy(dtype=np.float32).reshape(N, N)
    dz_dy, dz_dx = np.gradient(elevation.astype(np.float64), CELL_M, CELL_M)
    slope = np.degrees(np.arctan(np.hypot(dz_dx, dz_dy))).astype(np.float32)
    aspect = np.mod(np.degrees(np.arctan2(-dz_dy, -dz_dx)), 360.0).astype(np.float32)
    fuel_density = deduped["fuel_density"].to_numpy(dtype=np.float32).reshape(N, N)
    fuel_moisture = deduped["fuel_moisture"].to_numpy(dtype=np.float32).reshape(N, N)
    land_cover = np.asarray([[LAND_COVER.index(str(value)) for value in row] for row in land], dtype=np.int8)
    report["terrain.rock_cells_non_burnable"] = int(np.equal(land_cover, LAND_COVER.index("rock")).sum())
    return Terrain(
        elevation_m=elevation,
        slope_deg=slope,
        aspect_deg=aspect,
        fuel_density=np.clip(fuel_density, 0, 1),
        fuel_moisture=np.clip(fuel_moisture, 0, 1),
        land_cover=land_cover,
        burnable=land_cover != LAND_COVER.index("rock"),
    )


def _speed_ms(speed: pd.Series, unit: pd.Series, report_prefix: str, report: dict[str, Any]) -> pd.Series:
    values = pd.to_numeric(speed, errors="coerce").astype(float)
    units = unit.astype(str).str.strip().str.lower()
    kmh = units.isin(["km/h", "kph", "kmh"])
    ms = units.isin(["m/s", "mps", "ms"])
    unknown = int((~(kmh | ms)).sum())
    if unknown:
        raise ValueError(f"{report_prefix} has {unknown} unsupported wind speed units")
    report[f"{report_prefix}.kmh_to_ms"] = int(kmh.sum())
    values.loc[kmh] /= 3.6
    return values


def _clean_weather_packets(raw: pd.DataFrame, report: dict[str, Any]) -> pd.DataFrame:
    work, counts = _dedupe_packets(raw, "packet_id")
    for name, count in counts.items():
        report[f"weather.{name}"] = count
    raw_speed = pd.to_numeric(work["wind_speed"], errors="coerce").astype(float)
    speed_sentinel = raw_speed.eq(-999)
    speed_negative = raw_speed.lt(0) & ~speed_sentinel & raw_speed.notna()
    report["weather.wind_speed_ms_minus_999"] = int(speed_sentinel.sum())
    report["weather.wind_speed_ms_negative_invalid"] = int(speed_negative.sum())
    raw_speed.loc[speed_sentinel | speed_negative] = np.nan
    work["wind_speed_ms"] = _speed_ms(raw_speed, work["speed_unit"], "weather", report)
    for raw_name, clean_name in (("temp_c", "temp_c"), ("humidity_pct", "rh_pct"), ("wind_from_deg", "wind_from_deg")):
        work[clean_name] = pd.to_numeric(work[raw_name], errors="coerce").astype(float)
    for name in ("temp_c", "rh_pct", "wind_from_deg"):
        sentinel = work[name].eq(-999)
        report[f"weather.{name}_minus_999"] = int(sentinel.sum())
        work.loc[sentinel, name] = np.nan
        if name == "rh_pct":
            negative = work[name].lt(0) & work[name].notna()
            report[f"weather.{name}_negative_invalid"] = int(negative.sum())
            work.loc[negative, name] = np.nan
    invalid_dir = work["wind_from_deg"].notna() & ~work["wind_from_deg"].between(0, 360, inclusive="left")
    report["weather.wind_from_deg_out_of_range"] = int(invalid_dir.sum())
    work.loc[invalid_dir, "wind_from_deg"] = np.nan
    high_rh = work["rh_pct"].gt(100)
    report["weather.rh_pct_above_100_clipped"] = int(high_rh.sum())
    work.loc[high_rh, "rh_pct"] = 100.0
    for name in ("wind_speed_ms", "temp_c", "rh_pct", "wind_from_deg"):
        report[f"weather.{name}_nan"] = int(work[name].isna().sum())
    work["x_m"] = pd.to_numeric(work["x_m"], errors="coerce")
    work["y_m"] = pd.to_numeric(work["y_m"], errors="coerce")
    out = work[
        ["scenario_id", "packet_id", "station_id", "x_m", "y_m", "event_step", "available_step",
         "wind_speed_ms", "wind_from_deg", "temp_c", "rh_pct"]
    ]
    return out[WEATHER_COLS].reset_index(drop=True)


def _clean_climatology(raw: pd.DataFrame, report: dict[str, Any]) -> pd.DataFrame:
    work = raw.copy()
    raw_speed = pd.to_numeric(work["wind_speed"], errors="coerce").astype(float)
    speed_sentinel = raw_speed.eq(-999)
    speed_negative = raw_speed.lt(0) & ~speed_sentinel & raw_speed.notna()
    report["climatology.wind_speed_ms_minus_999"] = int(speed_sentinel.sum())
    report["climatology.wind_speed_ms_negative_invalid"] = int(speed_negative.sum())
    raw_speed.loc[speed_sentinel | speed_negative] = np.nan
    work["wind_speed_ms"] = _speed_ms(raw_speed, work["speed_unit"], "climatology", report)
    work["wind_from_deg"] = pd.to_numeric(work["wind_from_deg"], errors="coerce").astype(float)
    work["temp_c"] = pd.to_numeric(work["temp_c"], errors="coerce").astype(float)
    work["rh_pct"] = pd.to_numeric(work["humidity_pct"], errors="coerce").astype(float)
    for name in ("wind_from_deg", "temp_c", "rh_pct"):
        sentinel = work[name].eq(-999)
        report[f"climatology.{name}_minus_999"] = int(sentinel.sum())
        work.loc[sentinel, name] = np.nan
    invalid_dir = work["wind_from_deg"].notna() & ~work["wind_from_deg"].between(0, 360, inclusive="left")
    report["climatology.wind_from_deg_out_of_range"] = int(invalid_dir.sum())
    work.loc[invalid_dir, "wind_from_deg"] = np.nan
    negative_rh = work["rh_pct"].lt(0) & work["rh_pct"].notna()
    report["climatology.rh_pct_negative_invalid"] = int(negative_rh.sum())
    work.loc[negative_rh, "rh_pct"] = np.nan
    high_rh = work["rh_pct"].gt(100)
    report["climatology.rh_pct_above_100_clipped"] = int(high_rh.sum())
    work.loc[high_rh, "rh_pct"] = 100.0
    for name in ("wind_speed_ms", "wind_from_deg", "temp_c", "rh_pct"):
        report[f"climatology.{name}_nan"] = int(work[name].isna().sum())
    work["x_m"] = pd.to_numeric(work["x_m"], errors="coerce")
    work["y_m"] = pd.to_numeric(work["y_m"], errors="coerce")
    keys = ["station_id", "hour"]
    duplicated = int(work.duplicated(keys).sum())
    duplicate_groups = work[work.duplicated(keys, keep=False)]
    conflict_groups = sum(len(group.drop_duplicates()) > 1 for _, group in duplicate_groups.groupby(keys, sort=False))
    report["climatology.duplicate_rows_removed"] = duplicated
    report["climatology.exact_duplicate_rows_removed"] = int(work.duplicated().sum())
    report["climatology.conflicting_duplicate_groups"] = int(conflict_groups)
    work = work.groupby(keys, as_index=False, sort=False).agg({
        "x_m": "mean", "y_m": "mean", "wind_speed_ms": "mean", "wind_from_deg": "mean",
        "temp_c": "mean", "rh_pct": "mean",
    })
    return work[["station_id", "hour", "x_m", "y_m", "wind_speed_ms", "wind_from_deg", "temp_c", "rh_pct"]]


def load_blackout(raw_dir: str = "data/raw_twist") -> BlackoutData:
    """Read, clean, and canonicalize the local Blackout release without writing files."""
    root = _resolve_raw_dir(raw_dir)
    report: dict[str, Any] = {}

    terrain = _clean_terrain(_read(root, "core_reference/terrain.csv"), report)

    thermal_raw = _read(root, "thermal_packets.csv")
    thermal, counts = _dedupe_packets(thermal_raw, "packet_id", "quality_hint")
    for name, count in counts.items():
        report[f"thermal.{name}"] = count
    raw_values = pd.to_numeric(thermal["thermal_value"], errors="coerce").astype(float)
    units = thermal["thermal_unit"].astype(str).str.strip().str.lower()
    percent = units.isin(["pct", "percent", "%"])
    fraction = units.isin(["fraction", "frac"])
    unknown = int((~(percent | fraction)).sum())
    if unknown:
        raise ValueError(f"thermal_packets.csv has {unknown} unsupported thermal units")
    report["thermal.pct_to_fraction_rows"] = int(percent.sum())
    sentinel = raw_values.eq(-999)
    negative = raw_values.lt(0) & ~sentinel
    missing = raw_values.isna()
    report["thermal.value_minus_999_dropped"] = int(sentinel.sum())
    report["thermal.value_negative_dropped"] = int(negative.sum())
    report["thermal.value_nan_dropped"] = int(missing.sum())
    invalid = sentinel | negative | missing
    values = raw_values.copy()
    values.loc[invalid] = np.nan
    values.loc[percent & ~invalid] /= 100.0
    too_high = values.gt(1)
    report["thermal.value_above_one_clipped"] = int(too_high.sum())
    values = values.clip(0, 1)
    thermal["value"] = values
    thermal = thermal.loc[~invalid].copy()
    thermal["x"], thermal["y"] = _cell_coordinates(thermal["cell_id"])
    thermal = thermal[["scenario_id", "packet_id", "source_id", "x", "y", "event_step", "available_step", "value", "quality_hint"]]
    thermal = thermal[THERMAL_COLS].reset_index(drop=True)

    weather = _clean_weather_packets(_read(root, "weather_packets.csv"), report)
    climatology = _clean_climatology(_read(root, "core_reference/weather.csv"), report)
    # The small cleaned reference table travels in DataFrame attrs through the
    # contract's available() filter so wind_field can use it without global state.
    weather.attrs["blackout_climatology"] = climatology
    weather.attrs["scenario_start_hour"] = _SCENARIO_START_HOUR

    truth = _read(root, "calibration_truth.csv")
    truth = truth.loc[truth["scenario_id"].eq("CAL01")].copy()
    truth["x"], truth["y"] = _cell_coordinates(truth["cell_id"])
    truth["burnable"] = truth["burnable"].astype(bool)
    truth = truth[["scenario_id", "cutoff_step", "x", "y", "burning_now", "affected_now", "new_affected_3", "new_affected_6", "burnable"]]

    catalog = _read(root, "scenario_catalog.csv").rename(columns={"initial_ignition_cell": "ignition_cell"})
    catalog["ignition_xy"] = catalog["ignition_cell"].map(lambda value: tuple(map(int, cell_xy(value))))
    catalog = catalog[["scenario_id", "split", "initial_step", "last_truth_step", "ignition_xy"]]

    checkpoints = _read(root, "checkpoints.csv")
    checkpoints["horizons"] = list(zip(checkpoints["forecast_horizon_steps_1"].astype(int), checkpoints["forecast_horizon_steps_2"].astype(int)))
    checkpoints = checkpoints[["scenario_id", "cutoff_step", "horizons"]]

    resources_raw = _read(root, "core_reference/resources.csv")
    resources = [
        Resource(
            unit_id=str(row.unit_id),
            start_xy=tuple(map(int, cell_xy(row.start_cell))),
            speed_m_per_min=float(row.speed_m_per_min),
            capacity_cells=int(row.capacity_cells),
            cooldown_min=float(row.cooldown_min),
        )
        for row in resources_raw.itertuples(index=False)
    ]
    report["resources.rows_loaded"] = len(resources)

    transitions = _read(root, "core_reference/historical_transitions.csv")
    missing_rows = transitions.isna().any(axis=1)
    report["transitions.nan_rows_dropped"] = int(missing_rows.sum())
    transitions = transitions.loc[~missing_rows].drop(columns=["scenario_id"], errors="ignore").reset_index(drop=True)

    report["thermal.rows_loaded"] = len(thermal)
    report["weather.rows_loaded"] = len(weather)
    report["climatology.rows_loaded"] = len(climatology)
    report["truth.rows_loaded"] = len(truth)
    report["transitions.rows_loaded"] = len(transitions)
    return BlackoutData(
        terrain=terrain,
        resources=resources,
        thermal=thermal,
        weather=weather,
        climatology=climatology,
        checkpoints=checkpoints,
        catalog=catalog,
        truth=truth,
        transitions=transitions,
        cleaning_report=report,
    )


def _idw(values: np.ndarray, station_xy: np.ndarray, grid_x: np.ndarray, grid_y: np.ndarray, power: float = 2.0) -> np.ndarray:
    dx = grid_x[..., None] - station_xy[None, None, :, 0]
    dy = grid_y[..., None] - station_xy[None, None, :, 1]
    distance_sq = dx * dx + dy * dy
    exact = distance_sq <= 1e-12
    weights = np.where(exact, 0.0, 1.0 / np.maximum(distance_sq, 1e-12) ** (power / 2.0))
    has_exact = exact.any(axis=-1)
    if has_exact.any():
        weights[has_exact] = exact[has_exact].astype(float)
    denominator = weights.sum(axis=-1)
    result = (weights * values[None, None, :]).sum(axis=-1) / np.maximum(denominator, 1e-30)
    return result


def _latest_by_station(weather_available: pd.DataFrame, step: int) -> pd.DataFrame:
    eligible = weather_available.loc[pd.to_numeric(weather_available["event_step"], errors="coerce").le(step)]
    if eligible.empty:
        return eligible.copy()
    # Stable sorting means equal event steps resolve to the last input row. Packet
    # IDs have already been deduplicated by load_blackout.
    return eligible.sort_values(["station_id", "event_step"], kind="stable").drop_duplicates("station_id", keep="last")


def _climatology_for(weather_available: pd.DataFrame, step: int) -> pd.DataFrame:
    climatology = weather_available.attrs.get("blackout_climatology")
    if not isinstance(climatology, pd.DataFrame) or climatology.empty:
        return pd.DataFrame()
    start_hour = int(weather_available.attrs.get("scenario_start_hour", _SCENARIO_START_HOUR))
    hour = (start_hour + step // 6) % 24
    return climatology.loc[climatology["hour"].eq(hour)]


def _interpolate_variable(
    rows: pd.DataFrame,
    value_column: str,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    *,
    direction: bool = False,
) -> np.ndarray | None:
    values = pd.to_numeric(rows[value_column], errors="coerce").to_numpy(dtype=float)
    coords = rows[["x_m", "y_m"]].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(values) & np.isfinite(coords).all(axis=1)
    if not valid.any():
        return None
    values = values[valid]
    coords = coords[valid]
    if direction:
        radians = np.deg2rad(values)
        east = _idw(np.sin(radians), coords, grid_x, grid_y)
        north = _idw(np.cos(radians), coords, grid_x, grid_y)
        magnitude = np.hypot(east, north)
        result = np.mod(np.degrees(np.arctan2(east, north)), 360.0)
        # A perfectly cancelling circular mean has no defined bearing; use the
        # closest observation so this remains deterministic and finite.
        cancelled = magnitude < 1e-10
        if cancelled.any():
            distance = (grid_x[..., None] - coords[None, None, :, 0]) ** 2 + (grid_y[..., None] - coords[None, None, :, 1]) ** 2
            nearest = np.argmin(distance, axis=-1)
            result[cancelled] = values[nearest[cancelled]] % 360.0
        return result
    return _idw(values, coords, grid_x, grid_y)


def _compute_wind_field(weather_available: pd.DataFrame, step: int) -> WindField:
    latest = _latest_by_station(weather_available, int(step))
    clim = _climatology_for(weather_available, int(step))
    grid_y, grid_x = np.mgrid[0:N, 0:N]
    # Contract cell indices use x*100; interpolation is requested at cell
    # centres, i.e. (x*100+50, y*100+50).
    grid_x = grid_x.astype(float) * CELL_M + CELL_M / 2
    grid_y = grid_y.astype(float) * CELL_M + CELL_M / 2
    speed = _interpolate_variable(latest, "wind_speed_ms", grid_x, grid_y)
    direction = _interpolate_variable(latest, "wind_from_deg", grid_x, grid_y, direction=True)
    if speed is None and not clim.empty:
        speed = _interpolate_variable(clim, "wind_speed_ms", grid_x, grid_y)
    if direction is None and not clim.empty:
        direction = _interpolate_variable(clim, "wind_from_deg", grid_x, grid_y, direction=True)
    if speed is None:
        speed = np.zeros((N, N), dtype=float)
    if direction is None:
        direction = np.zeros((N, N), dtype=float)
    return WindField(speed_ms=np.asarray(speed, dtype=np.float32), from_deg=np.asarray(direction, dtype=np.float32))


def wind_field(weather_available: pd.DataFrame, step: int) -> WindField:
    """IDW wind on the grid from each station's latest usable event by ``step``.

    The input must already be filtered with contract.available(). If no eligible
    weather packet exists, use the matching climatology hour; scenario time zero
    is assumed to be 12:00 local and advances by ten minutes per step.
    """
    ident = id(weather_available)
    cached = _WIND_CACHE.get(ident)
    if cached is not None and cached[0] is weather_available and int(step) in cached[1]:
        _WIND_CACHE.move_to_end(ident)
        return cached[1][int(step)]
    field = _compute_wind_field(weather_available, int(step))
    if cached is None or cached[0] is not weather_available:
        _WIND_CACHE[ident] = (weather_available, {})
    _WIND_CACHE[ident][1][int(step)] = field
    _WIND_CACHE.move_to_end(ident)
    while len(_WIND_CACHE) > _WIND_CACHE_DATASETS:
        _WIND_CACHE.popitem(last=False)
    return field


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Clean the local Blackout release")
    parser.add_argument("--raw", default="data/raw_twist", help="Blackout raw release directory")
    args = parser.parse_args(argv)
    data = load_blackout(args.raw)
    payload = json.dumps(_json_ready(data.cleaning_report), indent=2, sort_keys=True)
    print(payload)
    report_path = Path("runs/blackout_cleaning_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(payload + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
