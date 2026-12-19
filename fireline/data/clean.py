"""Schema-driven cleaning for the local terrain, weather and FIRMS inputs."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
import tempfile
from typing import Any
import warnings

import numpy as np
import pandas as pd

from fireline.contracts import FIRE_COLUMNS, GRID_N

DEFAULT_SCHEMA = Path(__file__).resolve().parents[1] / "config" / "schema.yaml"


def read_schema(schema_path: str | Path | None = None) -> dict[str, Any]:
    """Read schema.yaml, stored as JSON (a valid YAML subset, using stdlib only)."""
    path = Path(schema_path) if schema_path is not None else DEFAULT_SCHEMA
    return json.loads(path.read_text(encoding="utf-8"))


def _report_read(report_path: str | Path | None) -> dict[str, Any]:
    if report_path is None:
        return {}
    path = Path(report_path)
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return report if isinstance(report, dict) else {}


def _report_write(report_path: str | Path | None, report: dict[str, Any]) -> None:
    if report_path is None:
        return
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp",
                                         delete=False) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(report, temp_file, indent=2, default=str)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _report_update(report_path: str | Path | None, section: str,
                   value: dict[str, Any]) -> None:
    report = _report_read(report_path)
    report[section] = value
    _report_write(report_path, report)


def _confidence_values(raw: pd.Series, mapping: dict[str, float]) -> pd.Series:
    text = raw.astype("string").str.strip().str.lower()
    result = text.map(mapping)
    numeric = pd.to_numeric(text, errors="coerce")
    numeric = numeric.where(numeric <= 1.0, numeric / 100.0)
    return result.fillna(numeric).fillna(0.0).clip(0, 1)


def _transform_series(series: pd.Series, transform: str, table: str, column: str,
                      confidence_values: dict[str, float] | None = None) -> tuple[pd.Series, int]:
    """Apply one schema transform and return transformed values plus changed count."""
    result = series.copy()
    numeric = None
    if transform == "identity":
        pass
    elif transform == "trim":
        result = series.astype("string").str.strip()
    elif transform == "confidence_mapping":
        result = _confidence_values(series, confidence_values or {})
    elif transform == "fahrenheit_to_celsius":
        numeric = pd.to_numeric(series, errors="coerce")
        result = (numeric - 32.0) * (5.0 / 9.0)
    elif transform == "kelvin_to_celsius":
        result = pd.to_numeric(series, errors="coerce") - 273.15
    elif transform == "percent_to_fraction":
        result = pd.to_numeric(series, errors="coerce") / 100.0
    elif transform == "fraction_to_percent":
        result = pd.to_numeric(series, errors="coerce") * 100.0
    elif transform in {"mph_to_ms", "knots_to_ms", "kmh_to_ms"}:
        factors = {"mph_to_ms": 0.44704, "knots_to_ms": 0.5144444444444445,
                   "kmh_to_ms": 1.0 / 3.6}
        result = pd.to_numeric(series, errors="coerce") * factors[transform]
    elif transform.startswith("divide_by_") or transform.startswith("multiply_by_"):
        operation, factor_text = transform.split("_by_", 1)
        try:
            factor = float(factor_text)
        except ValueError as exc:
            raise ValueError(f"invalid transform {transform!r} for {table} column {column!r}") from exc
        numeric = pd.to_numeric(series, errors="coerce")
        result = numeric / factor if operation == "divide" else numeric * factor
    elif transform == "wrap_360":
        result = pd.to_numeric(series, errors="coerce") % 360.0
    elif transform == "round_to_integer":
        result = pd.to_numeric(series, errors="coerce").round()
    elif transform == "nonnegative" or transform == "nonnegative_then_scale_to_step":
        result = pd.to_numeric(series, errors="coerce").clip(lower=0.0)
    elif transform == "clip_0_1":
        result = pd.to_numeric(series, errors="coerce").clip(0.0, 1.0)
    elif transform == "clip_0_100":
        result = pd.to_numeric(series, errors="coerce").clip(0.0, 100.0)
    elif transform == "clip_-500_9000":
        result = pd.to_numeric(series, errors="coerce").clip(-500.0, 9000.0)
    elif transform.startswith("clip_"):
        match = re.fullmatch(r"clip_(-?(?:\d+(?:\.\d*)?|\.\d+))_(-?(?:\d+(?:\.\d*)?|\.\d+))", transform)
        if not match:
            raise ValueError(f"invalid transform {transform!r} for {table} column {column!r}")
        lo, hi = map(float, match.groups())
        result = pd.to_numeric(series, errors="coerce").clip(lo, hi)
    else:
        raise ValueError(f"unknown transform {transform!r} for {table} column {column!r}")

    before_num = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    after_num = pd.to_numeric(result, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    before_missing = pd.isna(series).to_numpy()
    after_missing = pd.isna(result).to_numpy()
    both_finite = np.isfinite(before_num) & np.isfinite(after_num)
    changed = before_missing != after_missing
    changed |= both_finite & ~np.isclose(before_num, after_num, rtol=1e-9, atol=1e-12)
    nonnumeric = ~(before_missing | after_missing | both_finite)
    if nonnumeric.any():
        before_text = series.astype("string").to_numpy()
        after_text = result.astype("string").to_numpy()
        changed |= nonnumeric & (before_text != after_text)
    return result, int(changed.sum())


def _apply_schema_transforms(frame: pd.DataFrame, transforms: dict[str, str], table: str,
                             confidence_values: dict[str, float] | None = None,
                             fallback_transforms: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    result = frame.copy()
    log: dict[str, dict[str, Any]] = {}
    fallbacks = fallback_transforms or {}
    for column in result.columns:
        transform = transforms.get(column, fallbacks.get(column, "identity"))
        result[column], changed = _transform_series(result[column], transform, table,
                                                     str(column), confidence_values)
        log[str(column)] = {"transform": transform, "rows": len(result), "values_changed": changed}
    return result, log


def _mode_or_nan(values: pd.Series) -> float:
    present = values.dropna()
    if present.empty:
        return np.nan
    modes = present.mode()
    return float(modes.min())


def _fill_nearest_grid_values(grid: pd.DataFrame, column: str,
                              targets: np.ndarray, idw: bool = False) -> int:
    """Fill grid cells from nearest valid row/column neighbours, optionally IDW."""
    values = pd.to_numeric(grid[column], errors="coerce").to_numpy(dtype=np.float64).copy()
    missing = ~np.isfinite(values)
    if not missing.any():
        return 0
    valid_indices = np.flatnonzero(~missing)
    if not len(valid_indices):
        return 0
    from sklearn.neighbors import KDTree
    coordinates = targets.astype(np.float64)
    tree = KDTree(coordinates[valid_indices])
    query_coordinates = coordinates[missing]
    if idw:
        k = min(8, len(valid_indices))
        distances, neighbours = tree.query(query_coordinates, k=k)
        neighbour_values = values[valid_indices[neighbours]]
        exact = distances[:, 0] <= 1e-12
        weights = 1.0 / np.maximum(distances, 1e-12) ** 2
        estimates = (weights * neighbour_values).sum(axis=1) / weights.sum(axis=1)
        estimates[exact] = neighbour_values[exact, 0]
    else:
        neighbours = tree.query(query_coordinates, k=1, return_distance=False).ravel()
        estimates = values[valid_indices[neighbours]]
    values[missing] = estimates
    grid[column] = values
    return int(missing.sum())


def _fit_grid_coordinates(grid: pd.DataFrame, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit a plane from row/column to geographic coordinates for missing cells."""
    lat_values = pd.to_numeric(grid["lat"], errors="coerce").to_numpy(dtype=np.float64)
    lon_values = pd.to_numeric(grid["lon"], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(lat_values) & np.isfinite(lon_values)
    if valid.sum() < 3:
        raise ValueError("terrain needs at least three valid lat/lon cells to infer grid geometry")
    design = np.column_stack((np.ones(int(valid.sum())), targets[valid]))
    lat_fit, *_ = np.linalg.lstsq(design, lat_values[valid], rcond=None)
    lon_fit, *_ = np.linalg.lstsq(design, lon_values[valid], rcond=None)
    full_design = np.column_stack((np.ones(len(targets)), targets))
    return full_design @ lat_fit, full_design @ lon_fit


def clean_terrain(raw_dir: str | Path, schema_path: str | Path | None = None,
                  report_path: str | Path | None = None) -> pd.DataFrame:
    schema = read_schema(schema_path)
    spec = schema["terrain"]
    raw = pd.read_csv(Path(raw_dir) / spec["file"])
    source = spec["columns"]
    wanted = {canonical: raw_name for canonical, raw_name in source.items()
              if canonical != "fractions_prefix"}
    missing_columns = [name for name in wanted.values() if name not in raw.columns]
    if missing_columns:
        raise ValueError(f"terrain columns missing per schema: {missing_columns}")
    frame = raw[[*wanted.values()]].rename(columns={v: k for k, v in wanted.items()}).copy()
    fraction_mapping = spec.get("fraction_columns")
    if fraction_mapping:
        missing_fraction_columns = [name for name in fraction_mapping.values() if name not in raw.columns]
        if missing_fraction_columns:
            raise ValueError(f"terrain fraction columns missing per schema: {missing_fraction_columns}")
        fraction_raw = list(fraction_mapping.values())
        fraction_names = list(fraction_mapping.keys())
        fractions_frame = raw[fraction_raw].rename(
            columns={raw_name: canonical for canonical, raw_name in fraction_mapping.items()})
        frame = pd.concat([frame, fractions_frame.reset_index(drop=True)], axis=1)
    else:
        prefix = source.get("fractions_prefix", "")
        fraction_raw = [c for c in raw.columns if prefix and c.startswith(prefix)]
        fraction_names = fraction_raw.copy()
        frame = pd.concat([frame, raw[fraction_raw].reset_index(drop=True)], axis=1)
    raw_rows = len(frame)
    frame = frame.drop_duplicates().reset_index(drop=True)
    exact_duplicates = raw_rows - len(frame)
    for col in ("row", "col", "lat", "lon", "elevation_m", "landcover_class", *fraction_names):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    transforms = spec.get("transforms", {})
    fraction_fallbacks = {col: transforms.get("fractions_prefix", "identity") for col in fraction_names}
    frame, transform_log = _apply_schema_transforms(frame, transforms, "terrain",
                                                     fallback_transforms=fraction_fallbacks)
    missing_before = frame.isna().sum().to_dict()
    bad_index = frame["row"].isna() | frame["col"].isna()
    bad_index |= (frame["row"] < 0) | (frame["row"] >= GRID_N) | (frame["col"] < 0) | (frame["col"] >= GRID_N)
    invalid_index_rows = int(bad_index.sum())
    frame = frame.loc[~bad_index].copy()
    for col in ("row", "col"):
        if (frame[col] % 1 != 0).any():
            raise ValueError(f"terrain {col} values must be integers; configure round_to_integer in schema")
        frame[col] = frame[col].astype(int)

    aggregations = {column: (_mode_or_nan if column == "landcover_class" else "mean")
                    for column in frame.columns if column not in {"row", "col"}}
    cell_count_before_aggregation = len(frame)
    frame = frame.groupby(["row", "col"], as_index=False, sort=True).agg(aggregations)
    cell_duplicates = cell_count_before_aggregation - len(frame)

    expected_index = pd.MultiIndex.from_product((range(GRID_N), range(GRID_N)), names=("row", "col"))
    current_index = pd.MultiIndex.from_frame(frame[["row", "col"]])
    missing_index = expected_index.difference(current_index)
    missing_cells = len(missing_index)
    missing_fraction = missing_cells / float(GRID_N * GRID_N)
    if missing_fraction > 0.30:
        raise ValueError(f"terrain is missing {missing_fraction:.1%} of grid cells; maximum repairable is 30%")
    frame = frame.set_index(["row", "col"]).reindex(expected_index).reset_index()
    grid_targets = frame[["row", "col"]].to_numpy(dtype=np.float64)

    report = _report_read(report_path)
    report["terrain_cleaning"] = {"raw_rows": len(raw), "exact_duplicates_removed": exact_duplicates,
                                  "missing_by_column_before": missing_before,
                                  "invalid_row_col_rows_removed": invalid_index_rows,
                                  "duplicate_cell_rows_removed": cell_duplicates,
                                  "duplicate_rows_removed": exact_duplicates + cell_duplicates,
                                  "missing_grid_cells_before_imputation": missing_cells,
                                  "missing_grid_fraction_before_imputation": missing_fraction,
                                  "rows_after": len(frame)}
    spatial_cols = ["lat", "lon", "elevation_m", "landcover_class", *fraction_names]
    missing_by_field = {column: int(frame[column].isna().sum()) for column in spatial_cols}
    missing_pct_by_field = {column: count / float(GRID_N * GRID_N)
                            for column, count in missing_by_field.items()}
    too_sparse = {column: pct for column, pct in missing_pct_by_field.items() if pct > 0.30}
    if too_sparse:
        field, pct = max(too_sparse.items(), key=lambda item: item[1])
        raise ValueError(f"terrain field {field!r} is missing {pct:.1%} of grid cells; maximum repairable is 30%")

    coordinate_missing = frame["lat"].isna() | frame["lon"].isna()
    if coordinate_missing.any():
        fitted_lat, fitted_lon = _fit_grid_coordinates(frame, grid_targets)
        frame.loc[frame["lat"].isna(), "lat"] = fitted_lat[frame["lat"].isna().to_numpy()]
        frame.loc[frame["lon"].isna(), "lon"] = fitted_lon[frame["lon"].isna().to_numpy()]

    imputed_by_field = {column: missing_by_field[column] for column in spatial_cols}
    if missing_by_field["elevation_m"]:
        _fill_nearest_grid_values(frame, "elevation_m", grid_targets, idw=True)
    for column in ("landcover_class", *fraction_names):
        if missing_by_field[column]:
            _fill_nearest_grid_values(frame, column, grid_targets)
    if frame["elevation_m"].isna().any():
        raise ValueError("terrain elevation cannot be imputed: no valid elevation neighbours")
    if frame["landcover_class"].isna().any():
        raise ValueError("terrain landcover_class cannot be imputed: no valid class neighbours")
    if frame[["lat", "lon"]].isna().any().any():
        raise ValueError("terrain lat/lon cannot be imputed from available grid geometry")
    frame["landcover_class"] = frame["landcover_class"].astype(np.int16)
    elevation_out_of_range = int(((frame["elevation_m"] < -500) | (frame["elevation_m"] > 9000)).sum())
    fraction_out_of_range = {c: int(((frame[c] < 0) | (frame[c] > 1)).sum()) for c in fraction_names}
    for c in fraction_names:
        frame[c] = frame[c].fillna(0)
    report["terrain_cleaning"]["cells_imputed"] = missing_cells
    report["terrain_cleaning"]["cells_imputed_pct"] = 100.0 * missing_fraction
    report["terrain_cleaning"]["imputed_by_field"] = imputed_by_field
    report["terrain_cleaning"]["missing_percent_before_imputation_by_field"] = {
        column: 100.0 * pct for column, pct in missing_pct_by_field.items()}
    report["terrain_cleaning"]["spatial_cells_filled_by_column"] = imputed_by_field
    report["terrain_cleaning"]["spatial_elevation_cells_filled"] = imputed_by_field["elevation_m"]
    report["terrain_cleaning"]["transforms_applied"] = transform_log
    report["terrain_cleaning"]["elevation_out_of_range_after_transform"] = elevation_out_of_range
    report["terrain_cleaning"]["fraction_out_of_range_after_transform"] = fraction_out_of_range
    report["terrain_cleaning"]["rows_after"] = len(frame)
    _report_write(report_path, report)
    return frame.sort_values(["row", "col"]).reset_index(drop=True)


def clean_weather(raw_dir: str | Path, schema_path: str | Path | None = None,
                  report_path: str | Path | None = None) -> pd.DataFrame:
    schema = read_schema(schema_path)
    spec = schema["weather"]
    raw = pd.read_csv(Path(raw_dir) / spec["file"])
    mapping = spec["columns"]
    absent = [raw_name for raw_name in mapping.values() if raw_name not in raw.columns]
    if absent:
        raise ValueError(f"weather columns missing per schema: {absent}")
    df = raw[[*mapping.values()]].rename(columns={v: k for k, v in mapping.items()}).copy()
    transforms = spec.get("transforms", {})
    df, transform_log = _apply_schema_transforms(df, transforms, "weather")
    timezone = spec.get("timezone", "Asia/Kolkata")
    timestamp = pd.to_datetime(df.pop("time"), errors="coerce")
    try:
        if timestamp.dt.tz is None:
            timestamp = timestamp.dt.tz_localize(timezone, ambiguous="NaT", nonexistent="shift_forward")
        timestamp = timestamp.dt.tz_convert("UTC")
    except Exception as exc:
        raise ValueError(f"invalid weather timezone {timezone!r} from schema") from exc
    df.insert(0, "time_utc", timestamp)
    dropped_bad_time = int(df["time_utc"].isna().sum())
    df = df.dropna(subset=["time_utc"]).copy()
    for col in df.columns:
        if col != "time_utc":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    required = ("temp_c", "rh_pct", "rain_mm_hour", "wind_speed_ms", "wind_dir_deg",
                "wind_gust_ms", "soil_moisture", "vpd_kpa")
    missing_canonical = [col for col in required if col not in df]
    if missing_canonical:
        raise ValueError(f"weather schema must map canonical columns: {missing_canonical}")

    # Check for likely omitted/wrong unit transforms before physical range clipping.
    unit_warnings = []
    temp_median = float(df["temp_c"].median())
    wind_p99 = float(df["wind_speed_ms"].quantile(0.99))
    if np.isfinite(temp_median) and temp_median > 45.0:
        unit_warnings.append({"column": "temp_c", "statistic": "median", "value": temp_median,
                              "threshold": 45.0, "message": "temperature likely has an unconverted unit"})
    if np.isfinite(wind_p99) and wind_p99 > 40.0:
        unit_warnings.append({"column": "wind_speed_ms", "statistic": "p99", "value": wind_p99,
                              "threshold": 40.0, "message": "wind speed likely has an unconverted unit"})
    for warning in unit_warnings:
        warnings.warn(f"UNIT WARNING: {warning['message']} after schema transforms: "
                      f"{warning['statistic']}={warning['value']:.2f}; check weather.transforms",
                      RuntimeWarning, stacklevel=2)

    clip_counts = {}
    bounds = {"temp_c": (-60.0, 65.0), "rh_pct": (0.0, 100.0),
              "rain_mm_hour": (0.0, 300.0), "wind_speed_ms": (0.0, 80.0),
              "wind_gust_ms": (0.0, 100.0), "soil_moisture": (0.0, 1.0),
              "vpd_kpa": (0.0, 20.0)}
    for col, (lo, hi) in bounds.items():
        vals = df[col]
        clip_counts[col] = int(((vals < lo) | (vals > hi)).sum())
        df[col] = vals.clip(lo, hi)

    timestamp_duplicate_rows = int(df["time_utc"].duplicated(keep="first").sum())
    exact_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    exact_duplicates = exact_before - len(df)
    time_dupes = timestamp_duplicate_rows
    # Circular mean for direction prevents a 359/1-degree pair averaging to 180.
    radians = np.radians(df["wind_dir_deg"].to_numpy(dtype=np.float64))
    df["_wind_sin"], df["_wind_cos"] = np.sin(radians), np.cos(radians)
    agg = {c: "mean" for c in df.columns if c not in {"time_utc", "wind_dir_deg"}}
    grouped = df.groupby("time_utc", as_index=False).agg(agg)
    grouped["wind_dir_deg"] = (np.degrees(np.arctan2(grouped.pop("_wind_sin"),
                                                        grouped.pop("_wind_cos"))) + 360) % 360
    df = grouped.sort_values("time_utc").set_index("time_utc")
    defaults = {"temp_c": 20.0, "rh_pct": 50.0, "rain_mm_hour": 0.0,
                "wind_speed_ms": 0.0, "wind_dir_deg": 0.0, "wind_gust_ms": 0.0,
                "soil_moisture": 0.3, "vpd_kpa": 0.0}
    missing_before = df.isna().sum().to_dict()
    df = df.interpolate(method="time", limit_direction="forward").ffill()
    all_missing_filled = {}
    for col, default in defaults.items():
        count = int(df[col].isna().sum())
        all_missing_filled[col] = count
        df[col] = df[col].fillna(default)
    df = df.reset_index()
    report = _report_read(report_path)
    report["weather_cleaning"] = {
        "source_file": spec["file"], "raw_rows": len(raw), "bad_timestamps_removed": dropped_bad_time,
        "exact_duplicate_rows_removed": exact_duplicates, "duplicate_timestamp_rows_collapsed": time_dupes,
        "timezone": {"configured": timezone, "assumed_for_naive_values": timezone,
                     "canonical": "UTC", "rows_converted": len(df)},
        "transforms_applied": transform_log,
        "unit_warnings": unit_warnings,
        "out_of_range_values_clipped": clip_counts, "missing_values_before_impute": missing_before,
        "all_missing_cells_filled_with_default": all_missing_filled, "rows_after": len(df),
        "range_utc": [df.time_utc.min().isoformat(), df.time_utc.max().isoformat()]}
    _report_write(report_path, report)
    return df


def _cross_satellite_dedupe(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Cluster same-day detections within 375 m and 90 min using a spatial hash."""
    if df.empty:
        return df.copy(), 0
    work = df.sort_values("time_utc").reset_index(drop=True)
    n = len(work)
    parent = np.arange(n, dtype=np.int64)
    sizes = np.ones(n, dtype=np.int32)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if sizes[ra] < sizes[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        sizes[ra] += sizes[rb]

    lat0 = float(work["lat"].median())
    x = work["lon"].to_numpy(float) * (111_320.0 * np.cos(np.radians(lat0)))
    y = work["lat"].to_numpy(float) * 111_320.0
    epoch_min = ((work["time_utc"] - pd.Timestamp("1970-01-01", tz="UTC")) /
                 pd.Timedelta(minutes=1)).to_numpy(dtype=np.int64)
    dates = work["time_utc"].dt.strftime("%Y-%m-%d").to_numpy()
    buckets: dict[tuple[str, int, int], list[int]] = {}
    for i in range(n):
        bx, by = math_floor(x[i] / 375.0), math_floor(y[i] / 375.0)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((dates[i], bx + dx, by + dy), ()):
                    if (work.at[i, "satellite"] != work.at[j, "satellite"] and
                            epoch_min[i] - epoch_min[j] <= 90 and
                            (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2 <= 375.0 ** 2):
                        union(i, j)
        buckets.setdefault((dates[i], bx, by), []).append(i)

    roots = np.fromiter((find(i) for i in range(n)), dtype=np.int64, count=n)
    work["_cluster"] = roots
    chosen, satellites = [], []
    for _, group in work.groupby("_cluster", sort=False):
        priority = group.sort_values(["confidence", "frp", "time_utc"], ascending=[False, False, True])
        chosen.append(int(priority.index[0]))
        satellites.append((int(priority.index[0]), "|".join(sorted(set(group["satellite"].astype(str))))))
    output = work.loc[chosen].copy()
    source_by_idx = dict(satellites)
    output["source"] = [source_by_idx[i] for i in chosen]
    output = output.drop(columns="_cluster").reset_index(drop=True)
    return output, n - len(output)


def math_floor(value: float) -> int:
    return int(np.floor(value))


def load_fires(raw_dir: str | Path, schema_path: str | Path | None = None,
               grid_frame: pd.DataFrame | None = None, wide_npz: str | Path | None = None,
               report_path: str | Path | None = None) -> pd.DataFrame:
    """Read six archive/NRT FIRMS exports and normalize to the contract columns."""
    from sklearn.neighbors import KDTree

    schema = read_schema(schema_path)
    if grid_frame is None:
        grid_frame = clean_terrain(raw_dir, schema_path, report_path)
    spec = schema["firms"]
    mapping, conf_mapping = spec["columns"], spec["confidence_values"]
    transforms = spec.get("transforms", {})
    paths = sorted((Path(raw_dir) / "firms").rglob("*.csv"))
    pieces, file_counts, missing_type_counts = [], {}, {}
    exact_removed_per_file = {}
    transform_totals: dict[str, dict[str, Any]] = {}
    for path in paths:
        raw = pd.read_csv(path, dtype={mapping["acq_time"]: "string"})
        file_counts[str(path.relative_to(raw_dir))] = len(raw)
        missing_type_counts[str(path.relative_to(raw_dir))] = (
            len(raw) if mapping["type"] not in raw.columns else int(raw[mapping["type"]].isna().sum()))
        exact_before = len(raw)
        raw = raw.drop_duplicates().copy()
        exact_removed_per_file[str(path.relative_to(raw_dir))] = exact_before - len(raw)
        canonical = {}
        for name, raw_col in mapping.items():
            if raw_col in raw.columns:
                canonical[name] = raw[raw_col]
            elif name == "type":
                canonical[name] = 0  # NRT exports omit type; keep as unspecified vegetation.
            elif name == "version":
                canonical[name] = ""
            else:
                raise ValueError(f"FIRMS field {raw_col!r} missing from {path}")
        one = pd.DataFrame(canonical)
        one, one_transform_log = _apply_schema_transforms(one, transforms, "firms", conf_mapping)
        for col, record in one_transform_log.items():
            total = transform_totals.setdefault(col, {"transform": record["transform"],
                                                       "rows": 0, "values_changed": 0})
            total["rows"] += record["rows"]
            total["values_changed"] += record["values_changed"]
        times = one["acq_time"].astype("string").str.replace(r"\.0$", "", regex=True).str.zfill(4)
        one["time_utc"] = pd.to_datetime(one["acq_date"].astype(str) + " " + times,
                                         format="%Y-%m-%d %H%M", utc=True, errors="coerce")
        one["lat"] = pd.to_numeric(one["lat"], errors="coerce")
        one["lon"] = pd.to_numeric(one["lon"], errors="coerce")
        one["frp"] = pd.to_numeric(one["frp"], errors="coerce").fillna(0)
        one["confidence"] = pd.to_numeric(one["confidence"], errors="coerce").fillna(0).clip(0, 1)
        one["type"] = pd.to_numeric(one["type"], errors="coerce").fillna(0).astype(int)
        one["_archive"] = "archive" in path.name.lower()
        one["_file"] = str(path.relative_to(raw_dir))
        pieces.append(one)

    raw_total = sum(file_counts.values())
    all_rows = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(
        columns=["time_utc", "lat", "lon", "frp", "confidence", "satellite", "type", "_archive", "_file"])
    parsed_before = len(all_rows)
    all_rows = all_rows.dropna(subset=["time_utc", "lat", "lon"]).copy()
    parse_dropped = parsed_before - len(all_rows)
    # Deduplicate exact normalized copies within the archive/NRT stream first.
    exact_cols = ["time_utc", "lat", "lon", "satellite", "confidence", "frp", "type", "_archive"]
    exact_before = len(all_rows)
    all_rows = all_rows.drop_duplicates(subset=exact_cols, keep="first").copy()
    exact_removed_combined = exact_before - len(all_rows)

    all_rows["_date"] = all_rows["time_utc"].dt.strftime("%Y-%m-%d")
    all_rows["_minute"] = all_rows["time_utc"].dt.strftime("%H%M")
    all_rows["_lat_key"] = all_rows["lat"].round(4)
    all_rows["_lon_key"] = all_rows["lon"].round(4)
    all_rows = all_rows.sort_values(["_archive", "confidence", "frp"],
                                    ascending=[False, False, False], kind="mergesort")
    archive_key = ["satellite", "_date", "_minute", "_lat_key", "_lon_key"]
    archive_nrt_before = len(all_rows)
    all_rows = all_rows.drop_duplicates(subset=archive_key, keep="first").copy()
    archive_nrt_removed = archive_nrt_before - len(all_rows)

    all_rows, cross_sat_removed = _cross_satellite_dedupe(all_rows)
    after_cross_sat = len(all_rows)
    low_mask = all_rows["confidence"] <= float(conf_mapping.get("l", 0.3))
    low_removed = int(low_mask.sum())
    all_rows = all_rows.loc[~low_mask].copy()
    nonveg_mask = all_rows["type"] != 0
    nonveg_removed = int(nonveg_mask.sum())
    all_rows = all_rows.loc[~nonveg_mask].copy()

    # Cell lookup uses the actual cell-center coordinates and an allowed offline KDTree.
    sim_coords = grid_frame[["lat", "lon"]].to_numpy(dtype=np.float64)
    lat_ref = float(np.nanmean(sim_coords[:, 0]))
    scale = np.array([111_320.0, 111_320.0 * np.cos(np.radians(lat_ref))])
    sim_xy = sim_coords * scale
    fire_xy = all_rows[["lat", "lon"]].to_numpy(dtype=np.float64) * scale
    sim_tree = KDTree(sim_xy)
    dist, indices = sim_tree.query(fire_xy, k=1)
    grid_rows = grid_frame.iloc[indices[:, 0]]["row"].to_numpy(int)
    grid_cols = grid_frame.iloc[indices[:, 0]]["col"].to_numpy(int)
    in_grid = dist[:, 0] <= (100 * np.sqrt(2) / 2)

    all_rows["row"] = np.where(in_grid, grid_rows, -1)
    all_rows["col"] = np.where(in_grid, grid_cols, -1)
    all_rows["in_grid"] = in_grid
    all_rows["source"] = all_rows.get("source", all_rows["satellite"].astype(str))
    if wide_npz is not None and Path(wide_npz).exists():
        with np.load(wide_npz) as wide:
            lat_grid, lon_grid = wide["lat"], wide["lon"]
        h, w = lat_grid.shape
        wide_xy = np.column_stack((lat_grid.ravel(), lon_grid.ravel())) * scale
        wide_tree = KDTree(wide_xy)
        wide_dist, wide_idx = wide_tree.query(fire_xy, k=1)
        wide_ok = wide_dist[:, 0] <= (100 * np.sqrt(2) / 2)
        wide_row, wide_col = np.divmod(wide_idx[:, 0], w)
        all_rows["wide_row"] = np.where(wide_ok, wide_row, -1)
        all_rows["wide_col"] = np.where(wide_ok, wide_col, -1)
    else:
        all_rows["wide_row"] = -1
        all_rows["wide_col"] = -1
    result = all_rows[["time_utc", "lat", "lon", "row", "col", "in_grid", "confidence", "frp", "source",
                       "wide_row", "wide_col"]].sort_values("time_utc").reset_index(drop=True)
    # The base contract remains the leading column set; wide indices are explicit extensions.
    result = result[[*FIRE_COLUMNS, "wide_row", "wide_col"]]

    report = _report_read(report_path)
    report["firms_cleaning"] = {
        "raw_rows_per_file": file_counts, "raw_rows_total": raw_total,
        "exact_duplicate_rows_removed_per_file": exact_removed_per_file,
        "parse_invalid_rows_removed": parse_dropped, "rows_after_parse": parsed_before - parse_dropped,
        "exact_duplicates_removed_after_harmonization": exact_removed_combined,
        "rows_after_exact_dedup": exact_before - exact_removed_combined,
        "archive_preferred_over_nrt_duplicates_removed": archive_nrt_removed,
        "rows_after_archive_nrt_dedup": archive_nrt_before - archive_nrt_removed,
        "cross_satellite_duplicates_removed": cross_sat_removed, "rows_after_cross_satellite_dedup": after_cross_sat,
        "low_confidence_detections_removed": low_removed,
        "nonvegetation_type_detections_removed": nonveg_removed,
        "missing_nrt_type_values_defaulted_to_vegetation": int(sum(missing_type_counts.values())),
        "missing_type_values_per_file": missing_type_counts,
        "transforms_applied": transform_totals,
        "final_rows": len(result), "final_in_grid_rows": int(result["in_grid"].sum()),
        "final_wide_rows": int((result["wide_row"] >= 0).sum()),
        "columns": list(result.columns)}
    _report_write(report_path, report)
    return result


if __name__ == "__main__":
    import tempfile
    from fireline.testworld import make_grid
    g = make_grid(seed=0)
    with tempfile.TemporaryDirectory() as d:
        report = Path(d) / "report.json"
        t = clean_terrain("data/raw", report_path=report)
        w = clean_weather("data/raw", report_path=report)
        f = load_fires("data/raw", grid_frame=t, wide_npz=Path("data/raw/wide/wide_terrain.npz"),
                       report_path=report)
        print(f"clean smoke ok: terrain={len(t)}, weather={len(w)}, fires={len(f)}, grid={g.shape}")
