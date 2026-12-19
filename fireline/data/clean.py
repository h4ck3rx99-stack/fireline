"""Schema-driven cleaning for the local terrain, weather and FIRMS inputs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fireline.contracts import FIRE_COLUMNS, GRID_N

DEFAULT_SCHEMA = Path(__file__).resolve().parents[1] / "config" / "schema.yaml"


def read_schema(schema_path: str | Path | None = None) -> dict[str, Any]:
    """Read schema.yaml, stored as JSON (a valid YAML subset, using stdlib only)."""
    path = Path(schema_path) if schema_path is not None else DEFAULT_SCHEMA
    return json.loads(path.read_text(encoding="utf-8"))


def _report_read(report_path: str | Path) -> dict[str, Any]:
    path = Path(report_path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _report_write(report_path: str | Path, report: dict[str, Any]) -> None:
    path = Path(report_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")


def clean_terrain(raw_dir: str | Path, schema_path: str | Path | None = None,
                  report_path: str | Path = "runs/cleaning_report.json") -> pd.DataFrame:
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
    prefix = source["fractions_prefix"]
    fractions = [c for c in raw.columns if c.startswith(prefix)]
    frame = pd.concat([frame, raw[fractions].reset_index(drop=True)], axis=1)
    before = len(frame)
    frame = frame.drop_duplicates().reset_index(drop=True)
    exact_duplicates = before - len(frame)
    for col in ("row", "col", "lat", "lon", "elevation_m", "landcover_class", *fractions):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    missing_before = frame.isna().sum().to_dict()
    bad_index = frame["row"].isna() | frame["col"].isna()
    bad_index |= (frame["row"] < 0) | (frame["row"] >= GRID_N) | (frame["col"] < 0) | (frame["col"] >= GRID_N)
    invalid_index_rows = int(bad_index.sum())
    frame = frame.loc[~bad_index].copy()
    frame["row"] = frame["row"].round().astype(int)
    frame["col"] = frame["col"].round().astype(int)
    cell_duplicates = int(frame.duplicated(["row", "col"], keep="first").sum())
    frame = frame.drop_duplicates(["row", "col"], keep="first").reset_index(drop=True)
    report = _report_read(report_path)
    report["terrain_cleaning"] = {"raw_rows": len(raw), "exact_duplicates_removed": exact_duplicates,
                                  "missing_by_column_before": missing_before,
                                  "invalid_row_col_rows_removed": invalid_index_rows,
                                  "duplicate_cell_rows_removed": cell_duplicates,
                                  "rows_after": len(frame)}
    spatial_fills = {}
    spatial_cols = ["lat", "lon", "elevation_m", "landcover_class", *fractions]
    coords = frame[["row", "col"]].to_numpy(dtype=np.float64)
    for col in spatial_cols:
        missing = frame[col].isna().to_numpy()
        fill_count = int(missing.sum())
        spatial_fills[col] = fill_count
        if fill_count:
            valid = frame[col].notna().to_numpy()
            if not valid.any():
                default = 80 if col == "landcover_class" else (0.0 if col.startswith("frac") else np.nan)
                if np.isfinite(default):
                    frame.loc[missing, col] = default
            else:
                from sklearn.neighbors import KDTree
                nearest = KDTree(coords[valid]).query(coords[missing], k=1, return_distance=False).ravel()
                frame.loc[missing, col] = frame.loc[valid, col].to_numpy()[nearest]
    if frame["elevation_m"].isna().any():
        frame["elevation_m"] = frame["elevation_m"].fillna(0.0)
    if frame["lat"].isna().any():
        frame["lat"] = frame["lat"].fillna(0.0)
    if frame["lon"].isna().any():
        frame["lon"] = frame["lon"].fillna(0.0)
    if frame["landcover_class"].isna().any():
        frame["landcover_class"] = frame["landcover_class"].fillna(80)
    elevation_clip_count = int(((frame["elevation_m"] < -500) | (frame["elevation_m"] > 9000)).sum())
    frame["elevation_m"] = frame["elevation_m"].clip(-500, 9000)
    frame["landcover_class"] = frame["landcover_class"].round().astype(np.int16)
    fraction_clipped = {}
    for c in fractions:
        fraction_clipped[c] = int(((frame[c] < 0) | (frame[c] > 1)).sum())
        frame[c] = frame[c].fillna(0).clip(0, 1)
    report["terrain_cleaning"]["spatial_cells_filled_by_column"] = spatial_fills
    report["terrain_cleaning"]["spatial_elevation_cells_filled"] = spatial_fills["elevation_m"]
    report["terrain_cleaning"]["elevation_out_of_range_cells_clipped"] = elevation_clip_count
    report["terrain_cleaning"]["fraction_out_of_range_cells_clipped"] = fraction_clipped
    report["terrain_cleaning"]["rows_after"] = len(frame)
    _report_write(report_path, report)
    return frame.sort_values(["row", "col"]).reset_index(drop=True)


def clean_weather(raw_dir: str | Path, schema_path: str | Path | None = None,
                  report_path: str | Path = "runs/cleaning_report.json") -> pd.DataFrame:
    schema = read_schema(schema_path)
    spec = schema["weather"]
    raw = pd.read_csv(Path(raw_dir) / spec["file"])
    mapping = spec["columns"]
    absent = [raw_name for raw_name in mapping.values() if raw_name not in raw.columns]
    if absent:
        raise ValueError(f"weather columns missing per schema: {absent}")
    df = raw[[*mapping.values()]].rename(columns={v: k for k, v in mapping.items()}).copy()
    timestamp = pd.to_datetime(df.pop("time"), errors="coerce")
    if timestamp.dt.tz is None:
        timestamp = timestamp.dt.tz_localize("Asia/Kolkata", ambiguous="NaT", nonexistent="shift_forward")
    df.insert(0, "time_utc", timestamp.dt.tz_convert("UTC"))
    dropped_bad_time = int(df["time_utc"].isna().sum())
    df = df.dropna(subset=["time_utc"]).copy()
    df = df.rename(columns={"wind_kmh": "wind_speed_ms", "gust_kmh": "wind_gust_ms",
                            "rain_mm_hour": "rain_mm_hour"})
    for col in df.columns:
        if col != "time_utc":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Unit transforms are specified in schema.yaml; canonical units are SI.
    df["wind_speed_ms"] = df["wind_speed_ms"] / 3.6
    df["wind_gust_ms"] = df["wind_gust_ms"] / 3.6
    df["wind_dir_deg"] = df["wind_dir_deg"] % 360.0
    clip_counts = {}
    bounds = {"temp_c": (-60.0, 65.0), "rh_pct": (0.0, 100.0),
              "rain_mm_hour": (0.0, 300.0), "wind_speed_ms": (0.0, 80.0),
              "wind_gust_ms": (0.0, 100.0), "soil_moisture": (0.0, 1.0),
              "vpd_kpa": (0.0, 20.0)}
    for col, (lo, hi) in bounds.items():
        vals = df[col]
        clip_counts[col] = int(((vals < lo) | (vals > hi)).sum())
        df[col] = vals.clip(lo, hi)

    exact_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    exact_duplicates = exact_before - len(df)
    time_dupes = int(df["time_utc"].duplicated(keep=False).sum())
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
        "unit_conversions": {"wind_kmh_to_ms": len(df), "gust_kmh_to_ms": len(df),
                             "local_Asia_Kolkata_to_UTC": len(df)},
        "out_of_range_values_clipped": clip_counts, "missing_values_before_impute": missing_before,
        "all_missing_cells_filled_with_default": all_missing_filled, "rows_after": len(df),
        "range_utc": [df.time_utc.min().isoformat(), df.time_utc.max().isoformat()]}
    _report_write(report_path, report)
    return df


def _confidence_values(raw: pd.Series, mapping: dict[str, float]) -> pd.Series:
    text = raw.astype("string").str.strip().str.lower()
    result = text.map(mapping)
    numeric = pd.to_numeric(text, errors="coerce")
    numeric = numeric.where(numeric <= 1.0, numeric / 100.0)
    return result.fillna(numeric).fillna(0.0).clip(0, 1)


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
               report_path: str | Path = "runs/cleaning_report.json") -> pd.DataFrame:
    """Read six archive/NRT FIRMS exports and normalize to the contract columns."""
    from sklearn.neighbors import KDTree

    schema = read_schema(schema_path)
    if grid_frame is None:
        grid_frame = clean_terrain(raw_dir, schema_path, report_path)
    spec = schema["firms"]
    mapping, conf_mapping = spec["columns"], spec["confidence_values"]
    paths = sorted((Path(raw_dir) / "firms").rglob("*.csv"))
    pieces, file_counts, missing_type_counts = [], {}, {}
    exact_removed_per_file = {}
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
        times = one["acq_time"].astype("string").str.replace(r"\.0$", "", regex=True).str.zfill(4)
        one["time_utc"] = pd.to_datetime(one["acq_date"].astype(str) + " " + times,
                                         format="%Y-%m-%d %H%M", utc=True, errors="coerce")
        one["lat"] = pd.to_numeric(one["lat"], errors="coerce")
        one["lon"] = pd.to_numeric(one["lon"], errors="coerce")
        one["frp"] = pd.to_numeric(one["frp"], errors="coerce").fillna(0).clip(lower=0)
        one["confidence"] = _confidence_values(one["confidence"], conf_mapping)
        one["satellite"] = one["satellite"].astype(str).str.strip()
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
