"""End-to-end ingest test, including column renames through schema.yaml only."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from fireline.contracts import FEATURE_COLUMNS
from fireline.data.clean import clean_terrain, clean_weather, read_schema
from fireline.data.grid import load_weather, load_world, resample_weather
from fireline.data.ingest import ingest
from fireline.testworld import make_grid


def _synthetic_raw(root, schema_path):
    raw = root / "raw"
    raw.mkdir()
    schema = read_schema()
    # All input headers change; the pipeline follows only this edited schema.
    terrain_rename = {"row": "r_index", "col": "c_index", "lat": "latitude_new",
                      "lon": "longitude_new", "elevation_m": "height_local",
                      "landcover_class": "cover_id", "fractions_prefix": "pwc_"}
    weather_rename = {k: f"weather_{i}" for i, k in enumerate(schema["weather"]["columns"])}
    firms_rename = {k: f"detection_{i}" for i, k in enumerate(schema["firms"]["columns"])}
    schema["terrain"]["columns"] = terrain_rename
    schema["terrain"]["fraction_columns"] = {
        f"frac_wc{cls}": f"world_fraction_{cls}" for cls in schema["worldcover_classes"]
    }
    schema["weather"]["columns"] = weather_rename
    schema["firms"]["columns"] = firms_rename
    schema["firms"]["transforms"]["frp"] = "multiply_by_2"
    schema["terrain"]["file"] = "terrain_input.csv"
    schema["weather"]["file"] = "weather_input.csv"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")

    grid = make_grid(seed=13)
    to_wc = {0: 80, 1: 30, 2: 20, 3: 10, 4: 40, 5: 90}
    cover = np.vectorize(to_wc.get)(grid.fuel_class).astype(int)
    rows, cols = np.mgrid[0:64, 0:64]
    terrain = {"r_index": rows.ravel(), "c_index": cols.ravel(),
               "latitude_new": grid.lat.ravel(), "longitude_new": grid.lon.ravel(),
               "height_local": grid.elevation_m.ravel(), "cover_id": cover.ravel()}
    for cls in schema["worldcover_classes"]:
        terrain[f"world_fraction_{cls}"] = (cover == cls).astype(float).ravel()
    pd.DataFrame(terrain).to_csv(raw / "terrain_input.csv", index=False)

    weather_values = {
        weather_rename["time"]: [f"2024-02-01T{hour:02d}:00" for hour in (*range(4), *range(12, 16))],
        weather_rename["temp_c"]: [19.0, 20.0, 21.0, 22.0, 25.0, 25.0, 25.0, 25.0],
        weather_rename["rh_pct"]: [70.0, 65.0, 60.0, 55.0, 30.0, 30.0, 30.0, 30.0],
        weather_rename["rain_mm_hour"]: [0.0] * 8,
        weather_rename["wind_speed_ms"]: [18.0, 18.0, 10.8, 10.8, 10.8, 10.8, 10.8, 10.8],
        weather_rename["wind_dir_deg"]: [359.0, 1.0, 180.0, 180.0, 180.0, 180.0, 180.0, 180.0],
        weather_rename["wind_gust_ms"]: [25.2, 25.2, 18.0, 18.0, 18.0, 18.0, 18.0, 18.0],
        weather_rename["soil_moisture"]: [0.3, 0.31, 0.32, 0.33, 0.7, 0.71, 0.72, 0.73],
        weather_rename["vpd_kpa"]: [0.2, 0.3, 0.5, 0.7, 1.0, 1.0, 1.0, 1.0],
    }
    pd.DataFrame(weather_values).to_csv(raw / "weather_input.csv", index=False)

    fire_dir = raw / "firms" / "synthetic"
    fire_dir.mkdir(parents=True)
    location = (float(grid.lat[32, 32]), float(grid.lon[32, 32]))
    archive = {firms_rename["lat"]: location[0], firms_rename["lon"]: location[1],
               firms_rename["acq_date"]: "2024-02-01", firms_rename["acq_time"]: "1200",
               firms_rename["satellite"]: "N20", firms_rename["confidence"]: "n",
               firms_rename["frp"]: 4.0, firms_rename["type"]: 0, firms_rename["version"]: "2"}
    nrt = {firms_rename["lat"]: location[0], firms_rename["lon"]: location[1],
           firms_rename["acq_date"]: "2024-02-01", firms_rename["acq_time"]: "1245",
           firms_rename["satellite"]: "N21", firms_rename["confidence"]: "h",
           firms_rename["frp"]: 8.0, firms_rename["version"]: "2.0NRT"}
    pd.DataFrame([archive]).to_csv(fire_dir / "fire_archive_synthetic.csv", index=False)
    pd.DataFrame([nrt]).to_csv(fire_dir / "fire_nrt_synthetic.csv", index=False)
    return raw


def test_ingest_supports_renamed_columns_from_schema(tmp_path):
    schema_path = tmp_path / "schema.yaml"
    raw = _synthetic_raw(tmp_path, schema_path)
    report = tmp_path / "runs" / "cleaning_report.json"
    paths = ingest(raw, tmp_path / "processed", schema_path, report)

    output = pd.read_csv(paths["features"])
    assert list(output.columns[:len(FEATURE_COLUMNS)]) == list(FEATURE_COLUMNS)
    assert len(output) == 64 * 64
    fires = pd.read_csv(paths["fires"])
    assert len(fires) == 1
    assert fires.loc[0, "source"] == "N20|N21"
    assert fires.loc[0, "frp"] == 16.0
    assert bool(fires.loc[0, "in_grid"])
    with np.load(paths["grid"]) as grid:
        assert grid["elevation_m"].shape == (64, 64)
    world = load_world(raw, schema_path, report_path=report)
    source = world.meta["fuel_moisture_source"]
    assert source["selection"] == "median_Feb-Apr_12:00-16:00_Asia-Kolkata"
    assert source["sample_count"] == 4
    assert abs(source["base_fuel_moisture"] - 0.196) < 0.01
    assert abs(world.meta["soil_moisture"] - 0.515) < 0.001
    assert abs(float(output.loc[0, "soil_moisture"]) - 0.515) < 0.001
    water = world.meta["water_mask"]
    assert np.all(world.fuel_moisture[water] == 1.0)
    slope_cells = world.burnable & (world.slope_deg >= 1.0)
    aspect = world.aspect_deg
    south = slope_cells & (np.abs((aspect - 180 + 180) % 360 - 180) < 45)
    north = slope_cells & (np.abs((aspect - 0 + 180) % 360 - 180) < 45)
    west = slope_cells & (np.abs((aspect - 270 + 180) % 360 - 180) < 45)
    east = slope_cells & (np.abs((aspect - 90 + 180) % 360 - 180) < 45)
    assert world.fuel_moisture[south].mean() > world.fuel_moisture[north].mean()
    assert world.fuel_moisture[west].mean() > world.fuel_moisture[east].mean()

    weather = load_weather(raw, schema_path, n_steps=7, report_path=report)
    assert len(weather) == 7
    assert weather[0].timestamp_utc == "2024-01-31T18:30:00+00:00"
    assert abs(weather[0].wind_speed_ms - 5.0) < 1e-5
    report_body = json.loads(report.read_text(encoding="utf-8"))
    assert report_body["firms_cleaning"]["cross_satellite_duplicates_removed"] == 1
    assert report_body["firms_cleaning"]["missing_nrt_type_values_defaulted_to_vegetation"] == 1
    assert report_body["firms_cleaning"]["transforms_applied"]["frp"]["values_changed"] == 2
    assert report_body["fuel_moisture"]["selection"] == "median_Feb-Apr_12:00-16:00_Asia-Kolkata"

    at_time = load_world(raw, schema_path, at_utc="2024-01-31T18:30:00Z", report_path=report)
    assert at_time.meta["fuel_moisture_source"]["selection"] == "requested_at_utc"
    assert at_time.meta["fuel_moisture_source"]["at_utc"] == "2024-01-31T18:30:00+00:00"
    assert at_time.meta["fuel_moisture_source"]["base_fuel_moisture"] != source["base_fuel_moisture"]


def test_schema_transforms_round_trip_renamed_fahrenheit_and_ms_weather(tmp_path):
    original_raw = tmp_path / "original"
    original_raw.mkdir()
    original_schema = read_schema()
    original_schema_path = tmp_path / "original_schema.yaml"
    original_schema_path.write_text(json.dumps(original_schema), encoding="utf-8")
    original_weather = {
        original_schema["weather"]["columns"]["time"]: ["2024-02-01T12:00"],
        original_schema["weather"]["columns"]["temp_c"]: [25.0],
        original_schema["weather"]["columns"]["rh_pct"]: [30.0],
        original_schema["weather"]["columns"]["rain_mm_hour"]: [1.0],
        original_schema["weather"]["columns"]["wind_speed_ms"]: [18.0],
        original_schema["weather"]["columns"]["wind_dir_deg"]: [270.0],
        original_schema["weather"]["columns"]["wind_gust_ms"]: [36.0],
        original_schema["weather"]["columns"]["soil_moisture"]: [0.4],
        original_schema["weather"]["columns"]["vpd_kpa"]: [1.2],
    }
    pd.DataFrame(original_weather).to_csv(original_raw / original_schema["weather"]["file"], index=False)

    twist_raw = tmp_path / "twist"
    twist_raw.mkdir()
    twist_schema = read_schema()
    twist_schema["weather"]["file"] = "renamed_weather.csv"
    twist_schema["weather"]["timezone"] = "UTC"
    twist_schema["weather"]["columns"] = {
        "time": "clock_utc", "temp_c": "air_temp_f", "rh_pct": "humidity_fraction",
        "rain_mm_hour": "rain_hour", "wind_speed_ms": "wind_m_s", "wind_dir_deg": "wind_from",
        "wind_gust_ms": "gust_m_s", "soil_moisture": "soil_fraction", "vpd_kpa": "vpd",
    }
    twist_schema["weather"]["units"] = {k: "fixture" for k in twist_schema["weather"]["columns"]}
    twist_schema["weather"]["transforms"] = {
        "time": "identity", "temp_c": "fahrenheit_to_celsius", "rh_pct": "fraction_to_percent",
        "rain_mm_hour": "identity", "wind_speed_ms": "identity", "wind_dir_deg": "wrap_360",
        "wind_gust_ms": "identity", "soil_moisture": "identity", "vpd_kpa": "identity",
    }
    twist_schema_path = tmp_path / "twist_schema.yaml"
    twist_schema_path.write_text(json.dumps(twist_schema), encoding="utf-8")
    twist_weather = {
        "clock_utc": ["2024-02-01T06:30"], "air_temp_f": [77.0], "humidity_fraction": [0.3],
        "rain_hour": [1.0], "wind_m_s": [5.0], "wind_from": [270.0], "gust_m_s": [10.0],
        "soil_fraction": [0.4], "vpd": [1.2],
    }
    pd.DataFrame(twist_weather).to_csv(twist_raw / "renamed_weather.csv", index=False)

    original = clean_weather(original_raw, original_schema_path, tmp_path / "original_report.json")
    twist = clean_weather(twist_raw, twist_schema_path, tmp_path / "twist_report.json")
    numeric_cols = ["temp_c", "rh_pct", "rain_mm_hour", "wind_speed_ms", "wind_dir_deg",
                    "wind_gust_ms", "soil_moisture", "vpd_kpa"]
    assert original.time_utc.iloc[0] == twist.time_utc.iloc[0]
    assert np.allclose(original[numeric_cols].iloc[0], twist[numeric_cols].iloc[0])
    report = json.loads((tmp_path / "twist_report.json").read_text(encoding="utf-8"))
    assert report["weather_cleaning"]["transforms_applied"]["temp_c"]["transform"] == "fahrenheit_to_celsius"
    assert report["weather_cleaning"]["transforms_applied"]["wind_speed_ms"]["transform"] == "identity"
    assert report["weather_cleaning"]["timezone"]["configured"] == "UTC"


def test_terrain_elevation_uses_configured_feet_transform(tmp_path):
    schema_path = tmp_path / "schema.yaml"
    raw = _synthetic_raw(tmp_path, schema_path)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    terrain_path = raw / schema["terrain"]["file"]
    terrain = pd.read_csv(terrain_path)
    terrain["elevation_feet"] = terrain.pop("height_local") / 0.3048
    schema["terrain"]["columns"]["elevation_m"] = "elevation_feet"
    schema["terrain"]["transforms"]["elevation_m"] = "multiply_by_0.3048"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    terrain.to_csv(terrain_path, index=False)
    cleaned = clean_terrain(raw, schema_path, tmp_path / "terrain_report.json")
    expected = float(terrain.loc[0, "elevation_feet"]) * 0.3048
    assert np.isclose(cleaned.loc[0, "elevation_m"], expected, atol=0.1)


def test_unknown_weather_transform_names_canonical_column(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    schema = read_schema()
    schema["weather"]["file"] = "weather.csv"
    schema["weather"]["transforms"]["temp_c"] = "convert_temperature_magic"
    schema_path = tmp_path / "schema.yaml"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    values = {
        schema["weather"]["columns"]["time"]: ["2024-02-01T12:00"],
        schema["weather"]["columns"]["temp_c"]: [25.0],
        schema["weather"]["columns"]["rh_pct"]: [30.0],
        schema["weather"]["columns"]["rain_mm_hour"]: [0.0],
        schema["weather"]["columns"]["wind_speed_ms"]: [18.0],
        schema["weather"]["columns"]["wind_dir_deg"]: [270.0],
        schema["weather"]["columns"]["wind_gust_ms"]: [25.2],
        schema["weather"]["columns"]["soil_moisture"]: [0.3],
        schema["weather"]["columns"]["vpd_kpa"]: [0.3],
    }
    pd.DataFrame(values).to_csv(raw / "weather.csv", index=False)
    with pytest.raises(ValueError, match="weather column 'temp_c'"):
        clean_weather(raw, schema_path, tmp_path / "report.json")


def test_weather_unit_sanity_guard_logs_before_clipping(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    schema = read_schema()
    schema["weather"]["file"] = "weather.csv"
    schema["weather"]["transforms"]["wind_speed_ms"] = "identity"
    schema_path = tmp_path / "schema.yaml"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    values = {
        schema["weather"]["columns"]["time"]: ["2024-02-01T12:00", "2024-02-01T13:00"],
        schema["weather"]["columns"]["temp_c"]: [80.0, 82.0],
        schema["weather"]["columns"]["rh_pct"]: [30.0, 35.0],
        schema["weather"]["columns"]["rain_mm_hour"]: [0.0, 0.0],
        schema["weather"]["columns"]["wind_speed_ms"]: [50.0, 55.0],
        schema["weather"]["columns"]["wind_dir_deg"]: [270.0, 270.0],
        schema["weather"]["columns"]["wind_gust_ms"]: [60.0, 65.0],
        schema["weather"]["columns"]["soil_moisture"]: [0.3, 0.3],
        schema["weather"]["columns"]["vpd_kpa"]: [0.3, 0.3],
    }
    pd.DataFrame(values).to_csv(raw / "weather.csv", index=False)
    report_path = tmp_path / "report.json"
    with pytest.warns(RuntimeWarning, match="UNIT WARNING"):
        cleaned = clean_weather(raw, schema_path, report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))["weather_cleaning"]
    assert {item["column"] for item in report["unit_warnings"]} == {"temp_c", "wind_speed_ms"}
    assert report["out_of_range_values_clipped"]["temp_c"] == 2
    assert cleaned["temp_c"].max() == 65.0


def test_ingest_repairs_messy_renamed_twist_rows(tmp_path):
    schema_path = tmp_path / "twist_schema.yaml"
    raw = _synthetic_raw(tmp_path, schema_path)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    terrain_spec, weather_spec = schema["terrain"], schema["weather"]
    terrain_path = raw / terrain_spec["file"]
    weather_path = raw / weather_spec["file"]

    # Build a smooth hourly reference so omitted weather rows should be
    # restored closely by the normal ten-minute time interpolation path.
    weather_columns = weather_spec["columns"]
    hours = np.arange(48, dtype=float)
    times = pd.date_range("2024-02-01T00:00", periods=len(hours), freq="h")
    reference_raw_weather = pd.DataFrame({
        weather_columns["time"]: times.strftime("%Y-%m-%dT%H:%M"),
        weather_columns["temp_c"]: 18.0 + hours * 0.04,
        weather_columns["rh_pct"]: 65.0 - hours * 0.1,
        weather_columns["rain_mm_hour"]: np.zeros(len(hours)),
        weather_columns["wind_speed_ms"]: 7.2 + hours * 0.02,
        weather_columns["wind_dir_deg"]: np.full(len(hours), 270.0),
        weather_columns["wind_gust_ms"]: 14.4 + hours * 0.04,
        weather_columns["soil_moisture"]: 0.3 + hours * 0.001,
        weather_columns["vpd_kpa"]: 0.5 + hours * 0.002,
    })
    reference_raw_weather.to_csv(weather_path, index=False)
    schema["weather"]["transforms"]["temp_c"] = "identity"
    schema["weather"]["transforms"]["wind_speed_ms"] = "kmh_to_ms"
    schema["weather"]["transforms"]["wind_gust_ms"] = "kmh_to_ms"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    baseline_grid = load_world(raw, schema_path, report_path=tmp_path / "baseline_report.json")
    baseline_weather = clean_weather(raw, schema_path, tmp_path / "baseline_report.json")
    baseline_ten_min = resample_weather(baseline_weather)

    # Twist units: Fahrenheit and m/s, then 10% dropped, 5% duplicated, shuffled.
    weather = pd.read_csv(weather_path)
    weather[weather_columns["temp_c"]] = (
        pd.to_numeric(weather[weather_columns["temp_c"]]) * 9.0 / 5.0 + 32.0).round(2)
    for canonical in ("wind_speed_ms", "wind_gust_ms"):
        weather[weather_columns[canonical]] = (
            pd.to_numeric(weather[weather_columns[canonical]]) / 3.6).round(3)
    schema["weather"]["transforms"].update({
        "temp_c": "fahrenheit_to_celsius", "wind_speed_ms": "identity", "wind_gust_ms": "identity"})
    schema_path.write_text(json.dumps(schema), encoding="utf-8")

    def drop_duplicate_shuffle(frame, seed):
        local_rng = np.random.default_rng(seed)
        kept = frame.iloc[np.flatnonzero(local_rng.random(len(frame)) >= 0.10)].copy()
        duplicate_count = max(1, int(round(len(kept) * 0.05)))
        duplicates = kept.sample(n=duplicate_count, random_state=seed)
        return pd.concat([kept, duplicates], ignore_index=True).sample(
            frac=1.0, random_state=seed + 1).reset_index(drop=True), kept

    terrain = pd.read_csv(terrain_path)
    messy_terrain, retained_terrain = drop_duplicate_shuffle(terrain, 31)
    # Add a repeated cell with changed measurements to exercise mean/mode
    # aggregation in addition to exact duplicate removal.
    repeated = retained_terrain.iloc[0].copy()
    height_column = terrain_spec["columns"]["elevation_m"]
    class_column = terrain_spec["columns"]["landcover_class"]
    repeated_row, repeated_col = int(repeated[terrain_spec["columns"]["row"]]), int(
        repeated[terrain_spec["columns"]["col"]])
    original_height = float(repeated[height_column])
    original_class = int(repeated[class_column])
    duplicate_a, duplicate_b = repeated.copy(), repeated.copy()
    duplicate_a[height_column] = original_height + 10.0
    duplicate_a[class_column] = 80 if original_class != 80 else 10
    duplicate_b[height_column] = original_height + 20.0
    messy_terrain = pd.concat([messy_terrain, duplicate_a.to_frame().T,
                               duplicate_b.to_frame().T], ignore_index=True)
    messy_terrain = messy_terrain.sample(frac=1.0, random_state=34).reset_index(drop=True)
    messy_terrain.to_csv(terrain_path, index=False)
    messy_weather, _ = drop_duplicate_shuffle(weather, 35)
    messy_weather.to_csv(weather_path, index=False)

    # A repeated FIRMS record must be removed even when the input is shuffled.
    firms_dir = raw / "firms" / "synthetic"
    archive_path = firms_dir / "fire_archive_synthetic.csv"
    archive = pd.read_csv(archive_path)
    archive = pd.concat([archive, archive.iloc[[0]]], ignore_index=True)
    archive.sample(frac=1.0, random_state=36).to_csv(archive_path, index=False)

    report_path = tmp_path / "runs" / "cleaning_report.json"
    paths = ingest(raw, tmp_path / "processed", schema_path, report_path)
    with np.load(paths["grid"]) as arrays:
        cleaned_elevation = arrays["elevation_m"]
        assert cleaned_elevation.shape == (64, 64)
        assert np.mean(np.abs(cleaned_elevation - baseline_grid.elevation_m)) < 10.0
    cleaned_terrain = clean_terrain(raw, schema_path, report_path)
    duplicate_cell = cleaned_terrain.set_index(["row", "col"]).loc[(repeated_row, repeated_col)]
    assert np.isclose(duplicate_cell["elevation_m"], original_height + 10.0)
    assert int(duplicate_cell["landcover_class"]) == original_class

    twist_weather = pd.read_csv(paths["weather"], parse_dates=["time_utc"])
    overlap = baseline_ten_min[["time_utc", "temp_c"]].merge(
        twist_weather[["time_utc", "temp_c"]], on="time_utc", suffixes=("_original", "_twist"))
    assert len(overlap) > 0
    assert float(np.abs(overlap["temp_c_original"] - overlap["temp_c_twist"]).mean()) < 0.03
    assert 15.0 < float(twist_weather["temp_c"].median()) < 25.0

    report = json.loads(report_path.read_text(encoding="utf-8"))
    terrain_report = report["terrain_cleaning"]
    assert terrain_report["exact_duplicates_removed"] > 0
    assert terrain_report["duplicate_cell_rows_removed"] >= 2
    assert terrain_report["cells_imputed"] > 0
    assert terrain_report["imputed_by_field"]["elevation_m"] == terrain_report["cells_imputed"]
    assert terrain_report["imputed_by_field"]["lat"] == terrain_report["cells_imputed"]
    assert terrain_report["imputed_by_field"]["landcover_class"] == terrain_report["cells_imputed"]
    assert terrain_report["imputed_by_field"]["frac_wc10"] == terrain_report["cells_imputed"]
    assert report["weather_cleaning"]["duplicate_timestamp_rows_collapsed"] > 0
    assert sum(report["firms_cleaning"]["exact_duplicate_rows_removed_per_file"].values()) > 0
    assert report["weather_cleaning"]["unit_warnings"] == []


def test_terrain_repair_rejects_more_than_thirty_percent_missing(tmp_path):
    schema_path = tmp_path / "schema.yaml"
    raw = _synthetic_raw(tmp_path, schema_path)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    terrain_path = raw / schema["terrain"]["file"]
    terrain = pd.read_csv(terrain_path)
    terrain.iloc[1300:].to_csv(terrain_path, index=False)
    with pytest.raises(ValueError, match="missing .*maximum repairable is 30%"):
        clean_terrain(raw, schema_path, tmp_path / "report.json")
