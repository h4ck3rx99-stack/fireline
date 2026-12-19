"""End-to-end ingest test, including column renames through schema.yaml only."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from fireline.contracts import FEATURE_COLUMNS
from fireline.data.clean import read_schema
from fireline.data.grid import load_weather, load_world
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
    schema["weather"]["columns"] = weather_rename
    schema["firms"]["columns"] = firms_rename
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
        terrain[f"pwc_{cls}"] = (cover == cls).astype(float).ravel()
    pd.DataFrame(terrain).to_csv(raw / "terrain_input.csv", index=False)

    weather_values = {
        weather_rename["time"]: [f"2024-02-01T{hour:02d}:00" for hour in (*range(4), *range(12, 16))],
        weather_rename["temp_c"]: [19.0, 20.0, 21.0, 22.0, 25.0, 25.0, 25.0, 25.0],
        weather_rename["rh_pct"]: [70.0, 65.0, 60.0, 55.0, 30.0, 30.0, 30.0, 30.0],
        weather_rename["rain_mm_hour"]: [0.0] * 8,
        weather_rename["wind_kmh"]: [18.0, 18.0, 10.8, 10.8, 10.8, 10.8, 10.8, 10.8],
        weather_rename["wind_dir_deg"]: [359.0, 1.0, 180.0, 180.0, 180.0, 180.0, 180.0, 180.0],
        weather_rename["gust_kmh"]: [25.2, 25.2, 18.0, 18.0, 18.0, 18.0, 18.0, 18.0],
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
    assert report_body["fuel_moisture"]["selection"] == "median_Feb-Apr_12:00-16:00_Asia-Kolkata"

    at_time = load_world(raw, schema_path, at_utc="2024-01-31T18:30:00Z", report_path=report)
    assert at_time.meta["fuel_moisture_source"]["selection"] == "requested_at_utc"
    assert at_time.meta["fuel_moisture_source"]["at_utc"] == "2024-01-31T18:30:00+00:00"
    assert at_time.meta["fuel_moisture_source"]["base_fuel_moisture"] != source["base_fuel_moisture"]
