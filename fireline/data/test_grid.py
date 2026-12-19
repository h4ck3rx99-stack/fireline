import json
import multiprocessing
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fireline.data.clean import _report_read, _report_write, read_schema
from fireline.data.grid import (fuel_moisture_from_weather, load_weather, load_world,
                                resample_weather, slope_aspect)


def test_slope_aspect_matches_canonical_north_row_convention():
    rows, cols = np.mgrid[0:8, 0:8]
    elevation = 2100 + cols * 100 * np.tan(np.radians(10))
    slope, aspect = slope_aspect(elevation.astype(np.float32))
    assert np.allclose(slope, 10, atol=0.02)
    assert np.allclose(aspect, 270, atol=0.02)


def test_weather_resample_wraps_direction_and_emits_u_v():
    times = pd.to_datetime(["2024-01-01T00:00:00Z", "2024-01-01T01:00:00Z"])
    hourly = pd.DataFrame({
        "time_utc": times, "wind_speed_ms": [10.0, 10.0], "wind_dir_deg": [359.0, 1.0],
        "temp_c": [20.0, 22.0], "rh_pct": [50.0, 40.0], "rain_mm_hour": [6.0, 0.0],
        "wind_gust_ms": [12.0, 12.0], "soil_moisture": [0.3, 0.4], "vpd_kpa": [0.2, 0.4],
    })
    result = resample_weather(hourly, n_steps=7)
    assert len(result) == 7
    assert min(result.wind_dir_deg.iloc[:7].min(), 360 - result.wind_dir_deg.iloc[:7].max()) < 2
    assert np.allclose(result.rain_mm.iloc[:6], 1.0)
    assert np.allclose(result.wind_u_ms.iloc[0], 0.1745, atol=0.03)
    assert result.wind_v_ms.iloc[0] < -9.99


def test_simard_emc_normalizes_dead_fuel_moisture_and_rain_saturates():
    dry = fuel_moisture_from_weather(25.0, 30.0)
    humid = fuel_moisture_from_weather(15.0, 95.0)
    assert 0.18 <= dry <= 0.21  # 5-6% EMC / 30% extinction moisture
    assert humid > 0.7
    assert dry < fuel_moisture_from_weather(25.0, 30.0, rain_mm_24h=5.0) < 1.0
    assert fuel_moisture_from_weather(25.0, 30.0, rain_mm_24h=10.0) == 1.0
    assert fuel_moisture_from_weather(25.0, 30.0, rain_mm_24h=20.0) == 1.0


def _concurrent_world_worker(raw_dir, schema_path, report_path, gate, results):
    gate.wait()
    try:
        grid = load_world(raw_dir, schema_path, report_path=report_path)
        results.put(("ok", grid.shape, float(grid.elevation_m.mean())))
    except Exception as exc:  # return child failures to the pytest process
        results.put(("error", f"{type(exc).__name__}: {exc}"))


def _concurrent_report_writer(report_path, gate, ready, stop):
    gate.wait()
    index = 0
    _report_write(report_path, {"writer_iteration": index, "payload": "x" * 256})
    ready.set()
    while not stop.is_set():
        index += 1
        _report_write(report_path, {"writer_iteration": index, "payload": "x" * 256})
        time.sleep(0.005)


def _write_concurrent_world_fixture(root: Path) -> Path:
    raw_dir = root / "raw"
    raw_dir.mkdir()
    schema = read_schema()
    schema_path = root / "schema.json"
    schema["terrain"]["file"] = "terrain.csv"
    schema["weather"]["file"] = "weather.csv"
    terrain_columns = schema["terrain"]["columns"]
    rows, cols = np.mgrid[0:64, 0:64]
    classes = np.full(rows.size, 10, dtype=np.int16)
    terrain = {
        terrain_columns["row"]: rows.ravel(), terrain_columns["col"]: cols.ravel(),
        terrain_columns["lat"]: (11.45 - rows.ravel() * 0.0009),
        terrain_columns["lon"]: (76.61 + cols.ravel() * 0.0009),
        terrain_columns["elevation_m"]: (2200.0 + rows.ravel() * 0.5 + cols.ravel() * 0.25),
        terrain_columns["landcover_class"]: classes,
    }
    for canonical, raw_column in schema["terrain"]["fraction_columns"].items():
        terrain[raw_column] = np.ones(rows.size) if canonical == "frac_wc10" else np.zeros(rows.size)
    pd.DataFrame(terrain).to_csv(raw_dir / "terrain.csv", index=False)

    weather_columns = schema["weather"]["columns"]
    stamps = [f"2024-02-01T{hour:02d}:00" for hour in range(12, 16)]
    weather = {
        weather_columns["time"]: stamps, weather_columns["temp_c"]: [20, 21, 22, 23],
        weather_columns["rh_pct"]: [45, 43, 41, 39], weather_columns["rain_mm_hour"]: [0, 0, 0, 0],
        weather_columns["wind_speed_ms"]: [10.8, 10.8, 10.8, 10.8],
        weather_columns["wind_dir_deg"]: [270, 270, 270, 270],
        weather_columns["wind_gust_ms"]: [18, 18, 18, 18],
        weather_columns["soil_moisture"]: [0.3, 0.3, 0.3, 0.3],
        weather_columns["vpd_kpa"]: [0.5, 0.5, 0.5, 0.5],
    }
    pd.DataFrame(weather).to_csv(raw_dir / "weather.csv", index=False)
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    return schema_path


def test_world_loads_do_not_read_or_write_during_concurrent_report_rewrites(tmp_path):
    raw_dir = tmp_path / "raw"
    schema_path = _write_concurrent_world_fixture(tmp_path)
    report_path = tmp_path / "cleaning_report.json"
    report_path.write_text('{"interrupted":', encoding="utf-8")
    assert _report_read(report_path) == {}
    incomplete_report = report_path.read_text(encoding="utf-8")
    assert load_world(raw_dir, schema_path, report_path=report_path).shape == (64, 64)
    assert len(load_weather(raw_dir, schema_path, n_steps=1, report_path=report_path)) == 1
    assert report_path.read_text(encoding="utf-8") == incomplete_report

    context = multiprocessing.get_context("spawn")
    gate = context.Event()
    writer_ready = context.Event()
    writer_stop = context.Event()
    results = context.Queue()
    writer = context.Process(target=_concurrent_report_writer,
                             args=(str(report_path), gate, writer_ready, writer_stop))
    workers = [context.Process(target=_concurrent_world_worker,
                               args=(str(raw_dir), str(schema_path), str(report_path), gate, results))
               for _ in range(4)]
    writer.start()
    for worker in workers:
        worker.start()
    gate.set()
    assert writer_ready.wait(timeout=10), "report writer did not start"

    unfinished = []
    for process in [*workers, writer]:
        if process is writer:
            continue
        process.join(timeout=90)
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        if process.is_alive() or process.exitcode != 0:
            unfinished.append(process)
    writer_stop.set()
    writer.join(timeout=10)
    if writer.is_alive():
        writer.terminate()
        writer.join(timeout=5)
    assert not unfinished, "one or more concurrent world loads failed"
    assert not writer.is_alive() and writer.exitcode == 0
    worker_results = [results.get(timeout=5) for _ in workers]
    assert all(result[0] == "ok" and result[1] == (64, 64) for result in worker_results)
    assert _report_read(report_path)["writer_iteration"] >= 1
