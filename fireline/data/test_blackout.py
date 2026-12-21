from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline.blackout.contract import LAND_COVER, available, cell_id, cell_xy
from fireline.data.blackout import _dedupe_packets, load_blackout, wind_field


RAW_DIR = Path(__file__).resolve().parents[3] / "fireline" / "data" / "raw_twist"


@pytest.fixture(scope="session")
def blackout(tmp_path_factory):
    if not RAW_DIR.is_dir():
        pytest.skip("local Blackout release is not available in this checkout")
    isolated_cwd = tmp_path_factory.mktemp("blackout-library-load")
    original_cwd = Path.cwd()
    try:
        os.chdir(isolated_cwd)
        data = load_blackout(str(RAW_DIR))
        assert list(isolated_cwd.iterdir()) == []
        return data
    finally:
        os.chdir(original_cwd)


def test_cell_id_mapping():
    assert cell_xy("C2015") == (31, 31)
    assert cell_id(31, 31) == "C2015"
    assert cell_xy(cell_id(63, 0)) == (63, 0)


def test_real_cleaning_conversions_and_counts(blackout):
    report = blackout.cleaning_report
    assert report["terrain.elevation_ft_to_m"] == 186
    assert report["terrain.fuel_density_minus_999"] == 71
    assert report["terrain.fuel_moisture_nan"] == 134
    assert report["terrain.duplicate_rows_removed"] == 90
    assert report["terrain.duplicate_conflicting_groups"] == 0
    assert report["terrain.coordinate_convention"].startswith("x_m=x*100 and y_m=y*100")
    assert report["thermal.duplicate_rows_removed"] == 1354
    assert report["thermal.exact_duplicate_rows_removed"] == 1354
    assert report["thermal.conflicting_duplicate_groups"] == 0
    assert report["weather.duplicate_rows_removed"] == 171
    assert report["weather.exact_duplicate_rows_removed"] == 171
    assert report["weather.conflicting_duplicate_groups"] == 0
    assert report["thermal.pct_to_fraction_rows"] > 0
    assert report["thermal.value_above_one_clipped"] > 0
    assert report["weather.kmh_to_ms"] > 0
    assert report["weather.wind_from_deg_out_of_range"] > 0

    raw_thermal = pd.read_csv(RAW_DIR / "thermal_packets.csv")
    pct = raw_thermal.loc[
        raw_thermal["thermal_unit"].eq("pct") & raw_thermal["thermal_value"].between(0, 100)
    ].iloc[0]
    clean_thermal = blackout.thermal.set_index("packet_id").loc[pct.packet_id]
    assert float(clean_thermal.value) == pytest.approx(float(pct.thermal_value) / 100.0)

    raw_weather = pd.read_csv(RAW_DIR / "weather_packets.csv")
    kmh = raw_weather.loc[
        raw_weather["speed_unit"].eq("km/h") & raw_weather["wind_speed"].gt(0)
    ].iloc[0]
    clean_weather = blackout.weather.set_index("packet_id").loc[kmh.packet_id]
    assert float(clean_weather.wind_speed_ms) == pytest.approx(float(kmh.wind_speed) / 3.6)


def test_conflicting_duplicate_resolution_is_deterministic():
    rows = pd.DataFrame({"packet_id": ["p1", "p1", "p2"], "quality_hint": [0.4, 0.9, 0.2], "value": [0.2, 0.8, 0.1]})
    result, counts = _dedupe_packets(rows, "packet_id", "quality_hint")
    assert counts == {
        "duplicate_rows_removed": 1,
        "exact_duplicate_rows_removed": 0,
        "conflicting_duplicate_groups": 1,
    }
    assert result.set_index("packet_id").loc["p1", "value"] == pytest.approx(0.8)


def test_terrain_is_complete_and_rock_is_non_burnable(blackout):
    terrain = blackout.terrain
    for name in ("elevation_m", "slope_deg", "aspect_deg", "fuel_density", "fuel_moisture", "land_cover", "burnable"):
        assert getattr(terrain, name).shape == (64, 64)
    for values in (terrain.elevation_m, terrain.slope_deg, terrain.aspect_deg, terrain.fuel_density, terrain.fuel_moisture):
        assert np.isfinite(values).all()
        assert not np.equal(values, -999).any()
    assert not terrain.burnable[terrain.land_cover == LAND_COVER.index("rock")].any()
    assert terrain.burnable[terrain.land_cover != LAND_COVER.index("rock")].all()
    assert len(np.unique(terrain.land_cover)) == len(LAND_COVER)


def test_contract_unit_shapes(blackout):
    assert list(blackout.thermal.columns) == [
        "scenario_id", "packet_id", "source_id", "x", "y", "event_step", "available_step", "value", "quality_hint"
    ]
    assert list(blackout.weather.columns) == [
        "scenario_id", "packet_id", "station_id", "x_m", "y_m", "event_step", "available_step",
        "wind_speed_ms", "wind_from_deg", "temp_c", "rh_pct"
    ]
    assert blackout.thermal["packet_id"].is_unique
    assert blackout.weather["packet_id"].is_unique
    assert blackout.thermal["value"].between(0, 1).all()
    assert blackout.truth["scenario_id"].eq("CAL01").all()
    assert [resource.start_xy for resource in blackout.resources] == [
        (0, 0), (63, 0), (0, 63), (63, 63), (32, 0), (0, 32)
    ]


def test_available_excludes_late_packets_at_every_checkpoint(blackout):
    for checkpoint in blackout.checkpoints.itertuples(index=False):
        for packets in (blackout.thermal, blackout.weather):
            subset = available(packets, checkpoint.scenario_id, int(checkpoint.cutoff_step))
            assert subset.empty or subset["available_step"].max() <= checkpoint.cutoff_step


def test_wind_is_identical_when_later_packets_are_deleted_or_poisoned(blackout):
    scenario, cutoff, step = "BLIND02", 42, 36
    baseline = available(blackout.weather, scenario, cutoff)
    deleted = blackout.weather.loc[~(
        blackout.weather["scenario_id"].eq(scenario) & blackout.weather["available_step"].gt(cutoff)
    )].copy()
    poisoned = blackout.weather.copy()
    later = poisoned["scenario_id"].eq(scenario) & poisoned["available_step"].gt(cutoff)
    for column in ("wind_speed_ms", "wind_from_deg", "temp_c", "rh_pct", "x_m", "y_m"):
        poisoned.loc[later, column] = 1_000_000.0
    deleted_available = available(deleted, scenario, cutoff)
    poisoned_available = available(poisoned, scenario, cutoff)
    baseline_field = wind_field(baseline, step)
    deleted_field = wind_field(deleted_available, step)
    poisoned_field = wind_field(poisoned_available, step)
    np.testing.assert_array_equal(baseline_field.speed_ms, deleted_field.speed_ms)
    np.testing.assert_array_equal(baseline_field.from_deg, deleted_field.from_deg)
    np.testing.assert_array_equal(baseline_field.speed_ms, poisoned_field.speed_ms)
    np.testing.assert_array_equal(baseline_field.from_deg, poisoned_field.from_deg)


def test_wind_direction_uses_circular_mean_and_caches():
    packets = pd.DataFrame({
        "scenario_id": ["X", "X"],
        "packet_id": ["a", "b"],
        "station_id": ["northwest", "northeast"],
        "x_m": [50.0, 50.0],
        "y_m": [50.0, 50.0],
        "event_step": [0, 0],
        "available_step": [0, 0],
        "wind_speed_ms": [1.0, 3.0],
        "wind_from_deg": [350.0, 10.0],
        "temp_c": [20.0, 20.0],
        "rh_pct": [50.0, 50.0],
    })
    first = wind_field(packets, 0)
    assert first is wind_field(packets, 0)
    assert abs(float(first.from_deg[0, 0])) < 1e-4 or abs(float(first.from_deg[0, 0]) - 360.0) < 1e-4
    assert float(first.speed_ms[0, 0]) == pytest.approx(2.0)


def test_wind_field_falls_back_to_hourly_climatology(blackout):
    # Step zero has no event-eligible packet for every station in this dataset.
    rows = available(blackout.weather, "BLIND01", 18)
    rows = rows.loc[rows["event_step"].gt(0)].copy()
    field = wind_field(rows, 0)
    assert field.speed_ms.shape == (64, 64)
    assert np.isfinite(field.speed_ms).all()
    assert np.isfinite(field.from_deg).all()
    assert float(field.speed_ms.mean()) > 0
