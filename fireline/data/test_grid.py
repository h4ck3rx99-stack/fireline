import numpy as np
import pandas as pd

from fireline.data.grid import (fuel_moisture_from_weather, resample_weather,
                                slope_aspect)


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
