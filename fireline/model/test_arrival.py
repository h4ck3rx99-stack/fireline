"""Tests for Monte Carlo fire arrival risk surfaces."""
from __future__ import annotations

import json
import numpy as np
import pytest
import sys

from fireline.contracts import Weather
from fireline.model.arrival import arrival_layers_json, arrival_map
from fireline.testworld import make_grid, make_weather


def test_arrival_probabilities_are_monotone_and_deterministic() -> None:
    grid = make_grid(seed=2)
    ignition_row, ignition_col = (int(v) for v in np.argwhere(grid.burnable)[0])
    grid.ignition_prob[:] = 0.0
    grid.ignition_prob[ignition_row, ignition_col] = 1.0
    weather = make_weather(36, seed=3, wind_speed_ms=6.0)
    first = arrival_map(grid, weather, n_runs=4, seed=11)
    second = arrival_map(grid, weather, n_runs=4, seed=11)

    for name in ("p_burn_1h", "p_burn_3h", "p_burn_6h",
                 "expected_arrival_min", "expected_arrival_min_capped"):
        a, b = getattr(first, name), getattr(second, name)
        assert a.shape == (64, 64) and a.dtype == np.float32
        assert np.array_equal(a, b)
    assert np.all(first.p_burn_1h <= first.p_burn_3h)
    assert np.all(first.p_burn_3h <= first.p_burn_6h)
    assert first.p_burn_1h[ignition_row, ignition_col] == 1.0
    never_reached = first.p_burn_6h == 0.0
    assert np.isinf(first.expected_arrival_min[never_reached]).all()
    assert np.isfinite(first.expected_arrival_min[~never_reached]).all()
    assert np.isfinite(first.expected_arrival_min_capped).all()
    assert set(arrival_layers_json(first)) == {
        "p_burn_1h", "p_burn_3h", "p_burn_6h", "arrival_min",
    }


def test_strong_wind_pushes_arrival_probability_downwind() -> None:
    grid = make_grid(seed=0, kind="flat")
    weather = [Weather(12.0, 270.0, 24.0, 25.0, 0.0, i * 10) for i in range(36)]
    maps = arrival_map(grid, weather, n_runs=12, seed=7, ignitions=(32, 32))

    # Wind FROM west (270 degrees) travels east (90 degrees).
    east = float(maps.p_burn_6h[28:37, 37:48].mean())
    west = float(maps.p_burn_6h[28:37, 16:27].mean())
    assert east > west


def test_testworld_cli_writes_replay_arrival_layers(tmp_path, monkeypatch) -> None:
    from fireline.model.arrival import main

    output = tmp_path / "arrival.json"
    monkeypatch.setattr(sys, "argv", [
        "arrival", "--world", "test", "--runs", "1", "--out", str(output),
    ])
    main()
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert set(payload["grid_static"]["arrival"]) == {
        "p_burn_1h", "p_burn_3h", "p_burn_6h", "arrival_min",
    }
    assert payload["meta"]["n_runs"] == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
