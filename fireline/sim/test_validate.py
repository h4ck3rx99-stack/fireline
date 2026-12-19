"""Tests for FIRMS block-level spread validation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fireline.contracts import FIRE_COLUMNS, GridState, Weather
from fireline.sim.validate import (
    _new_only_scores, aggregate_blocks, binary_scores, find_event_pairs, validate,
)


def _fires(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=FIRE_COLUMNS)


def _detection(time: str, row: int, col: int, lat: float, lon: float) -> dict:
    return {"time_utc": time, "lat": lat, "lon": lon, "row": row, "col": col,
            "in_grid": True, "confidence": 0.9, "frp": 1.0, "source": "test"}


def test_find_event_pairs_links_consecutive_days_by_distance_and_time():
    frame = _fires([
        _detection("2024-02-01T12:00:00Z", 32, 32, 11.4, 76.7),
        _detection("2024-02-02T11:30:00Z", 32, 36, 11.4, 76.703),
        _detection("2024-02-02T11:30:00Z", 10, 10, 11.5, 76.8),
    ])
    events, count = find_event_pairs(frame)
    assert count == 3
    assert len(events) == 1
    assert len(events[0].day1) == len(events[0].day2) == 1
    assert events[0].elapsed_minutes == 1410


def test_find_event_pairs_rejects_outside_radius_and_nonforward_gaps():
    frame = _fires([
        _detection("2024-02-01T23:30:00Z", 32, 32, 11.4, 76.7),
        _detection("2024-02-02T00:30:00Z", 32, 50, 11.4, 76.72),
        _detection("2024-02-03T00:00:00Z", 32, 32, 11.4, 76.7),
    ])
    events, _ = find_event_pairs(frame)
    assert events == []


def test_aggregate_blocks_uses_any_cell_in_each_4x4_block():
    cells = np.zeros((64, 64), dtype=bool)
    cells[3, 3] = True
    cells[4, 4] = True
    blocks = aggregate_blocks(cells)
    assert blocks.shape == (16, 16)
    assert blocks[0, 0]
    assert blocks[1, 1]
    assert blocks.sum() == 2


def test_binary_scores_and_empty_prediction_are_defined():
    observed = np.array([[True, True], [False, False]])
    predicted = np.array([[True, False], [True, False]])
    score = binary_scores(predicted, observed)
    assert score["iou"] == 1 / 3
    assert score["precision"] == 0.5
    assert score["recall"] == 0.5
    empty = binary_scores(np.zeros((1, 1), bool), np.ones((1, 1), bool))
    assert empty["precision"] == 0.0 and empty["recall"] == 0.0
    no_growth = _new_only_scores(np.zeros((1, 1), bool), np.zeros((1, 1), bool))
    assert no_growth["iou"] == no_growth["precision"] == no_growth["recall"] == 0.0


def test_validate_uses_actual_weather_and_reports_all_three_methods():
    from fireline import testworld

    fires = _fires([
        _detection("2024-02-01T12:00:00Z", 32, 32, 11.4, 76.7),
        _detection("2024-02-02T12:00:00Z", 32, 36, 11.4, 76.703),
    ])
    calls: dict[str, object] = {}

    def world_loader(raw_dir, schema_path=None, **kwargs) -> GridState:
        calls["world"] = kwargs
        return testworld.make_grid(0, "flat")

    def weather_loader(raw_dir, schema_path=None, start_utc=None, n_steps=None, **kwargs):
        calls["weather"] = (start_utc, n_steps)
        start = pd.Timestamp(start_utc)
        return [Weather(2.0, 270.0, 20.0, 50.0, timestamp_utc=(start + pd.Timedelta(minutes=10 * i)).isoformat())
                for i in range(n_steps)]

    report = validate(fires, world_loader=world_loader, weather_loader=weather_loader)
    assert report["counts"]["in_grid_detections"] == 2
    assert report["counts"]["usable_events"] == 1
    assert calls["weather"][1] == 144
    assert set(report["methods"]) == {"cumulative", "new_only"}
    for mode in report["methods"].values():
        assert set(mode) == {"physics", "wind_slope_off", "persistence"}
        assert all("mean_iou" in score and "pooled_iou" in score for score in mode.values())
    persistence = report["methods"]["new_only"]["persistence"]
    assert all(persistence[key] == 0.0 for key in
               ("mean_iou", "mean_precision", "mean_recall",
                "pooled_iou", "pooled_precision", "pooled_recall"))
    event_scores = report["events"][0]["scores"]
    assert set(event_scores) == {"cumulative", "new_only"}
    assert event_scores["new_only"]["persistence"]["tp"] == 0
