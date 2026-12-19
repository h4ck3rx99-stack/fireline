"""Tests for leave-one-event-out calibration helpers."""
from __future__ import annotations

import numpy as np

from fireline.sim.calibrate_loeo import (
    FIT_KEYS, coordinate_search, summarize,
)


def test_coordinate_search_finds_grid_maximum_and_is_deterministic():
    start = {"p_h": 0.02, "c1": 0.4, "c2": 0.65, "a": 0.03}
    grid = {key: [start[key]] for key in FIT_KEYS}
    grid["p_h"] = [0.02, 0.04, 0.06]

    def score(cases, params):
        return -(params["p_h"] - 0.04) ** 2

    first = coordinate_search(["event"], start, score, grid, passes=2)
    second = coordinate_search(["event"], start, score, grid, passes=2)
    assert first == second
    assert first[0]["p_h"] == 0.04


def test_summarize_reports_event_mean_and_pooled_metrics():
    scores = [
        {"cumulative": {"iou": 0.5, "precision": 1.0, "recall": 0.5,
                        "tp": 1, "fp": 0, "fn": 1}},
        {"cumulative": {"iou": 1.0, "precision": 1.0, "recall": 1.0,
                        "tp": 2, "fp": 0, "fn": 0}},
    ]
    result = summarize(scores, "cumulative")
    assert result["mean_iou"] == 0.75
    assert result["pooled_iou"] == 0.75
    assert result["pooled_precision"] == 1.0
    assert result["pooled_recall"] == 0.75
    assert np.isfinite(result["mean_iou"])
