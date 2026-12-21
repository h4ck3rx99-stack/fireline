"""Lead tests: scoring, baseline (a), and the HARD RULE (no packet after the cutoff is used)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline.blackout import baselines, score
from fireline.blackout.contract import N, TARGETS, available, cell_xy

RAW = Path(__file__).resolve().parents[2] / "data" / "raw_twist"


def _have(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is not None
    except ModuleNotFoundError:
        return False


def test_auc_and_scores():
    y = np.array([0, 0, 1, 1])
    assert score.auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert score.auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5
    assert np.isnan(score.auc(np.zeros(4), np.arange(4)))
    s = score.score_one(y, np.array([0, 0, 1, 1]))
    assert s["brier"] < 1e-6 and s["logloss"] < 1e-3


def test_available_drops_late_packets():
    df = pd.DataFrame({"scenario_id": ["A", "A", "A", "B"], "available_step": [3, 5, 6, 1]})
    out = available(df, "A", 5)
    assert list(out["available_step"]) == [3, 5]


def _thermal(rows):
    return pd.DataFrame(rows, columns=["scenario_id", "x", "y", "event_step", "available_step",
                                       "value"])


def test_latest_reading_uses_latest_event_and_rings():
    th = _thermal([("S", 10, 10, 1, 2, 0.9), ("S", 10, 10, 4, 5, 0.1),   # burnt out later
                   ("S", 30, 30, 4, 4, 0.8)])
    pred = baselines.latest_reading(th, {"thr": 0.5, "rates": {"p_new_affected_3": 0.3,
                                                               "p_new_affected_6": 0.2}},
                                    np.ones((N, N), bool))
    assert pred["p_burning_now"][10, 10] < 0.5 and pred["p_affected_now"][10, 10] > 0.5
    assert pred["p_burning_now"][30, 30] > 0.5
    assert pred["p_new_affected_3"][31, 31] == pytest.approx(0.3)
    assert pred["p_new_affected_3"][30, 30] < 0.05          # already affected -> not "new"
    assert set(pred) == set(TARGETS)


@pytest.mark.skipif(not (RAW.is_dir() and _have("fireline.data.blackout")
                         and _have("fireline.model.blackout_ml")
                         and _have("fireline.sim.particle_filter")),
                    reason="needs data/raw_twist and the data/ml/physics Blackout modules")
def test_hard_rule_future_packets_cannot_change_predictions():
    """Poison every packet that arrives after the cutoff: predictions must be identical."""
    from fireline.blackout import pipeline
    data = pipeline.load(str(RAW))
    kernel = pipeline.fit_kernel(data)
    sensor = pipeline.fit_sensor(data, exclude=())
    cfg = pipeline.Config(n_particles=24, seed=3)
    scen, cut = "BLIND02", 30
    clean, _ = pipeline.filter_predict(data, scen, cut, kernel, sensor, cfg)
    poisoned = data
    th, we = data.thermal.copy(), data.weather.copy()
    late_t = (th["scenario_id"] == scen) & (th["available_step"] > cut)
    late_w = (we["scenario_id"] == scen) & (we["available_step"] > cut)
    assert late_t.any() and late_w.any()
    th.loc[late_t, "value"] = 1.0 - th.loc[late_t, "value"]
    th.loc[late_t, "event_step"] = cut - 1                  # pretend they describe "now"
    we.loc[late_w, "wind_from_deg"] = (we.loc[late_w, "wind_from_deg"] + 180) % 360
    we.loc[late_w, "wind_speed_ms"] = 25.0
    we.loc[late_w, "event_step"] = 0
    from dataclasses import replace
    poisoned = replace(data, thermal=th, weather=we)
    dirty, _ = pipeline.filter_predict(poisoned, scen, cut, kernel, sensor, cfg)
    for t in TARGETS:
        np.testing.assert_array_equal(clean[t], dirty[t])


def test_resources_to_unit_types():
    from fireline.blackout.containment import fleet, unit_types
    from fireline.blackout.contract import Resource
    r = [Resource("U1", (0, 0), 90, 8, 30), Resource("U5", (32, 0), 60, 14, 45)]
    t = unit_types(r)
    assert t["U1"].speed_cells_per_step == 9.0 and t["U1"].cooldown_steps == 3
    assert t["U5"].capacity == 14 and t["U5"].cooldown_steps == 5      # ceil(45/10)
    f = fleet(r)
    assert (f[1].x, f[1].y, f[1].base) == (32, 0, (32, 0))
