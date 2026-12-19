import json

import numpy as np
import pytest

from fireline import testworld as tw
from fireline.contracts import FEATURE_COLUMNS, FIRE_COLUMNS, METRIC_KEYS, CellState, GridState


@pytest.mark.parametrize("kind", ["hills", "flat", "ramp"])
def test_grid_valid(kind):
    g = tw.make_grid(1, kind)
    g.validate()
    assert g.shape == (64, 64)
    c = g.copy(); c.state[0, 0] = 2
    assert g.state[0, 0] == 0


def test_hills_realistic():
    g = tw.make_grid(0)
    assert 2060 < g.elevation_m.min() and g.elevation_m.max() < 2430
    assert 0.02 < (~g.burnable).mean() < 0.15


def test_ramp_slope_and_aspect():
    g = tw.make_grid(0, "ramp")
    assert abs(float(np.median(g.slope_deg)) - 10) < 0.5
    assert abs(float(np.median(g.aspect_deg)) - 270) < 1  # rises east -> faces west


def test_validate_catches_bad():
    g = tw.make_grid(0)
    g.fuel_density = g.fuel_density.astype(np.float64)
    with pytest.raises(ValueError):
        g.validate()


def test_tables_and_determinism():
    g = tw.make_grid(0)
    f = tw.make_fires(g, seed=3)
    assert list(f.columns) == list(FIRE_COLUMNS)
    assert f.equals(tw.make_fires(g, seed=3))
    feats = tw.make_features(g, f)
    assert set(FEATURE_COLUMNS) <= set(feats.columns) and len(feats) == 4096
    w = tw.make_weather(20, shift_at_step=10, wind_dir_deg=270, shift_dir_deg=45)
    assert abs(w[15].wind_dir_deg - 45) < 30


def test_ignite_and_units():
    g = tw.ignite(tw.make_grid(0), seed=0)
    assert (g.state == CellState.BURNING).sum() == 1
    assert len(tw.make_units(g)) == 6


def test_fake_replay_contract():
    r = tw.make_fake_replay(0, n_steps=12)
    assert set(r) == {"meta", "grid_static", "frames", "metrics"}
    assert set(METRIC_KEYS) <= set(r["metrics"])
    fr = r["frames"][0]
    assert set(fr) == {"t", "state", "units", "risk"} and len(fr["state"]) == 64
    assert set(fr["units"][0]) == {"id", "type", "x", "y", "action"}
    json.dumps(r)
