"""Tests for the BLACKOUT particle filter (fireline.sim.particle_filter)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fireline.blackout.contract import (
    BURNING,
    BURNT,
    N,
    TARGETS,
    UNBURNT,
    Terrain,
    WindField,
)
from fireline.sim.particle_filter import ParticleFilter


# --------------------------------------------------------------------- stubs
class StubKernel:
    """Logistic-ish spread kernel over the historical feature set."""

    def p_ignite(self, fuel_density, moisture, slope_deg, wind_toward_target_ms, distance_m):
        base = 0.055 * (0.4 + np.asarray(fuel_density)) * (1.0 - 0.65 * np.asarray(moisture))
        wind = np.exp(np.clip(0.22 * np.asarray(wind_toward_target_ms), -6.0, 6.0))
        slope = np.exp(np.clip(0.025 * np.asarray(slope_deg), -3.0, 3.0))
        dist = np.asarray(distance_m)
        return np.clip(base * wind * slope * (100.0 / dist) ** 0.0, 0.0, 0.98)


class StubSensor:
    """Gaussian per hidden state [UNBURNT, BURNING, BURNT], widened with age."""

    def loglik(self, packets, now_step):
        v = packets["value"].to_numpy(dtype=np.float64)
        means = np.array([0.0, 0.85, 0.55])
        age = np.maximum(0.0, float(now_step) - packets["event_step"].to_numpy(dtype=np.float64))
        sig = 0.25 + 0.02 * age
        out = np.empty((len(packets), 3), dtype=np.float64)
        for s in range(3):
            out[:, s] = -0.5 * ((v - means[s]) / sig) ** 2 - np.log(sig)
        return out


def make_terrain(seed: int = 0, burnable: np.ndarray | None = None) -> Terrain:
    rng = np.random.default_rng(seed)
    n = int(N)
    elevation = 1500.0 + 20.0 * rng.standard_normal((n, n))
    if burnable is None:
        burnable = np.ones((n, n), dtype=bool)
    return Terrain(
        elevation_m=elevation.astype(np.float32),
        slope_deg=np.zeros((n, n), dtype=np.float32),
        aspect_deg=np.zeros((n, n), dtype=np.float32),
        fuel_density=rng.uniform(0.3, 0.8, size=(n, n)).astype(np.float32),
        fuel_moisture=rng.uniform(0.1, 0.4, size=(n, n)).astype(np.float32),
        land_cover=np.zeros((n, n), dtype=np.int32),
        burnable=np.asarray(burnable, dtype=bool),
    )


def constant_wind(step: int, speed: float, from_deg: float) -> WindField:
    n = int(N)
    return WindField(
        speed_ms=np.full((n, n), speed, dtype=np.float32),
        from_deg=np.full((n, n), from_deg, dtype=np.float32),
    )


def make_thermal(rows: list[dict]) -> pd.DataFrame:
    cols = [
        "scenario_id", "packet_id", "source_id", "x", "y",
        "event_step", "available_step", "value", "quality_hint",
    ]
    return pd.DataFrame(rows, columns=cols)


def _truth_states(terrain: Terrain, wind_fn, cutoff: int, seed: int = 11):
    """Deterministic single-particle truth trajectory using the same kernel."""
    pf = ParticleFilter(
        terrain, StubKernel(), StubSensor(), (31, 31),
        n_particles=1, seed=seed, wind_fn=wind_fn, burn_mean_steps=8.0,
        wind_jitter_deg=0.0, kernel_log_sigma=0.0, burn_cv=0.0,
    )
    n = int(N)
    states = np.zeros((1, n, n), dtype=np.uint8)
    ages = np.full((1, n, n), -1, dtype=np.int16)
    states[:, 31, 31] = BURNING
    ages[:, 31, 31] = 0
    duration = np.array([8], dtype=np.int32)
    offsets = np.zeros(1)
    mult = np.ones(1)
    rng = np.random.default_rng(seed)
    history = [states[0].copy()]
    for t in range(1, cutoff + 1):
        states, ages = pf._transition(
            states, ages, duration, wind_fn(t - 1), offsets, mult, rng
        )
        history.append(states[0].copy())
    return history


def _synthetic_packets(
    terrain, wind_fn, cutoff: int, seed: int = 5,
    n_aff: int = 128, n_bg: int = 128, noise: float = 0.10,
) -> pd.DataFrame:
    history = _truth_states(terrain, wind_fn, cutoff)
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    n = int(N)
    for step in range(2, cutoff + 1):
        truth = history[step]
        aff_y, aff_x = np.nonzero(truth != UNBURNT)
        # Sample near the fire (affected cells) and background.
        samples = []
        if len(aff_x) > 0:
            k = min(n_aff, len(aff_x))
            pick = rng.choice(len(aff_x), size=k, replace=False)
            samples.extend(zip(aff_y[pick], aff_x[pick]))
        by = rng.integers(0, n, size=n_bg)
        bx = rng.integers(0, n, size=n_bg)
        samples.extend(zip(by, bx))
        means = {UNBURNT: 0.0, BURNING: 0.85, BURNT: 0.55}
        for y, x in samples:
            y = int(y)
            x = int(x)
            if not terrain.burnable[y, x]:
                continue
            val = means[int(truth[y, x])] + rng.normal(0.0, noise)
            available = min(cutoff, step + int(rng.integers(0, 3)))
            rows.append({
                "scenario_id": "SYN", "packet_id": f"SYN-{len(rows):05d}",
                "source_id": "STUB", "x": x, "y": y,
                "event_step": step, "available_step": available,
                "value": float(np.clip(val, 0.0, 1.0)),
                "quality_hint": 0.8,
            })
    return make_thermal(rows)


def _brier(pred: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean((pred.astype(np.float64) - truth.astype(np.float64)) ** 2))


# --------------------------------------------------------------------- tests
def test_deterministic_given_seed():
    terrain = make_terrain(1)
    wfn = lambda step: constant_wind(step, 5.0, 270.0)
    packets = _synthetic_packets(
        terrain, wfn, cutoff=10, n_aff=24, n_bg=24, noise=0.18
    )
    kwargs = dict(
        terrain=terrain, kernel=StubKernel(), sensor=StubSensor(),
        ignition_xy=(31, 31), n_particles=40, seed=42, wind_fn=wfn,
    )
    pf1 = ParticleFilter(**kwargs)
    pf2 = ParticleFilter(**kwargs)
    post1 = pf1.run(packets, pd.DataFrame(), 10)
    post2 = pf2.run(packets, pd.DataFrame(), 10)
    assert np.array_equal(post1.states, post2.states)
    assert np.array_equal(post1.burn_age, post2.burn_age)
    assert np.allclose(post1.weights, post2.weights, atol=0.0)
    assert post1.diagnostics["ess"] == post2.diagnostics["ess"]
    fc1 = pf1.forecast(post1, pd.DataFrame(), (3, 6), seed=7)
    fc2 = pf2.forecast(post2, pd.DataFrame(), (3, 6), seed=7)
    for key in TARGETS:
        assert np.array_equal(fc1[key], fc2[key])

    pf3 = ParticleFilter(**{**kwargs, "seed": 43})
    post3 = pf3.run(packets, pd.DataFrame(), 10)
    assert post3.states.shape == post1.states.shape


def test_wind_and_orientation_west_wind_pushes_east():
    terrain = make_terrain(2)
    wfn = lambda step: constant_wind(step, 8.0, 270.0)  # FROM west -> TO east
    pf = ParticleFilter(
        terrain, StubKernel(), StubSensor(), (31, 31),
        n_particles=50, seed=4, wind_fn=wfn,
        wind_jitter_deg=0.0, kernel_log_sigma=0.0, burn_cv=0.0,
        burn_mean_steps=8.0,
    )
    post = pf.run(make_thermal([]), pd.DataFrame(), 16)
    fc = pf.forecast(post, pd.DataFrame(), (3, 6), seed=0)
    p_aff = fc["p_affected_now"]
    yy, xx = np.nonzero(p_aff > 0.05)
    # Affected mass is shifted east of ignition (x=31).
    w = p_aff[yy, xx]
    mean_x = float(np.sum(w * (xx - 31)) / np.sum(w))
    mean_y = float(np.sum(w * (yy - 31)) / np.sum(w))
    assert mean_x > 0.8, f"west wind should push fire east, mean dx={mean_x}"
    assert abs(mean_y) < 0.8, f"symmetric north/south under west wind, mean dy={mean_y}"
    east_mass = float(p_aff[:, 31:].sum() / p_aff.sum())
    assert east_mass > 0.75

    # North/+y convention: wind FROM south (180) blows north -> +y.
    wfn_south = lambda step: constant_wind(step, 8.0, 180.0)
    pf2 = ParticleFilter(
        terrain, StubKernel(), StubSensor(), (31, 31),
        n_particles=50, seed=4, wind_fn=wfn_south,
        wind_jitter_deg=0.0, kernel_log_sigma=0.0, burn_cv=0.0,
        burn_mean_steps=8.0,
    )
    post2 = pf2.run(make_thermal([]), pd.DataFrame(), 14)
    fc2 = pf2.forecast(post2, pd.DataFrame(), (3, 6), seed=0)
    p2 = fc2["p_affected_now"]
    yy2, xx2 = np.nonzero(p2 > 0.05)
    w2 = p2[yy2, xx2]
    mean_dy = float(np.sum(w2 * (yy2 - 31)) / np.sum(w2))
    assert mean_dy > 0.8, f"south wind should blow north (+y), mean dy={mean_dy}"


def test_synthetic_filter_beats_no_assimilation_on_brier():
    terrain = make_terrain(3)
    wfn = lambda step: constant_wind(step, 5.5, 270.0)
    cutoff = 18
    packets = _synthetic_packets(terrain, wfn, cutoff=cutoff)
    truth = _truth_states(terrain, wfn, cutoff)[cutoff]
    truth_aff = (truth != UNBURNT).astype(np.float64)

    common = dict(
        terrain=terrain, kernel=StubKernel(), sensor=StubSensor(),
        ignition_xy=(31, 31), n_particles=120, seed=9, wind_fn=wfn,
        burn_mean_steps=8.0,
    )
    pf_filter = ParticleFilter(**common, loglik_temper=0.5)
    post_filter = pf_filter.run(packets, pd.DataFrame(), cutoff)
    fc_filter = pf_filter.forecast(post_filter, pd.DataFrame(), (3, 6), seed=0)

    pf_prior = ParticleFilter(**common)
    post_prior = pf_prior.run(make_thermal([]), pd.DataFrame(), cutoff)
    fc_prior = pf_prior.forecast(post_prior, pd.DataFrame(), (3, 6), seed=0)

    brier_filter = _brier(fc_filter["p_affected_now"], truth_aff)
    brier_prior = _brier(fc_prior["p_affected_now"], truth_aff)
    assert brier_filter < brier_prior, (
        f"filter Brier {brier_filter:.4f} should beat no-assimilation {brier_prior:.4f}"
    )
    assert 0.0 <= brier_filter <= 1.0


def test_forecast_bounds_nonburnable_and_new_affected_rule():
    n = int(N)
    burnable = np.ones((n, n), dtype=bool)
    burnable[:, 55:] = False  # rock strip
    terrain = make_terrain(4, burnable=burnable)
    wfn = lambda step: constant_wind(step, 5.0, 270.0)
    cutoff = 12
    packets = _synthetic_packets(
        terrain, wfn, cutoff=cutoff, n_aff=24, n_bg=24, noise=0.18
    )
    pf = ParticleFilter(
        terrain, StubKernel(), StubSensor(), (31, 31),
        n_particles=60, seed=5, wind_fn=wfn,
    )
    post = pf.run(packets, pd.DataFrame(), cutoff)
    fc = pf.forecast(post, pd.DataFrame(), (3, 6), seed=0)
    assert set(TARGETS).issubset(fc.keys())
    for key in TARGETS:
        arr = fc[key]
        assert arr.shape == (n, n)
        assert arr.dtype == np.float32
        assert np.all(np.isfinite(arr))
        assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0
        assert np.all(arr[~burnable] == 0.0)
    # Newly affected must be unaffected at the cutoff -> bounded by 1 - p_affected_now.
    for key in ("p_new_affected_3", "p_new_affected_6"):
        arr = fc[key]
        assert np.all(arr <= (1.0 - fc["p_affected_now"]) + 1e-4)
        assert np.all(arr[fc["p_affected_now"] >= 1.0 - 1e-6] == 0.0)
    # Burning is a subset of affected.
    assert np.all(fc["p_burning_now"] <= fc["p_affected_now"] + 1e-4)


def test_available_step_assertion_fires_on_late_packet():
    terrain = make_terrain(5)
    wfn = lambda step: constant_wind(step, 5.0, 270.0)
    pf = ParticleFilter(
        terrain, StubKernel(), StubSensor(), (31, 31),
        n_particles=30, seed=1, wind_fn=wfn,
    )
    late_thermal = make_thermal([{
        "scenario_id": "SYN", "packet_id": "LATE1", "source_id": "STUB",
        "x": 31, "y": 31, "event_step": 5, "available_step": 13,
        "value": 0.9, "quality_hint": 0.9,
    }])
    with pytest.raises(AssertionError, match="available_step"):
        pf.run(late_thermal, pd.DataFrame(), cutoff=12)

    weather = pd.DataFrame([{
        "scenario_id": "SYN", "packet_id": "LATEW", "station_id": "S1",
        "x_m": 0.0, "y_m": 0.0, "event_step": 5, "available_step": 13,
        "wind_speed_ms": 5.0, "wind_from_deg": 270.0, "temp_c": 25.0, "rh_pct": 40.0,
    }])
    with pytest.raises(AssertionError, match="available_step"):
        pf.run(make_thermal([]), weather, cutoff=12)


def test_late_available_packet_still_used():
    terrain = make_terrain(6)
    wfn = lambda step: constant_wind(step, 5.0, 270.0)
    cutoff = 12
    base = [{
        "scenario_id": "SYN", "packet_id": "BASE", "source_id": "STUB",
        "x": 32, "y": 31, "event_step": 6, "available_step": 7,
        "value": 0.9, "quality_hint": 0.9,
    }]
    late = [{
        "scenario_id": "SYN", "packet_id": "LATE", "source_id": "STUB",
        "x": 34, "y": 31, "event_step": 6, "available_step": cutoff,
        "value": 0.9, "quality_hint": 0.9,
    }]
    common = dict(
        terrain=terrain, kernel=StubKernel(), sensor=StubSensor(),
        ignition_xy=(31, 31), n_particles=60, seed=2, wind_fn=wfn,
        loglik_temper=1.0,
    )
    pf = ParticleFilter(**common)
    post_a = pf.run(make_thermal(base), pd.DataFrame(), cutoff)
    post_b = pf.run(make_thermal(base + late), pd.DataFrame(), cutoff)
    assert post_b.diagnostics["n_packets"] == 2
    # The late packet observes burning at an east-front cell, shifting weights.
    pb = np.mean(post_b.states[:, 31, 34] == BURNING)
    pa = np.mean(post_a.states[:, 31, 34] == BURNING)
    assert pb >= pa
    assert not np.allclose(post_a.weights, post_b.weights)


def test_burn_duration_parameter_shifts_burning_vs_affected():
    terrain = make_terrain(7)
    wfn = lambda step: constant_wind(step, 5.0, 270.0)
    common = dict(
        terrain=terrain, kernel=StubKernel(), sensor=StubSensor(),
        ignition_xy=(31, 31), n_particles=30, seed=3, wind_fn=wfn,
        burn_cv=0.0, wind_jitter_deg=0.0, kernel_log_sigma=0.0,
    )
    pf_short = ParticleFilter(**common, burn_mean_steps=2.0)
    pf_long = ParticleFilter(**common, burn_mean_steps=12.0)
    post_s = pf_short.run(make_thermal([]), pd.DataFrame(), 12)
    post_l = pf_long.run(make_thermal([]), pd.DataFrame(), 12)
    burning_s = float(np.mean(post_s.states == BURNING))
    burning_l = float(np.mean(post_l.states == BURNING))
    assert burning_l > burning_s


if __name__ == "__main__":
    from fireline.sim.particle_filter import _smoke
    _smoke()
