"""Tests for the BLACKOUT particle filter (fireline.sim.particle_filter)."""
from __future__ import annotations

import hashlib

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
from fireline.sim.particle_filter import ParticleFilter, kernel_run, kernel_step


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


# ------------------------------------------------------- kernel_step / kernel_run
def make_grid(terrain: Terrain, ignition_xy=(31, 31), wetness: float = 0.0):
    """GridState matching the particle-filter initial state (ignition BURNING)."""
    from fireline.contracts import CellState, FuelClass, GridState

    n = int(N)
    z = np.zeros((n, n), dtype=np.float32)
    state = np.zeros((n, n), dtype=np.int8)
    bsl = np.zeros((n, n), dtype=np.int16)
    if ignition_xy is not None:
        x, y = ignition_xy
        state[int(y), int(x)] = CellState.BURNING
    wet = np.full((n, n), float(wetness), dtype=np.float32)
    return GridState(
        elevation_m=terrain.elevation_m.astype(np.float32).copy(),
        slope_deg=terrain.slope_deg.astype(np.float32).copy(),
        aspect_deg=terrain.aspect_deg.astype(np.float32).copy(),
        fuel_density=terrain.fuel_density.astype(np.float32).copy(),
        fuel_moisture=terrain.fuel_moisture.astype(np.float32).copy(),
        burnable=terrain.burnable.astype(bool).copy(),
        state=state,
        ignition_prob=z.copy(),
        fuel_class=np.where(terrain.burnable, FuelClass.GRASS, FuelClass.NONE).astype(np.int8),
        burn_steps_left=bsl,
        wetness=wet,
    )


def make_weather(speed: float = 6.0, from_deg: float = 270.0):
    from fireline.contracts import Weather
    return Weather(wind_speed_ms=speed, wind_dir_deg=from_deg, temp_c=25.0, rh_pct=40.0)


def test_kernel_step_deterministic_and_pure():
    from fireline.contracts import CellState

    terrain = make_terrain(10)
    grid = make_grid(terrain)
    w = make_weather(6.0, 270.0)
    state0 = grid.state.copy()
    bsl0 = grid.burn_steps_left.copy()

    out1 = kernel_step(grid, w, np.random.default_rng(123), StubKernel(), burn_mean_steps=6.0)
    out2 = kernel_step(grid, w, np.random.default_rng(123), StubKernel(), burn_mean_steps=6.0)
    assert np.array_equal(out1.state, out2.state)
    assert np.array_equal(out1.burn_steps_left, out2.burn_steps_left)
    assert np.array_equal(grid.state, state0), "kernel_step must not mutate its input grid"
    assert np.array_equal(grid.burn_steps_left, bsl0)
    assert np.isin(out1.state, list(CellState)).all()

    run_a = kernel_run(grid, [w], 10, seed=7, kernel=StubKernel(), burn_mean_steps=6.0)
    run_b = kernel_run(grid, [w], 10, seed=7, kernel=StubKernel(), burn_mean_steps=6.0)
    assert len(run_a) == 11
    assert np.array_equal(run_a[0], state0)
    for a, b in zip(run_a, run_b):
        assert np.array_equal(a, b)
        assert a.dtype == np.int8


def test_kernel_firebreak_line_stops_spread():
    from fireline.contracts import CellState

    terrain = make_terrain(11)
    grid = make_grid(terrain)
    line_x = 35
    grid.state[:, line_x] = CellState.SUPPRESSED
    w = make_weather(8.0, 270.0)
    states = kernel_run(grid, [w], 30, seed=0, kernel=StubKernel(), burn_mean_steps=6.0)
    final = states[-1]
    assert np.all(final[:, line_x] == CellState.SUPPRESSED)
    east = final[:, line_x + 1:]
    assert not np.isin(east, (CellState.BURNING, CellState.BURNT)).any(), (
        "fire must not cross or ignite cells east of a suppressed firebreak line"
    )
    # The fire reached the line from the west (test is not vacuous).
    assert np.isin(final[:, line_x - 1], (CellState.BURNING, CellState.BURNT)).any()


def test_kernel_wetness_slows_and_blocks_ignition():
    terrain = make_terrain(12)
    grid_dry = make_grid(terrain)
    grid_wet = make_grid(terrain, wetness=0.85)
    grid_block = make_grid(terrain, wetness=1.0)
    w = make_weather(6.0, 270.0)

    dry_counts, wet_counts = [], []
    for seed in range(20):
        dry = kernel_run(grid_dry, [w], 10, seed=seed, kernel=StubKernel(), burn_mean_steps=6.0)[-1]
        wet = kernel_run(grid_wet, [w], 10, seed=seed, kernel=StubKernel(), burn_mean_steps=6.0)[-1]
        dry_counts.append(int(np.isin(dry, (BURNING, BURNT)).sum()))
        wet_counts.append(int(np.isin(wet, (BURNING, BURNT)).sum()))
    assert np.mean(wet_counts) < 0.5 * np.mean(dry_counts)

    blocked = kernel_run(grid_block, [w], 10, seed=0, kernel=StubKernel(), burn_mean_steps=6.0)[-1]
    # wetness=1 multiplies ignition by 0: only the initial ignition cell is affected.
    assert int(np.isin(blocked, (BURNING, BURNT)).sum()) == 1
    assert blocked[31, 31] == BURNT


def test_kernel_west_wind_pushes_east():
    terrain = make_terrain(13)
    grid = make_grid(terrain)
    w = make_weather(8.0, 270.0)  # FROM west -> blows TO east
    dxs, dys = [], []
    for seed in range(40):
        final = kernel_run(grid, [w], 8, seed=seed, kernel=StubKernel(), burn_mean_steps=6.0)[-1]
        yy, xx = np.nonzero(np.isin(final, (BURNING, BURNT)))
        dxs.append(float(np.mean(xx - 31)))
        dys.append(float(np.mean(yy - 31)))
    assert float(np.mean(dxs)) > 0.8, f"west wind should push east, mean dx={np.mean(dxs)}"
    assert abs(float(np.mean(dys))) < 0.8, f"symmetric north/south, mean dy={np.mean(dys)}"


def test_kernel_run_hooks_before_spread_and_unit_direct_attack():
    from fireline.agents.units import UnitController
    from fireline.contracts import (
        Action, ActionKind, CellState, DEFAULT_UNIT_TYPES, Unit,
    )

    terrain = make_terrain(14)
    grid = make_grid(terrain)
    w = make_weather(6.0, 270.0)

    # A hook that direct-attacks the ignition cell at t=0 runs BEFORE spread:
    # nothing ever spreads and the cell becomes/stays BURNT.
    unit = Unit(id="u1", type="ground_crew", x=31, y=31, capacity_left=2)
    ctrl = UnitController([unit], DEFAULT_UNIT_TYPES)

    class _AttackPolicy:
        def plan(self, t, grid, weather, units, types):
            return [Action(unit_id="u1", kind=ActionKind.DIRECT_ATTACK, target=(31, 31))]

    seen_t: list[int] = []

    def _spy(t, g, weather):
        seen_t.append(t)
        return ctrl.hook(_AttackPolicy())(t, g, weather)

    states = kernel_run(
        grid, [w], 8, seed=0, kernel=StubKernel(), burn_mean_steps=6.0, hooks=[_spy],
    )
    assert seen_t == list(range(8))
    assert any(e["kind"] == ActionKind.DIRECT_ATTACK.value for e in ctrl.events)
    assert ctrl.totals()["resources_used"] > 0.0
    final = states[-1]
    assert final[31, 31] == CellState.BURNT
    assert int(np.isin(final, (CellState.BURNING, CellState.BURNT)).sum()) == 1


def test_kernel_statistically_consistent_with_particle_filter_forecast():
    terrain = make_terrain(15)
    grid = make_grid(terrain)
    speed, from_deg, burn_mean = 6.0, 270.0, 6.0
    w = make_weather(speed, from_deg)

    pf = ParticleFilter(
        terrain, StubKernel(), StubSensor(), (31, 31),
        n_particles=600, seed=0,
        wind_fn=lambda step: constant_wind(step, speed, from_deg),
        wind_jitter_deg=0.0, kernel_log_sigma=0.0,
        burn_mean_steps=burn_mean, burn_cv=0.0, forecast_dir_jitter_deg=0.0,
    )
    post = pf.run(make_thermal([]), pd.DataFrame(), 0)
    fc = pf.forecast(post, pd.DataFrame(), (3, 6), seed=0)
    pf_mean = float((fc["p_affected_now"] + fc["p_new_affected_6"]).sum())

    counts = []
    for seed in range(400):
        final = kernel_run(
            grid, [w], 6, seed=seed, kernel=StubKernel(), burn_mean_steps=burn_mean,
        )[-1]
        counts.append(int(np.isin(final, (BURNING, BURNT)).sum()))
    k_mean = float(np.mean(counts))
    rel = abs(k_mean - pf_mean) / pf_mean
    assert rel < 0.06, (
        f"kernel_run mean affected {k_mean:.2f} differs from ParticleFilter.forecast "
        f"{pf_mean:.2f} by {rel:.1%}"
    )


# ------------------------------------------------- stale-widened particle wind
def _digest_run(weather: pd.DataFrame | None = None, **extra) -> str:
    terrain = make_terrain(21)
    wfn = lambda step: constant_wind(step, 6.0, 270.0)
    cutoff = 14
    packets = _synthetic_packets(
        terrain, wfn, cutoff=cutoff, n_aff=40, n_bg=40, noise=0.15,
    )
    pf = ParticleFilter(
        terrain, StubKernel(), StubSensor(), (31, 31),
        n_particles=80, seed=17, wind_fn=wfn, burn_mean_steps=8.0, **extra,
    )
    post = pf.run(packets, pd.DataFrame() if weather is None else weather, cutoff)
    fc = pf.forecast(post, pd.DataFrame(), (3, 6), seed=5)
    h = hashlib.sha256()
    for arr in (
        post.states, post.burn_age, post.weights,
        post.diagnostics["wind_offset_deg"], post.diagnostics["burn_duration"],
        post.diagnostics["kernel_multiplier"],
        fc["p_burning_now"], fc["p_affected_now"],
        fc["p_new_affected_3"], fc["p_new_affected_6"],
    ):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def test_stale_wind_defaults_reproduce_round2_outputs_exactly():
    expected = "0c448fb68519a6369594e4b400cc6945b286a9dc4ea9aaa1e2f178fa4abef372"
    assert _digest_run() == expected
    # Explicit neutral/new params are still OFF and bit-identical.
    assert _digest_run(
        stale_after_steps=None, stale_dir_sigma_deg=0.0,
        stale_speed_sigma=0.0, shift_prob=0.0,
    ) == expected


def _wind_shift_scenario():
    """Synthetic truth: wind rotates 120 deg at step 15; weather packets lag 10 steps."""
    terrain = make_terrain(31)
    n = int(N)
    cutoff, lag, shift_step, speed, burn = 24, 10, 15, 6.0, 8.0

    def true_from(step: int) -> float:
        return 270.0 if step < shift_step else 30.0  # 270 + 120 deg

    truth_pf = ParticleFilter(
        terrain, StubKernel(), StubSensor(), (31, 31),
        n_particles=1, seed=11,
        wind_fn=lambda s: constant_wind(s, speed, true_from(s)),
        wind_jitter_deg=0.0, kernel_log_sigma=0.0, burn_cv=0.0,
        burn_mean_steps=burn,
    )
    st = np.zeros((1, n, n), dtype=np.uint8)
    ag = np.full((1, n, n), -1, dtype=np.int16)
    st[:, 31, 31] = BURNING
    ag[:, 31, 31] = 0
    dur = np.array([int(burn)], dtype=np.int32)
    rngt = np.random.default_rng(123)
    history = [st[0].copy()]
    for t in range(1, cutoff + 1):
        st, ag = truth_pf._transition(
            st, ag, dur, constant_wind(t - 1, speed, true_from(t - 1)),
            np.zeros(1), np.ones(1), rngt,
        )
        history.append(st[0].copy())

    # Noisy thermal packets around the true fire + background.
    rng = np.random.default_rng(5)
    rows = []
    means = {0: 0.0, 1: 0.85, 2: 0.55}
    for step in range(4, cutoff + 1):
        truth = history[step]
        ay, ax = np.nonzero(truth != UNBURNT)
        samples = []
        if len(ax) > 0:
            k = min(64, len(ax))
            pick = rng.choice(len(ax), size=k, replace=False)
            samples.extend(zip(ay[pick], ax[pick]))
        by = rng.integers(0, n, size=20)
        bx = rng.integers(0, n, size=20)
        samples.extend(zip(by, bx))
        for y, x in samples:
            y, x = int(y), int(x)
            if not terrain.burnable[y, x]:
                continue
            val = float(np.clip(
                means[int(truth[y, x])] + rng.normal(0.0, 0.12), 0.0, 1.0
            ))
            rows.append({
                "scenario_id": "SYN", "packet_id": f"P{len(rows):05d}",
                "source_id": "STUB", "x": x, "y": y,
                "event_step": step, "available_step": step,
                "value": val, "quality_hint": 0.8,
            })
    thermal = make_thermal(rows)

    wrows = [{
        "scenario_id": "SYN", "packet_id": f"W{s:03d}", "station_id": "S1",
        "x_m": 0.0, "y_m": 0.0, "event_step": s,
        "available_step": s + lag, "wind_speed_ms": speed,
        "wind_from_deg": true_from(s), "temp_c": 25.0, "rh_pct": 40.0,
    } for s in range(cutoff + 1)]
    weather_all = pd.DataFrame(wrows)
    # Hard rule: only packets available by the cutoff.
    weather = weather_all[weather_all["available_step"] <= cutoff].reset_index(drop=True)

    def wind_fn(step: int):
        sub = weather[weather["event_step"] <= step]
        if len(sub) == 0:
            return constant_wind(step, 0.0, 270.0)
        row = sub.sort_values("event_step").iloc[-1]
        return constant_wind(step, float(row["wind_speed_ms"]), float(row["wind_from_deg"]))

    truth_aff = (history[cutoff] != UNBURNT).astype(np.float64)
    return terrain, thermal, weather, wind_fn, truth_aff, cutoff, burn


def test_stale_wind_improves_brier_after_lagged_shift_and_is_deterministic():
    terrain, thermal, weather, wind_fn, truth_aff, cutoff, burn = _wind_shift_scenario()
    common = dict(
        terrain=terrain, kernel=StubKernel(), sensor=StubSensor(),
        ignition_xy=(31, 31), n_particles=300, seed=42, wind_fn=wind_fn,
        burn_mean_steps=burn,
    )
    off = ParticleFilter(**common)
    post_off = off.run(thermal, weather, cutoff)
    fc_off = off.forecast(post_off, weather, (3, 6), seed=0)
    brier_off = float(np.mean(
        (fc_off["p_affected_now"].astype(np.float64) - truth_aff) ** 2
    ))

    stale_kw = dict(
        stale_after_steps=1, stale_dir_sigma_deg=25.0,
        stale_speed_sigma=0.35, shift_prob=0.8,
    )
    on_a = ParticleFilter(**common, **stale_kw)
    post_a = on_a.run(thermal, weather, cutoff)
    fc_a = on_a.forecast(post_a, weather, (3, 6), seed=0)
    brier_a = float(np.mean(
        (fc_a["p_affected_now"].astype(np.float64) - truth_aff) ** 2
    ))
    assert brier_a < brier_off * 0.95, (
        f"stale-widened wind should improve Brier: on={brier_a:.5f} off={brier_off:.5f}"
    )

    # Deterministic given seed.
    on_b = ParticleFilter(**common, **stale_kw)
    post_b = on_b.run(thermal, weather, cutoff)
    fc_b = on_b.forecast(post_b, weather, (3, 6), seed=0)
    assert np.array_equal(post_a.states, post_b.states)
    assert np.array_equal(post_a.weights, post_b.weights)
    for key in TARGETS:
        assert np.array_equal(fc_a[key], fc_b[key])

    diag = post_a.diagnostics
    assert diag["staleness_per_step"] == [max(0, s - 14) for s in range(cutoff + 1)]
    assert 0.0 < diag["stale_shift_share"] <= 1.0
    assert diag["mean_abs_wind_offset_deg"] > 2.0 * post_off.diagnostics[
        "mean_abs_wind_offset_deg"
    ]
    assert np.var(diag["wind_speed_mult"]) > 0.0
    assert diag["params"]["stale_after_steps"] == 1
    assert diag["params"]["shift_prob"] == 0.8
    # Neutral diagnostics when off.
    assert post_off.diagnostics["stale_shift_share"] == 0.0
    assert np.all(post_off.diagnostics["wind_speed_mult"] == 1.0)


def test_forecast_uses_persistent_particle_wind_deviation_when_on():
    from fireline.blackout.contract import Posterior

    terrain = make_terrain(32)
    n = int(N)
    p_count = 60
    states = np.zeros((p_count, n, n), dtype=np.uint8)
    ages = np.full((p_count, n, n), -1, dtype=np.int16)
    states[:, 31, 31] = BURNING
    ages[:, 31, 31] = 0
    base_diag = {
        "burn_duration": np.full(p_count, 6, dtype=np.int32),
        "kernel_multiplier": np.ones(p_count, dtype=np.float64),
        "last_wind": {
            "speed_ms": np.full((n, n), 6.0, dtype=np.float32),
            "from_deg": np.full((n, n), 270.0, dtype=np.float32),
        },
    }
    pf = ParticleFilter(
        terrain, StubKernel(), StubSensor(), (31, 31),
        n_particles=p_count, seed=0,
        wind_fn=lambda s: constant_wind(s, 6.0, 270.0),
        stale_after_steps=1, stale_dir_sigma_deg=10.0,
        wind_jitter_deg=0.0, kernel_log_sigma=0.0, burn_cv=0.0,
        burn_mean_steps=6.0, forecast_dir_jitter_deg=0.0,
    )

    def fc(offsets, speed_mults):
        post = Posterior(
            cutoff=0, states=states, burn_age=ages,
            weights=np.full(p_count, 1.0 / p_count, dtype=np.float64),
            diagnostics={
                **base_diag,
                "wind_offset_deg": np.full(p_count, float(offsets), dtype=np.float64),
                "wind_speed_mult": np.full(p_count, float(speed_mults), dtype=np.float64),
            },
        )
        return pf.forecast(post, pd.DataFrame(), (3, 6), seed=0)

    east = fc(0.0, 1.0)["p_new_affected_6"]
    west = fc(180.0, 1.0)["p_new_affected_6"]
    yy, xx = np.nonzero(east > 0.01)
    assert float(np.mean(xx - 31)) > 0.5, "offset 0 must keep the held west wind (push east)"
    yy, xx = np.nonzero(west > 0.01)
    assert float(np.mean(xx - 31)) < -0.5, "offset 180 must reverse the held wind (push west)"

    weak = fc(0.0, 0.25)["p_new_affected_6"]
    strong = fc(0.0, 2.0)["p_new_affected_6"]
    assert float(strong.sum()) > float(weak.sum()) * 1.2, (
        "forecast must apply each particle's persistent wind speed multiplier"
    )


if __name__ == "__main__":
    from fireline.sim.particle_filter import _smoke
    _smoke()
