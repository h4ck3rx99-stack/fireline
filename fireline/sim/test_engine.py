"""Physics sanity + contract tests for fireline.sim.engine (OWNER: physics)."""
from __future__ import annotations

import time

import numpy as np
import pytest

from fireline import testworld as tw
from fireline.contracts import CellState, FuelClass, GridState, Weather
from fireline.sim.engine import (
    DEFAULT_PARAMS, PARAMS_PATH, load_params, reload_params, resolve_params, run, step,
)

BURNING = int(CellState.BURNING)
BURNT = int(CellState.BURNT)
SUPPRESSED = int(CellState.SUPPRESSED)


def lit(kind: str = "flat", x: int = 32, y: int = 32, **kw) -> GridState:
    g = tw.make_grid(0, kind)
    g.state[y, x] = CellState.BURNING
    g.burn_steps_left[y, x] = 3
    for k, v in kw.items():
        setattr(g, k, v)
    return g


def burned_mask(states: list[np.ndarray]) -> np.ndarray:
    return np.isin(states[-1], (BURNING, BURNT))


def extents(states: list[np.ndarray], x: int = 32, y: int = 32):
    ys, xs = np.nonzero(burned_mask(states))
    return {
        "n": int(ys.size),
        "w": int(x - xs.min()), "e": int(xs.max() - x),
        "north": int(y - ys.min()), "s": int(ys.max() - y),
        "dx": float(xs.mean() - x), "dy": float(ys.mean() - y),
    }


def calm(n: int) -> list[Weather]:
    return tw.make_weather(n, seed=0, wind_speed_ms=0.0, wind_dir_deg=270.0)


# ------------------------------------------------------------------ config
def test_physics_yaml_matches_defaults():
    assert PARAMS_PATH.exists()
    p = load_params(PARAMS_PATH)
    for k in ("p_h", "c1", "c2", "a", "p_veg_TREE", "burn_steps_TREE", "spotting_enabled"):
        assert k in p
    assert 0.0 < p["p_h"] < 1.0
    assert p["spotting_enabled"] == 0.0          # spotting off by default
    assert p["burn_steps_TREE"] > p["burn_steps_GRASS"] > 0
    # every flattened yaml key is known (catches yaml/code drift)
    raw = __import__("yaml").safe_load(PARAMS_PATH.read_text())
    flat: dict = {}
    def walk(d, pre=""):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, pre + k + "_")
            else:
                flat[pre + k] = v
    walk(raw["params"])
    missing = set(flat) - set(DEFAULT_PARAMS)
    assert not missing, f"yaml keys not in DEFAULT_PARAMS: {missing}"
    assert set(DEFAULT_PARAMS) <= set(p)


def test_resolve_params_override_and_typo():
    p = resolve_params({"p_h": 0.3, "a": 0.1})
    assert p["p_h"] == 0.3 and p["a"] == 0.1
    assert DEFAULT_PARAMS["p_h"] != 0.3
    with pytest.raises(KeyError):
        resolve_params({"ph": 0.3})


# ------------------------------------------------------------------ contract
@pytest.mark.parametrize("kind", ["flat", "ramp", "hills"])
def test_contract_step_and_run(kind):
    g = tw.make_grid(0, kind)
    g.state[32, 32] = CellState.BURNING
    g.validate()
    w = tw.make_weather(10, seed=1)
    rng = np.random.default_rng(0)
    g2 = step(g, w[0], rng)
    assert isinstance(g2, GridState) and g2.shape == (64, 64)
    assert g2.state.dtype == np.int8 and g2.burn_steps_left.dtype == np.int16
    g2.validate()
    assert g.state[32, 32] == CellState.BURNING  # input untouched
    assert g2 is not g
    # mutating the result must not touch the input
    g3 = step(g, w[0], np.random.default_rng(0))
    g3.state[:] = 0
    assert g.state[32, 32] == CellState.BURNING

    states = run(g, w, 8, seed=0)
    assert len(states) == 9                      # initial + 8 steps
    assert states[0].dtype == np.int8 and states[0].shape == (64, 64)
    assert (states[0] == g.state).all()          # frame 0 is the initial state
    for s in states[1:]:
        assert np.isin(s, [0, 1, 2, 3]).all()
    final = g.copy()
    final.state = states[-1]
    final.validate()


def test_run_short_weather_and_empty_series():
    g = lit()
    w = tw.make_weather(1, seed=0)
    states = run(g, w, 4, seed=0)       # repeats the last weather
    assert len(states) == 5
    with pytest.raises(ValueError):
        run(g, [], 3, seed=0)


def test_non_burnable_never_burns():
    g = lit("hills", 32, 32)
    states = run(g, tw.make_weather(30, seed=0, wind_speed_ms=10.0), 30, seed=2)
    for s in states:
        assert not (s[~g.burnable] == BURNING).any()
        assert not (s[~g.burnable] == BURNT).any()


# ------------------------------------------------------------------ determinism
def test_deterministic_same_seed():
    g = lit("hills", 20, 25)
    w = tw.make_weather(40, seed=4, wind_speed_ms=6.0)
    a = run(g, w, 40, seed=11)
    b = run(g, w, 40, seed=11)
    for sa, sb in zip(a, b):
        assert (sa == sb).all()
    c = run(g, w, 40, seed=12)
    assert any((sa != sc).any() for sa, sc in zip(a, c))


# ------------------------------------------------------------------ sanity tests
def test_flat_no_wind_is_roughly_circular():
    g = lit("flat")
    states = run(g, calm(40), 20, seed=0, params={"p_h": 0.5})
    b = burned_mask(states)
    assert b.sum() > 300
    ys, xs = np.nonzero(b)
    ang = np.degrees(np.arctan2(ys - 32, xs - 32)) % 360.0
    sectors = np.histogram(ang, bins=8, range=(0, 360))[0]
    assert sectors.min() > 0
    assert sectors.max() / sectors.min() < 1.35      # no directional bias
    e = extents(states)
    assert abs(e["e"] - e["w"]) <= 2 and abs(e["north"] - e["s"]) <= 2
    assert abs(e["dx"]) < 1.5 and abs(e["dy"]) < 1.5
    # the actual probability is isotropic: same p for all 8 neighbours (flat, V=0)
    from fireline.sim.engine import _wind_factors
    speed, direction = _wind_factors(0.0, 0.0, resolve_params())
    assert speed == pytest.approx(1.0)
    assert np.allclose(direction, 1.0)


def test_strong_east_wind_elongates_to_east():
    # wind FROM the west (270) blows TO the east (90)
    g = lit("flat")
    w = tw.make_weather(40, seed=0, wind_speed_ms=12.0, wind_dir_deg=270.0)
    states = run(g, w, 20, seed=0, params={"p_h": 0.3})
    e = extents(states)
    assert e["e"] - e["w"] >= 14            # far further east than west
    assert e["dx"] > 6.0                    # centroid pushed downwind
    # and the opposite wind mirrors it
    g2 = lit("flat")
    w2 = tw.make_weather(40, seed=0, wind_speed_ms=12.0, wind_dir_deg=90.0)
    e2 = extents(run(g2, w2, 20, seed=0, params={"p_h": 0.3}))
    assert e2["w"] - e2["e"] >= 14
    assert e2["dx"] < -6.0


def test_upslope_spreads_faster_than_downslope():
    # ramp rises to the east -> east is upslope, west is downslope
    w = calm(40)
    ramp = extents(run(lit("ramp"), w, 30, seed=0, params={"p_h": 0.18}))
    flat = extents(run(lit("flat"), w, 30, seed=0, params={"p_h": 0.18}))
    assert ramp["e"] > ramp["w"] + 4
    assert ramp["dx"] > 3.0
    assert ramp["dx"] > flat["dx"] + 2.5
    assert ramp["e"] > flat["e"]            # same seed: uphill beats flat


def test_firebreak_ring_stops_fire():
    g = lit("flat")
    yy, xx = np.mgrid[0:64, 0:64]
    ring = np.maximum(np.abs(yy - 32), np.abs(xx - 32)) == 5
    g.state[ring] = CellState.SUPPRESSED
    states = run(g, calm(50), 40, seed=0, params={"p_h": 0.5})
    final = states[-1]
    dist = np.maximum(np.abs(yy - 32), np.abs(xx - 32))
    assert (final[ring] == SUPPRESSED).all()
    assert (final[dist > 5] == 0).all()          # nothing escaped the ring
    assert (final[dist < 5] == BURNING).sum() + (final[dist < 5] == BURNT).sum() > 40
    assert burned_mask(states).sum() == (dist < 5).sum()


def test_fully_wet_fuel_does_not_spread():
    g = lit("flat")
    g.fuel_moisture[:] = 1.0
    g.validate()
    states = run(g, calm(20), 10, seed=0, params={"p_h": 0.9})
    assert burned_mask(states).sum() == 1        # only the ignition cell
    # and the seed burns out on schedule (grass = 2 steps here)
    assert states[-1][32, 32] == BURNT


def test_rain_and_wetness_suppress_and_decay():
    g = lit("flat")
    w_rain = Weather(wind_speed_ms=0.0, wind_dir_deg=0.0, temp_c=20.0, rh_pct=95.0, rain_mm=6.0)
    g2 = step(g, w_rain, np.random.default_rng(0), {"p_h": 0.9})
    assert g2.wetness[32, 33] == pytest.approx(1.0)     # 6 mm >= rain_full_mm (4 mm)
    assert burned_mask([g2.state]).sum() == 1           # soaked -> no spread
    # wetness decays on dry steps
    w_dry = Weather(wind_speed_ms=0.0, wind_dir_deg=0.0, temp_c=20.0, rh_pct=30.0, rain_mm=0.0)
    g3 = step(g2, w_dry, np.random.default_rng(0))
    assert float(g3.wetness.max()) == pytest.approx(0.85, abs=1e-6)
    # wet_line sets wetness = 1 -> no ignition of that cell
    g4 = lit("flat")
    g4.wetness[32, 33] = 1.0
    g4.wetness[33, 32] = 1.0
    states = run(g4, calm(5), 3, seed=0, params={"p_h": 0.9})
    # direct neighbours blocked; the fire only gets out through diagonal / unwet cells
    assert not (states[1][32, 33] == BURNING)


def test_burn_duration_per_fuel_class():
    def lifetime(fc: FuelClass) -> int:
        g = lit("flat")
        g.fuel_class[:] = int(fc)
        g.burnable[:] = fc != FuelClass.NONE
        # keep only the ignition cell burnable so only its clock is tested
        nb = np.zeros((64, 64), bool)
        nb[31:34, 31:34] = True
        nb[32, 32] = False
        g.burnable[nb] = False
        g.state[:] = 0
        g.state[32, 32] = CellState.BURNING
        g.burn_steps_left[:] = 0
        g.validate()
        states = run(g, calm(10), 10, seed=0)
        first_burnt = next(i for i, s in enumerate(states) if s[32, 32] == BURNT)
        return first_burnt

    assert lifetime(FuelClass.GRASS) == 8
    assert lifetime(FuelClass.SHRUB) == 8
    assert lifetime(FuelClass.TREE) == 10
    assert lifetime(FuelClass.CROP) == 6
    assert lifetime(FuelClass.WETLAND) == 4


def test_spotting_off_by_default_and_on_with_strong_wind():
    g = lit("flat")
    g.state[:] = 0
    g.state[32, 32] = CellState.BURNING
    g.burn_steps_left[32, 32] = 12
    w = tw.make_weather(12, seed=0, wind_speed_ms=12.0, wind_dir_deg=270.0)
    base = {"p_h": 0.0, "burn_steps_GRASS": 12}
    off = run(g, w, 10, seed=5, params=base)
    assert burned_mask(off).sum() == 1                 # no contact spread, no spotting
    on = run(g, w, 10, seed=5, params={**base, "spotting_enabled": 1.0,
                                       "spotting_p_per_step": 0.5})
    b = burned_mask(on)
    assert b.sum() > 1
    ys, xs = np.nonzero(b & (np.arange(64)[None, :] != 32))
    # embers land downwind (east) 1..max_cells from a burning cell; chains can walk further
    assert (xs >= 33).all()
    assert (xs <= 32 + 3 * 10).all()
    # below the wind threshold nothing spots
    w_calm = tw.make_weather(12, seed=0, wind_speed_ms=3.0, wind_dir_deg=270.0)
    weak = run(g, w_calm, 10, seed=5, params={**base, "spotting_enabled": 1.0,
                                             "spotting_p_per_step": 0.9})
    assert burned_mask(weak).sum() == 1


def test_wind_direction_field_is_downwind_biased():
    from fireline.sim.engine import _wind_factors
    p = resolve_params()
    speed, direction = _wind_factors(10.0, 270.0, p)  # FROM east (90) -> TO west (270)
    # NEIGHBOUR_BEARING_DEG = N, NE, E, SE, S, SW, W, NW
    assert direction[2] == pytest.approx(1.0, abs=1e-6)        # east source -> fire runs west, downwind
    assert direction[6] == pytest.approx(min(direction), abs=1e-6)  # west source -> fire runs east, upwind
    assert direction[6] < 0.1
    assert speed == pytest.approx(np.exp(p["c1"] * 10.0))


# ------------------------------------------------------------------ hooks
def test_hooks_called_before_spread_in_order():
    g = lit("flat")
    calls: list[int] = []

    def ring_hook(t: int, grid: GridState, w: Weather) -> GridState:
        calls.append(t)
        if t == 0:
            yy, xx = np.mgrid[0:64, 0:64]
            grid.state[np.maximum(np.abs(yy - 32), np.abs(xx - 32)) == 4] = CellState.SUPPRESSED
        return grid

    states = run(g, calm(30), 12, seed=0, hooks=ring_hook, params={"p_h": 0.5})
    assert calls == list(range(12))
    yy, xx = np.mgrid[0:64, 0:64]
    assert (states[1][np.maximum(np.abs(yy - 32), np.abs(xx - 32)) == 4] == SUPPRESSED).all()
    assert (states[-1][np.maximum(np.abs(yy - 32), np.abs(xx - 32)) > 4] == 0).all()


def test_hooks_sequence_and_direct_attack():
    g = lit("flat")

    def wet(t, grid, w):
        if t >= 2:
            grid.wetness[32, 33] = 1.0
        return grid

    def stop(t, grid, w):
        if t == 1:  # extinguish every burning cell (direct_attack)
            grid.state[grid.state == CellState.BURNING] = CellState.BURNT
        return grid

    states = run(g, calm(10), 6, seed=0, hooks=[wet, stop], params={"p_h": 0.5})
    assert states[2][32, 32] == BURNT
    # after the attack nothing is burning any more
    assert not (states[-1] == BURNING).any()


def test_hook_receives_weather_and_time():
    g = lit("flat")
    seen: list[tuple[int, float]] = []
    w = tw.make_weather(5, seed=0, wind_speed_ms=7.0)

    def hook(t, grid, weather):
        seen.append((t, weather.wind_speed_ms))
        return grid

    run(g, w, 5, seed=0, hooks=hook)
    assert [t for t, _ in seen] == [0, 1, 2, 3, 4]
    assert seen[0][1] == w[0].wind_speed_ms


# ------------------------------------------------------------------ speed
def test_speed_300_steps(capsys):
    """Design target is < 0.5 s; the assertion is a generous 3 s so slow or busy machines pass
    while a real regression (e.g. a per-cell Python loop) still fails. Always prints the time."""
    g = tw.make_grid(0, "hills")
    g.state[32, 32] = CellState.BURNING
    g.burn_steps_left[32, 32] = 3
    w = tw.make_weather(300, seed=0, wind_speed_ms=5.0)
    times = []
    for _ in range(3):                       # best of 3: robust to host load spikes
        t0 = time.perf_counter()
        states = run(g, w, 300, seed=0)
        times.append(time.perf_counter() - t0)
    dt = min(times)
    assert len(states) == 301
    with capsys.disabled():
        print(f"\n[speed] 300 steps on hills: best {dt * 1000:.0f} ms of "
              f"{[round(t * 1000) for t in times]} ms (design target < 500 ms), "
              f"burned {burned_mask(states).sum()} cells")
    assert dt < 3.0, f"300 steps took {dt:.3f}s (bound 3s, design target 0.5s)"


def test_no_python_loop_over_cells():
    """Vectorised: cost is flat in the number of burning cells (one step on a huge fire is
    not dramatically slower than on a one-cell fire)."""
    def timed(grid: GridState) -> float:
        w = tw.make_weather(20, seed=0, wind_speed_ms=5.0)
        t0 = time.perf_counter()
        for _ in range(20):
            grid = step(grid, w[0], np.random.default_rng(0), {"p_h": 0.5})
        return time.perf_counter() - t0

    small = lit("flat")
    big = lit("flat")
    big.state[:] = CellState.BURNING
    big.burn_steps_left[:] = 5
    t_small = min(timed(small) for _ in range(3))
    t_big = min(timed(big) for _ in range(3))
    assert t_big < t_small * 4 + 0.02


def test_hook_returning_none_is_tolerated():
    g = lit("flat")

    def inplace(t, grid, w):
        if t == 0:
            grid.state[32, 33] = CellState.SUPPRESSED
        return None

    states = run(g, calm(5), 3, seed=0, hooks=inplace)
    assert states[1][32, 33] == SUPPRESSED
    assert states[-1][32, 33] == SUPPRESSED


def test_ignition_prob_weight_is_off_by_default():
    w = calm(10)
    g1 = lit("flat")
    g1.ignition_prob[:] = 0.1
    g2 = lit("flat")
    g2.ignition_prob[:] = 0.9
    a = run(g1, w, 10, seed=0)
    b = run(g2, w, 10, seed=0)
    assert all((x == y).all() for x, y in zip(a, b))       # pure physics ignores ignition_prob
    c = run(g1, w, 10, seed=0, params={"ignition_prob_weight": 1.0})
    d = run(g2, w, 10, seed=0, params={"ignition_prob_weight": 1.0})
    assert any((x != y).any() for x, y in zip(c, d))       # opt-in risk weighting changes spread
    assert burned_mask(c).sum() < burned_mask(d).sum()


def test_reload_params_reads_yaml(tmp_path):
    p = tmp_path / "physics.yaml"
    p.write_text("params:\n  p_h: 0.33\n  spotting:\n    enabled: true\n", encoding="utf-8")
    got = load_params(p)
    assert got["p_h"] == 0.33 and got["spotting_enabled"] == 1.0
    assert got["c2"] == DEFAULT_PARAMS["c2"]
    reload_params()
