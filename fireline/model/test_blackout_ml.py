"""Tests for THE BLACKOUT ML components (SpreadKernel, SensorModel, Calibrator)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline.blackout.contract import (
    BURNING,
    BURNT,
    N,
    TARGETS,
    THERMAL_COLS,
    UNBURNT,
    WEATHER_COLS,
    BlackoutData,
    Terrain,
)
from fireline.model.blackout_ml import (
    FEATURE_NAMES,
    SENSOR_SOURCES,
    Calibrator,
    SensorModel,
    SpreadKernel,
    _dev_load_blackout,
    conflict_report,
    quality_hint_report,
    sensor_loo_report,
)

RAW_REAL = Path(__file__).resolve().parents[2] / "data" / "raw_twist"


# --------------------------------------------------------------------------- fixtures
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def make_transitions(n: int = 400, n_scenarios: int = 10, seed: int = 0, nonlinear: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fuel = rng.uniform(0.05, 1.0, n)
    moist = rng.uniform(0.05, 0.5, n)
    slope = rng.uniform(-30.0, 30.0, n)
    wind = rng.uniform(-12.0, 12.0, n)
    dist = rng.choice([100.0, 141.42], n)
    if nonlinear:
        z = 2.5 * np.sign(slope) * np.sign(wind) + 1.5 * (fuel - 0.5) - 2.0 * (moist - 0.25)
    else:
        z = -1.1 + 3.0 * fuel - 5.0 * moist + 0.045 * slope + 0.12 * wind - 0.009 * dist
    y = rng.binomial(1, _sigmoid(z))
    # guarantee both classes
    y[0], y[1] = 0, 1
    return pd.DataFrame({
        "scenario_id": np.arange(n) % n_scenarios,
        "fuel_density": fuel,
        "moisture": moist,
        "slope_deg": slope,
        "wind_toward_target_ms": wind,
        "distance_m": dist,
        "ignited_next_step": y,
    })


def make_blackout_data(seed: int = 0, cutoffs=(18, 30)) -> BlackoutData:
    """Synthetic 64x64 BlackoutData with CAL01 truth and sensor packets."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:N, 0:N]
    burnable = ((xx + 2 * yy) % 19 != 0)
    packets = []
    truth_rows = []
    packet_counter = 0
    for cp in cutoffs:
        r_b = 2 + cp // 12
        r_a = 6 + cp // 4
        d_center = np.hypot(xx - 31, yy - 31)
        burning = burnable & (d_center <= r_b)
        affected = burnable & (d_center <= r_a)
        burnt = affected & ~burning
        state = np.zeros((N, N), dtype=int)
        state[affected] = BURNT
        state[burning] = BURNING
        for y in range(N):
            for x in range(N):
                truth_rows.append({
                    "scenario_id": "CAL01", "cutoff_step": cp, "x": x, "y": y,
                    "burning_now": int(state[y, x] == BURNING),
                    "affected_now": int(state[y, x] != UNBURNT),
                    "new_affected_3": int(state[y, x] == BURNING),
                    "new_affected_6": int(state[y, x] == BURNT),
                    "burnable": int(burnable[y, x]),
                })
        cells_by_state = {
            UNBURNT: np.argwhere(state == UNBURNT),
            BURNING: np.argwhere(state == BURNING),
            BURNT: np.argwhere(state == BURNT),
        }
        for s_idx, src in enumerate(SENSOR_SOURCES):
            # sample per state, always including all burning cells
            chosen = []
            for st, count in ((UNBURNT, 90), (BURNING, 40), (BURNT, 50)):
                pool = cells_by_state[st]
                if len(pool) == 0:
                    continue
                take = min(count, len(pool))
                pick = rng.choice(len(pool), size=take, replace=False)
                chosen.append((st, pool[pick]))
            for st, cells in chosen:
                for y, x in cells:
                    if st == BURNING:
                        v = rng.beta(7.0, 2.0)
                    elif st == BURNT:
                        v = rng.beta(3.0, 5.0)
                    else:
                        v = rng.beta(2.0, 6.0)
                    packet_counter += 1
                    packets.append({
                        "scenario_id": "CAL01",
                        "packet_id": f"CAL01-T{packet_counter:06d}",
                        "source_id": src,
                        "x": int(x), "y": int(y),
                        "event_step": cp,
                        "available_step": cp + int(rng.integers(0, 3)),
                        "value": float(np.clip(v, 0.0, 1.0)),
                        "quality_hint": float(rng.uniform(0.1, 1.0)),
                    })
            # one aged packet per source (event_step = cp - 3, still available by cp)
            y, x = 31, 31
            packet_counter += 1
            packets.append({
                "scenario_id": "CAL01", "packet_id": f"CAL01-T{packet_counter:06d}",
                "source_id": src, "x": int(x), "y": int(y),
                "event_step": cp - 3, "available_step": cp,
                "value": 0.8, "quality_hint": 0.5,
            })
    thermal = pd.DataFrame(packets, columns=THERMAL_COLS)
    truth = pd.DataFrame(truth_rows)
    terrain = Terrain(
        elevation_m=np.zeros((N, N), np.float32),
        slope_deg=np.zeros((N, N), np.float32),
        aspect_deg=np.zeros((N, N), np.float32),
        fuel_density=np.full((N, N), 0.5, np.float32),
        fuel_moisture=np.full((N, N), 0.25, np.float32),
        land_cover=np.zeros((N, N), np.int32),
        burnable=burnable,
    )
    return BlackoutData(
        terrain=terrain, resources=[], thermal=thermal,
        weather=pd.DataFrame(columns=WEATHER_COLS),
        climatology=pd.DataFrame(), checkpoints=pd.DataFrame(),
        catalog=pd.DataFrame(), truth=truth,
        transitions=make_transitions(120, 6, seed), cleaning_report={},
    )


# --------------------------------------------------------------------------- SpreadKernel
def test_kernel_fit_predict_and_determinism():
    df = make_transitions(400, 10, seed=1)
    k1 = SpreadKernel(seed=0).fit(df)
    k2 = SpreadKernel(seed=0).fit(df)
    m = k1.metrics_
    assert m["n"] == 400 and m["n_groups"] == 10
    assert m["winner"] in ("logistic", "lightgbm")
    assert set(m["logistic"]) == {"auc", "logloss", "brier"}
    assert set(m["lightgbm"]) == {"auc", "logloss", "brier"}
    assert m["logistic"]["logloss"] < 0.69  # beats constant base-rate score
    assert m["calibrator_chosen"] in ("identity", "platt", "isotonic")
    assert len(m["reliability"]) == 10

    # vectorised predictions, shapes and broadcasting
    args = (df["fuel_density"].to_numpy(), df["moisture"].to_numpy(),
            df["slope_deg"].to_numpy(), df["wind_toward_target_ms"].to_numpy(),
            df["distance_m"].to_numpy())
    p1 = k1.p_ignite(*args)
    p2 = k2.p_ignite(*args)
    assert p1.shape == (400,)
    assert np.all((p1 > 0) & (p1 < 1))
    np.testing.assert_allclose(p1, p2, rtol=0, atol=1e-12)

    grid = k1.p_ignite(np.full((64, 64), 0.5), 0.25, 5.0, 4.0, 100.0)
    assert grid.shape == (64, 64)
    scalar = k1.p_ignite(0.5, 0.25, 5.0, 4.0, 100.0)
    assert scalar.shape == ()
    np.testing.assert_allclose(grid[0, 0], scalar)

    # monotonicity in the physically meaningful directions
    lo = k1.p_ignite(0.2, 0.25, 0.0, 0.0, 100.0)
    hi_fuel = k1.p_ignite(0.9, 0.25, 0.0, 0.0, 100.0)
    hi_moist = k1.p_ignite(0.2, 0.45, 0.0, 0.0, 100.0)
    hi_wind = k1.p_ignite(0.2, 0.25, 0.0, 10.0, 100.0)
    hi_slope = k1.p_ignite(0.2, 0.25, 25.0, 0.0, 100.0)
    assert hi_fuel > lo and hi_moist < lo and hi_wind > lo and hi_slope > lo


def test_kernel_nan_rows_and_benchmark():
    df = make_transitions(300, 6, seed=2)
    df.loc[3, "moisture"] = np.nan
    df.loc[7, "fuel_density"] = np.nan
    k = SpreadKernel(seed=0).fit(df)
    assert k.metrics_["n_dropped_rows"] == 2
    assert k.metrics_["n"] == 298
    bench = k.benchmark(n=50_000, seed=0)
    assert bench["calls_per_sec"] > 100_000
    assert bench["seconds"] < 2.0
    assert 0.0 < bench["mean_p"] < 1.0


def test_kernel_lightgbm_branch_fast_path():
    df = make_transitions(360, 9, seed=3, nonlinear=True)
    k = SpreadKernel(seed=0, force="lightgbm").fit(df)
    assert k.kind_ == "lightgbm"
    assert k.fast_path_ == "distilled_logistic_poly2"
    assert "distillation" in k.metrics_
    assert k.metrics_["distillation"]["mean_abs_diff"] < 0.20
    assert k.metrics_["distillation"]["pearson_r"] > 0.8
    p_fast = k.p_ignite(df["fuel_density"], df["moisture"], df["slope_deg"],
                        df["wind_toward_target_ms"], df["distance_m"])
    p_exact = k.p_ignite_exact(df["fuel_density"], df["moisture"], df["slope_deg"],
                               df["wind_toward_target_ms"], df["distance_m"])
    assert p_fast.shape == p_exact.shape == (len(df),)
    assert np.corrcoef(p_fast, p_exact)[0, 1] > 0.7


def test_kernel_unfitted_raises():
    k = SpreadKernel()
    with pytest.raises(RuntimeError):
        k.p_ignite(0.5, 0.25, 0.0, 0.0, 100.0)


# --------------------------------------------------------------------------- SensorModel
def test_sensor_loglik_shape_age_conflict_and_fallback():
    data = make_blackout_data(seed=0)
    model = SensorModel().fit(data)
    assert model.n_labeled_ > 100
    assert set(model.reliability_) >= set(SENSOR_SOURCES)
    assert all(0.2 <= v <= 1.0 for v in model.reliability_.values())

    base = pd.DataFrame({
        "scenario_id": ["CAL01"] * 5,
        "packet_id": [f"p{i}" for i in range(5)],
        "source_id": ["DRONE_A", "DRONE_A", "DRONE_B", "UNKNOWN", "SAT_A"],
        "x": [10, 10, 20, 21, 22],
        "y": [10, 10, 20, 21, 22],
        "event_step": [30, 18, 30, 30, 30],
        "available_step": [30, 30, 30, 30, 30],
        "value": [0.9, 0.9, 0.05, 0.5, 0.9],
        "quality_hint": [0.8] * 5,
    })
    ll = model.loglik(base, now_step=30)
    assert ll.shape == (5, 3)
    assert np.isfinite(ll).all()

    # age decay: same reading carries less information 12 steps later
    young = base.iloc[[0]].copy()
    old = base.iloc[[0]].copy()
    old["event_step"] = 18
    d_young = np.abs(model.loglik(young, 30) - np.log(1 / 3)).sum()
    d_old = np.abs(model.loglik(old, 30) - np.log(1 / 3)).sum()
    assert d_young > d_old > 0

    # conflict down-weighting: two strongly disagreeing sources on one cell/step
    pair = pd.DataFrame({
        "scenario_id": ["CAL01", "CAL01"],
        "packet_id": ["a", "b"],
        "source_id": ["DRONE_A", "DRONE_B"],
        "x": [25, 25], "y": [25, 25],
        "event_step": [30, 30], "available_step": [30, 30],
        "value": [0.05, 0.95], "quality_hint": [0.8, 0.8],
    })
    m_on = SensorModel(downweight_conflicts=True).fit(data)
    m_off = SensorModel(downweight_conflicts=False).fit(data)
    d_on = np.abs(m_on.loglik(pair, 30) - np.log(1 / 3)).sum()
    d_off = np.abs(m_off.loglik(pair, 30) - np.log(1 / 3)).sum()
    assert d_on < d_off

    # empty frame
    empty = base.iloc[0:0]
    assert model.loglik(empty, 30).shape == (0, 3)


def test_sensor_fit_never_touches_excluded_cutoff_truth():
    data = make_blackout_data(seed=1, cutoffs=(18, 30, 42))
    m1 = SensorModel().fit(data, exclude_cutoffs=(30,))

    scrambled = copy.deepcopy(data)
    mask = scrambled.truth["cutoff_step"] == 30
    rng = np.random.default_rng(99)
    for col in ("burning_now", "affected_now", "new_affected_3", "new_affected_6"):
        scrambled.truth.loc[mask, col] = rng.permutation(
            scrambled.truth.loc[mask, col].to_numpy()
        )
    # also completely replace the excluded truth rows with garbage
    scrambled.truth.loc[mask, ["burning_now", "affected_now"]] = 0
    m2 = SensorModel().fit(scrambled, exclude_cutoffs=(30,))

    assert m1.cutoffs_used_ == m2.cutoffs_used_ == (18, 42)
    assert m1.exclude_cutoffs_ == m2.exclude_cutoffs_ == (30,)
    assert m1.label_counts_ == m2.label_counts_
    assert m1.reliability_ == m2.reliability_
    np.testing.assert_array_equal(m1.edges_, m2.edges_)
    np.testing.assert_allclose(m1.fallback_probs_, m2.fallback_probs_, rtol=0, atol=0)
    for s in SENSOR_SOURCES:
        np.testing.assert_allclose(m1.probs_[s], m2.probs_[s], rtol=0, atol=0)

    probe = data.thermal.head(50)
    np.testing.assert_allclose(m1.loglik(probe, 42), m2.loglik(probe, 42), rtol=0, atol=0)

    # sanity: the excluded cutoff really is used when not excluded
    m_all = SensorModel().fit(data)
    assert 30 in m_all.cutoffs_used_
    assert m_all.label_counts_ != m1.label_counts_


def test_sensor_reports_run():
    data = make_blackout_data(seed=2, cutoffs=(18, 30))
    loo = sensor_loo_report(data)
    assert set(loo["per_source"]) >= set(SENSOR_SOURCES)
    for row in loo["per_source"].values():
        assert row["n"] > 0
        assert np.isfinite(row["auc"]) or row["burning_positives"] == 0
    conflict = conflict_report(data)
    assert "DRONE_A_vs_DRONE_B" in conflict["pairs"]
    q = quality_hint_report(data, seed=0, n_perm=50)
    assert "pooled" in q and "auc_q_for_correct" in q["pooled"]
    assert q["verdict"] in ("ignore", "weak_signal_check_per_source")


# --------------------------------------------------------------------------- Calibrator
def test_calibrator_auto_and_clip():
    rng = np.random.default_rng(0)
    p_true = rng.uniform(0.02, 0.98, 3000)
    y = rng.binomial(1, p_true)
    raw = _sigmoid(3.0 * np.log(p_true / (1 - p_true)))  # overconfident
    raw_dict = {t: raw.reshape(50, 60) for t in TARGETS}
    truth_dict = {t: y.reshape(50, 60) for t in TARGETS}
    cal = Calibrator(method="auto", seed=0).fit(raw_dict, truth_dict)
    out = cal.apply(raw_dict)
    assert set(out) == set(TARGETS)
    for t in TARGETS:
        assert out[t].shape == (50, 60)
        assert out[t].min() >= 1e-4 and out[t].max() <= 1 - 1e-4
    # calibrated log loss should not be worse than the overconfident raw score
    raw_ll = -np.mean(y * np.log(np.clip(raw, 1e-6, 1 - 1e-6))
                      + (1 - y) * np.log(np.clip(1 - raw, 1e-6, 1 - 1e-6)))
    cal_ll = -np.mean(y * np.log(out["p_burning_now"].ravel())
                      + (1 - y) * np.log(1 - out["p_burning_now"].ravel()))
    assert cal_ll <= raw_ll + 1e-6
    # deterministic
    cal2 = Calibrator(method="auto", seed=0).fit(raw_dict, truth_dict)
    assert cal.methods_ == cal2.methods_
    np.testing.assert_allclose(cal.apply(raw_dict)["p_burning_now"],
                               cal2.apply(raw_dict)["p_burning_now"], rtol=0, atol=1e-12)


def test_calibrator_platt_monotone_and_extremes():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 500)
    y = rng.binomial(1, np.clip(p, 0.05, 0.95))
    cal = Calibrator(method="platt").fit({"t": p}, {"t": y})
    probe = np.array([0.0, 0.01, 0.2, 0.5, 0.8, 0.99, 1.0])
    out = cal.apply({"t": probe})["t"]
    assert np.all(np.diff(out) >= 0)
    assert out.min() >= 1e-4 and out.max() <= 1 - 1e-4
    # unknown target in apply falls back to clipped identity, preserving shape
    unknown = cal.apply({"missing": np.array([[0.0, 1.0], [0.5, -1.0]])})["missing"]
    assert unknown.shape == (2, 2)
    assert np.all((unknown >= 1e-4) & (unknown <= 1 - 1e-4))


def test_calibrator_constant_target():
    raw = {"p_burning_now": np.linspace(0, 1, 100)}
    truth = {"p_burning_now": np.zeros(100)}
    cal = Calibrator().fit(raw, truth)
    assert cal.methods_["p_burning_now"] == "constant"
    out = cal.apply(raw)["p_burning_now"]
    assert np.all((out >= 1e-4) & (out <= 1 - 1e-4))
    assert np.allclose(out, out[0])


# --------------------------------------------------------------------------- dev loader
def _write_minimal_raw(root: Path) -> None:
    (root / "core_reference").mkdir(parents=True)
    pd.DataFrame([
        ["CAL01", "P1", "DRONE_A", "C2015", 18, 19, 50.0, "pct", 0.9],
        ["CAL01", "P1", "DRONE_A", "C2015", 18, 19, 50.0, "pct", 0.9],   # duplicate
        ["CAL01", "P2", "SAT_A", "C2016", 18, 20, 0.4, "fraction", 0.8],
        ["CAL01", "P3", "DRONE_B", "C0000", 18, 19, -999.0, "pct", 0.7],  # invalid
        ["CAL01", "P4", "DRONE_B", "C0063", 18, 19, 190.0, "pct", 0.7],   # > 1 after pct
        ["CAL01", "P5", "GROUND_A", "C0001", 18, 19, np.nan, "fraction", 0.7],
    ], columns=["scenario_id", "packet_id", "source_id", "cell_id", "event_step",
                "available_step", "thermal_value", "thermal_unit", "quality_hint"]).to_csv(
        root / "thermal_packets.csv", index=False)
    pd.DataFrame([
        ["CAL01", "W1", "S1", 18, 19, 100.0, 200.0, 36.0, "km/h", 400.0, 25.0, 50.0],
        ["CAL01", "W2", "S1", 18, 19, 100.0, 200.0, 5.0, "m/s", 120.0, 25.0, 50.0],
        ["CAL01", "W2", "S1", 18, 19, 100.0, 200.0, 5.0, "m/s", 120.0, 25.0, 50.0],
    ], columns=["scenario_id", "packet_id", "station_id", "event_step", "available_step",
                "x_m", "y_m", "wind_speed", "speed_unit", "wind_from_deg", "temp_c",
                "humidity_pct"]).to_csv(root / "weather_packets.csv", index=False)
    pd.DataFrame([
        ["CAL01", 18, "C2015", 1, 1, 1, 1, 1],
    ], columns=["scenario_id", "cutoff_step", "cell_id", "burning_now", "affected_now",
                "new_affected_3", "new_affected_6", "burnable"]).to_csv(
        root / "calibration_truth.csv", index=False)
    pd.DataFrame([["CAL01", 18, 180, 3, 6]], columns=[
        "scenario_id", "cutoff_step", "cutoff_minute", "forecast_horizon_steps_1",
        "forecast_horizon_steps_2"]).to_csv(root / "checkpoints.csv", index=False)
    pd.DataFrame([["CAL01", "calibration", 0, 72, "C2015"]], columns=[
        "scenario_id", "split", "initial_step", "last_truth_step",
        "initial_ignition_cell"]).to_csv(root / "scenario_catalog.csv", index=False)
    pd.DataFrame([
        ["C0000", 0, 0, 1000.0, "m", 0.5, 0.2, "forest"],
        ["C0001", 100, 0, 1010.0, "m", 0.5, -999.0, "rock"],
    ], columns=["cell_id", "x_m", "y_m", "elevation", "elevation_unit",
                "fuel_density", "fuel_moisture", "land_cover"]).to_csv(
        root / "core_reference" / "terrain.csv", index=False)
    pd.DataFrame([["U1", "C0000", 90, 8, 30]], columns=[
        "unit_id", "start_cell", "speed_m_per_min", "capacity_cells", "cooldown_min"]).to_csv(
        root / "core_reference" / "resources.csv", index=False)
    pd.DataFrame([["S1", 0, 0.0, 0.0, 36.0, "km/h", 90.0, 20.0, 40.0]], columns=[
        "station_id", "hour", "x_m", "y_m", "wind_speed", "speed_unit", "wind_from_deg",
        "temp_c", "humidity_pct"]).to_csv(root / "core_reference" / "weather.csv", index=False)
    pd.DataFrame([
        [1, 0.5, 0.2, 5.0, 3.0, 100.0, 1],
        [1, 0.5, np.nan, 5.0, 3.0, 100.0, 0],
    ], columns=["scenario_id", *FEATURE_NAMES, "ignited_next_step"]).to_csv(
        root / "core_reference" / "historical_transitions.csv", index=False)


def test_dev_loader_cleaning(tmp_path):
    _write_minimal_raw(tmp_path)
    data = _dev_load_blackout(str(tmp_path))
    assert list(data.thermal.columns) == THERMAL_COLS
    assert list(data.weather.columns) == WEATHER_COLS
    assert len(data.thermal) == 2  # duplicate, -999, >1, NaN removed
    assert data.thermal["packet_id"].is_unique
    row = data.thermal.set_index("packet_id").loc["P1"]
    assert row["value"] == pytest.approx(0.5)
    assert (row["x"], row["y"]) == (31, 31)
    assert data.thermal.set_index("packet_id").loc["P2", "value"] == pytest.approx(0.4)

    assert len(data.weather) == 2
    assert data.weather["packet_id"].is_unique
    w1 = data.weather.set_index("packet_id").loc["W1"]
    assert w1["wind_speed_ms"] == pytest.approx(10.0)
    assert np.isnan(w1["wind_from_deg"])
    assert data.weather.set_index("packet_id").loc["W2", "wind_speed_ms"] == pytest.approx(5.0)

    assert len(data.transitions) == 1
    assert data.cleaning_report["transition_nan_rows_dropped"] == 1
    assert data.truth["x"].iloc[0] == 31 and data.truth["y"].iloc[0] == 31
    assert data.terrain.elevation_m.shape == (N, N)
    assert data.terrain.burnable.dtype == bool
    assert bool(data.terrain.burnable[0, 0])
    assert not bool(data.terrain.burnable[0, 1])
    assert data.catalog["ignition_xy"].iloc[0] == (31, 31)


# --------------------------------------------------------------------------- real data
@pytest.mark.skipif(not (RAW_REAL / "thermal_packets.csv").exists(), reason="raw_twist not present")
def test_real_data_integration():
    data = _dev_load_blackout(str(RAW_REAL))
    assert len(data.transitions) == 11817
    assert len(data.thermal) > 50_000
    kernel = SpreadKernel(seed=0).fit(data.transitions)
    assert kernel.metrics_["logistic"]["auc"] > 0.80
    assert kernel.metrics_["logistic"]["logloss"] < 0.40
    assert kernel.metrics_["winner"] == "logistic"

    sensor = SensorModel().fit(data)
    assert sensor.n_labeled_ > 2000
    pk = data.thermal[data.thermal["scenario_id"] == "CAL01"].head(200)
    ll = sensor.loglik(pk, now_step=30)
    assert ll.shape == (200, 3) and np.isfinite(ll).all()

    # leave-one-checkpoint-out on real CAL01: scrambling excluded truth changes nothing
    m1 = SensorModel().fit(data, exclude_cutoffs=(66,))
    scrambled = copy.deepcopy(data)
    mask = scrambled.truth["cutoff_step"] == 66
    rng = np.random.default_rng(7)
    scrambled.truth.loc[mask, "burning_now"] = rng.integers(0, 2, int(mask.sum()))
    scrambled.truth.loc[mask, "affected_now"] = rng.integers(0, 2, int(mask.sum()))
    m2 = SensorModel().fit(scrambled, exclude_cutoffs=(66,))
    assert m1.reliability_ == m2.reliability_
    for s in SENSOR_SOURCES:
        np.testing.assert_allclose(m1.probs_[s], m2.probs_[s], rtol=0, atol=0)


def test_fast_path_matches_fitted_model_on_raw_features():
    """Regression: the fast path must apply raw-feature coefficients (scaler folded in)."""
    import numpy as np
    import pandas as pd
    from fireline.model.blackout_ml import SpreadKernel
    rng = np.random.default_rng(1)
    n = 3000
    df = pd.DataFrame({"fuel_density": rng.uniform(0.05, 1, n), "moisture": rng.uniform(0.05, 0.5, n),
                       "slope_deg": rng.uniform(-30, 30, n),
                       "wind_toward_target_ms": rng.uniform(-12, 12, n),
                       "distance_m": rng.choice([100.0, 141.42], n), "scenario_id": rng.integers(0, 20, n)})
    z = -1.1 + 3 * df.fuel_density - 5 * df.moisture + 0.12 * df.wind_toward_target_ms - 0.009 * df.distance_m
    df["ignited_next_step"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-z))).astype(int)
    k = SpreadKernel().fit(df)
    cols = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]
    fast = k.p_ignite(*[df[c].to_numpy() for c in cols])
    if k.kind_ == "logistic":
        ref = k.logistic_model_.predict_proba(df[cols].to_numpy())[:, 1]
        if k.calibrator_ is None or k.calibrator_.get("kind", "identity") == "identity":
            np.testing.assert_allclose(fast, ref, atol=1e-6)
    assert 0.1 < fast.mean() < 0.5        # not collapsed to the 1e-6 floor
