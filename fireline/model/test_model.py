"""Pytest suite for fireline.model. Runs on fireline.testworld; also passes with real data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline.contracts import FEATURE_COLUMNS, CellState, RiskMaps
from fireline.model.bundle import load_bundle
from fireline.model.ignition import BASELINE_FEATURES, FEATURE_COLS, train_baseline, train_ignition
from fireline.model.loader import (
    DAILY_COLUMNS, feature_frame_from_grid, load_daily, load_fires, load_training_features,
)
from fireline.model.report import top_zones, vulnerability, write_report
from fireline.model.spread import fallback_run, monte_carlo_burn_prob
from fireline.model.temporal import DAILY_FEATURES, train_temporal
from fireline.testworld import make_grid, make_weather


def test_loader_contracts() -> None:
    fb = load_training_features(0)
    assert set(FEATURE_COLUMNS).issubset(fb.df.columns)
    assert "label" in fb.df.columns
    assert set(np.unique(fb.df["label"])).issubset({0, 1})
    assert fb.block_size in (16, 80)

    fires, _ = load_fires(0)
    assert len(fires) > 0


def test_loader_fires_columns() -> None:
    from fireline.contracts import FIRE_COLUMNS

    fires, source = load_fires(0)
    assert set(FIRE_COLUMNS).issubset(fires.columns)
    # Real processed fires carry the wide raster indices used for training labels.
    if source.startswith("processed"):
        assert {"wide_row", "wide_col"}.issubset(fires.columns)


def test_buffered_wide_label() -> None:
    from fireline.model.loader import _labels_from_wide_fires

    grid_df = pd.DataFrame({"row": np.repeat(np.arange(20), 20),
                            "col": np.tile(np.arange(20), 20)})
    fires = pd.DataFrame({"wide_row": [2], "wide_col": [2]})
    lab = _labels_from_wide_fires(grid_df, fires, buffer_cells=4)
    assert int(lab.iloc[2 * 20 + 2]) == 1
    assert int(lab.iloc[15 * 20 + 15]) == 0
    assert 0 < int(lab.sum()) < len(lab)


def test_label_variants_prevalence() -> None:
    cell = load_training_features(0, "cell")
    dilated = load_training_features(0, "3x3")
    assert cell.label_mode == "cell" and dilated.label_mode == "3x3"
    assert 0 < int(cell.df["label"].sum()) < int(dilated.df["label"].sum())
    if cell.source.startswith("wide"):
        assert float(cell.df["label"].mean()) < 0.02  # detection-centre label is sparse


def test_daily_table() -> None:
    daily = load_daily(0)
    assert set(DAILY_COLUMNS).issubset(daily.columns)
    assert daily["date"].is_monotonic_increasing
    assert set(np.unique(daily["fire_day"])).issubset({0, 1})
    assert daily["vpd_kpa"].min() >= 0


def test_feature_frame_from_grid() -> None:
    grid = make_grid(0)
    df = feature_frame_from_grid(grid)
    assert set(FEATURE_COLUMNS).issubset(df.columns)
    assert len(df) == grid.shape[0] * grid.shape[1]
    assert np.isfinite(df[list(FEATURE_COLS)].to_numpy()).all()


@pytest.mark.skipif(not (
    Path("data/processed/grid.npz").is_file()
    and Path("data/processed/fires.csv").is_file()
    and Path("data/raw/wide/wide_terrain.npz").is_file()
), reason="real processed grid/fires or wide terrain raster not present")
def test_real_grid_predict_has_spatial_signal_and_matches_wide_raster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even base-feature bundles must use wide-raster-aligned inference features."""
    from fireline.model import inference
    from fireline.model.apply import load_real_grid
    from fireline.model.bundle import ModelBundle
    from fireline.model.ignition import IgnitionBundle
    from fireline.model.loader import load_fires
    from fireline.model.yearly import (
        _fit_lgb, _load_wide_aux, add_grid_yearly_features,
        load_yearly_month_samples,
    )

    # The autouse fixture forces testworld for normal unit tests; this one needs
    # the real local raster and processed detections.
    monkeypatch.delenv("FIRELINE_MODEL_DATA", raising=False)
    _load_wide_aux.cache_clear()
    grid = load_real_grid()
    from fireline.model.loader import load_training_features

    load_training_features.cache_clear()
    fb, yearly = load_yearly_month_samples(seed=0)
    fires = fb.fires if fb.fires is not None else load_fires(0)[0]
    wide = _load_wide_aux()
    assert wide is not None

    # Fit the actual LightGBM feature schema on local weighted cell-month rows;
    # this keeps the integration test independent of ignored model artifacts.
    y = yearly.rows["label"].to_numpy(np.int8)
    weights = yearly.rows["sample_weight"].to_numpy(np.float64)
    feature_cols = ("dist_to_water_m",)
    x = yearly.rows[list(feature_cols)].to_numpy(np.float32)
    booster = _fit_lgb(x, y, weights / weights.mean(), feature_cols, seed=0)
    ignition = IgnitionBundle(
        booster=booster, feature_cols=feature_cols, model_type="lightgbm")

    timestamp = None  # production's no-timestamp path uses April after latest FIRMS year
    features = add_grid_yearly_features(
        feature_frame_from_grid(grid), grid, timestamp_utc=timestamp, fires=fires)
    std_by_column = features.std(numeric_only=True)
    print("real-grid inference feature std:", std_by_column.to_dict())
    assert std_by_column["dist_to_water_m"] > 0, std_by_column.to_dict()
    assert std_by_column["frac_wc10"] > 0, std_by_column.to_dict()

    class NeutralTemporal:
        @staticmethod
        def danger_from_weather(weather, timestamp_utc=None) -> float:
            return 0.5

        @staticmethod
        def scale_factor(danger: float) -> float:
            return 1.0

    bundle = ModelBundle(ignition=ignition, temporal=NeutralTemporal())  # type: ignore[arg-type]
    monkeypatch.setattr(inference, "load_model", lambda path: bundle)
    monkeypatch.setattr(
        inference, "monte_carlo_burn_prob",
        lambda g, weather, ignition_prob, **kwargs: (
            {6: np.zeros(g.shape), 18: np.zeros(g.shape), 36: np.zeros(g.shape)},
            {"n_seeds": 1},
        ),
    )
    risk = inference.predict(grid, make_weather(6, seed=0), seed=0, n_seeds=1)

    coords = np.column_stack((grid.lat.ravel(), grid.lon.ravel())).astype(np.float64)
    wide_idx = wide["latlon_tree"].query(coords, k=1, return_distance=False)[:, 0]
    assert len(np.unique(wide_idx)) > 0.95 * len(wide_idx)
    wide_frame = pd.DataFrame({
        "dist_to_water_m": np.asarray(wide["dist_to_water_m"])[wide_idx],
    })
    wide_output = ignition.predict_proba(wide_frame)
    mask = grid.burnable.ravel()
    predicted = risk.ignition_prob.ravel()[mask]
    reference = wide_output[mask]
    correlation = float(np.corrcoef(predicted, reference)[0, 1])
    print(f"real-grid ignition std={predicted.std():.8g}; wide-raster r={correlation:.6f}")
    assert float(predicted.std()) > 0, std_by_column.to_dict()
    assert correlation > 0.99, f"grid/wide prediction correlation={correlation:.4f}"


def test_spatial_folds_are_blocks() -> None:
    from fireline.model.ignition import spatial_folds

    fb = load_training_features(0)
    folds = spatial_folds(fb.df, fb.block_size, 4, 0)
    assert len(folds) >= 2
    for tr, te in folds:
        assert len(np.intersect1d(tr, te)) == 0


def test_ignition_model() -> None:
    fb = load_training_features(0)
    small = fb.df.sample(n=min(5000, len(fb.df)), random_state=0).reset_index(drop=True)
    b = train_ignition(small, seed=0, block=fb.block_size, n_splits=3)
    p = b.predict_proba(small)
    assert p.shape == (len(small),)
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    for k in ("roc_auc", "pr_auc", "brier", "oof_cells"):
        assert k in b.metrics
    assert b.neg_ratio_log["negatives"] > b.neg_ratio_log["positives"]
    assert len(b.calibration_curve) > 0


def test_logistic_baseline_features_and_spatial_metrics() -> None:
    assert set(BASELINE_FEATURES) == {
        "fuel_density", "slope_deg", "elevation_m", "dist_to_water_m",
    }
    fb = load_training_features(0)
    small = fb.df.sample(n=min(2500, len(fb.df)), random_state=0).reset_index(drop=True)
    metrics = train_baseline(small, seed=0, block=fb.block_size, n_splits=3)
    assert np.isfinite(metrics["roc_auc"]) and 0 <= metrics["roc_auc"] <= 1
    assert np.isfinite(metrics["pr_auc"]) and 0 <= metrics["pr_auc"] <= 1
    assert np.isfinite(metrics["brier"]) and 0 <= metrics["brier"] <= 1
    assert 0 < metrics["prevalence"] < 1


def test_temporal_model() -> None:
    b = train_temporal(load_daily(0), seed=0, n_splits=3)
    for k in ("roc_auc", "pr_auc", "brier", "oof_days"):
        assert k in b.metrics
    w = make_weather(18, seed=0)
    d = b.danger_from_weather(w)
    assert 0.0 <= d <= 1.0
    assert 0.2 <= b.scale_factor(d) <= 5.0
    assert abs(b.scale_factor(b.mean_daily_danger) - 1.0) < 1e-6
    # log-odds scaling stays a probability for extreme factors
    p = np.full(10, 0.4, dtype=np.float32)
    eps = 1e-4
    logit = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))
    for fac in (0.2, 1.0, 5.0):
        scaled = 1 / (1 + np.exp(-(logit + np.log(fac))))
        assert np.isfinite(scaled).all() and (scaled > 0).all() and (scaled < 1).all()


def test_relative_danger_scaling_preserves_rare_cell_differences() -> None:
    from fireline.model.bundle import _scale_probabilities_by_factor

    p = np.array([2e-6, 4e-6, 8e-6], dtype=np.float32)
    scaled = _scale_probabilities_by_factor(p, 1.287)
    expected = p * 1.287 / (1.0 - p + p * 1.287)
    assert np.allclose(scaled, expected, rtol=1e-6, atol=0.0)
    assert scaled.std() > 0 and scaled[-1] < 1e-4


def test_fallback_sim_contract() -> None:
    grid = make_grid(0)
    grid.ignition_prob[:] = 0.0
    grid.ignition_prob[32, 32] = 1.0
    grid.state[32, 32] = CellState.BURNING
    grid.burn_steps_left[32, 32] = 3
    states = fallback_run(grid, make_weather(4, 0), 4, seed=0)
    assert len(states) == 5
    for s in states:
        assert s.shape == grid.shape
        assert np.isin(s, list(CellState)).all()


def test_monte_carlo_maps() -> None:
    grid = make_grid(0)
    maps, meta = monte_carlo_burn_prob(
        grid, make_weather(36, 0), grid.ignition_prob, seed=0, n_seeds=3,
    )
    assert set(maps) == {6, 18, 36}
    for k, v in maps.items():
        assert v.shape == grid.shape and v.dtype == np.float32
        assert v.min() >= 0 and v.max() <= 1
    assert meta["n_seeds"] == 3


def test_vulnerability_and_zones() -> None:
    grid = make_grid(0)
    p = np.zeros(grid.shape, dtype=np.float32)
    p[10, 10] = 1.0
    p[11, 10] = 0.9
    p[40, 40] = 0.8
    v = vulnerability(p, grid.value)
    assert v.min() >= 0 and v.max() <= 1
    zones = top_zones(v, grid, k=3, radius=3)
    assert len(zones) <= 3
    assert all(max(abs(z["col"] - q["col"]), abs(z["row"] - q["row"])) > 3
               for i, z in enumerate(zones) for q in zones[i + 1:])


def test_bundle_roundtrip_and_predict(tmp_path: Path) -> None:
    from fireline.model.inference import clear_model_cache, load_model, predict
    from fireline.model.train import train

    art, rep = tmp_path / "art", tmp_path / "rep"
    m = train(seed=0, out_dir=art, report_dir=rep, max_cells=5000)
    assert Path(m["artifact"]).exists()
    b = load_bundle(art)
    assert b is not None and b.ignition.metrics["oof_rows"] > 0
    assert b.ignition.model_type in {"lightgbm", "logistic"}
    assert b.ignition.calibrator is not None

    clear_model_cache()
    assert load_model(art) is not None
    clear_model_cache()
    grid = make_grid(0)
    risk = predict(grid, make_weather(36, 0), seed=0, model_path=art, n_seeds=3)
    assert isinstance(risk, RiskMaps)
    for a in (risk.ignition_prob, risk.burn_prob_1h, risk.burn_prob_3h,
              risk.burn_prob_6h, risk.vulnerability):
        assert a.shape == (64, 64) and a.dtype == np.float32
        assert np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1
    assert len(risk.top_zones) <= 5
    grid.validate()

def test_predict_without_artifact(tmp_path: Path) -> None:
    from fireline.model.inference import predict

    risk = predict(make_grid(0), make_weather(6, 0), seed=0,
                   model_path=tmp_path / "none", n_seeds=2)
    assert isinstance(risk, RiskMaps)
    assert np.allclose(risk.ignition_prob, make_grid(0).ignition_prob)


def test_report_writes(tmp_path: Path) -> None:
    paths = write_report(
        {"roc_auc": 0.8, "pr_auc": 0.5}, {"roc_auc": 0.7, "pr_auc": 0.4},
        {"gain": [3.0, 2.0, 1.0], "split": [30, 20, 10]}, list(FEATURE_COLS[:3]),
        {"gain": [1.0, 0.5], "split": [10, 5]}, list(DAILY_FEATURES[:2]),
        {"source": "pytest"}, out_dir=tmp_path / "report",
    )
    for p in paths.values():
        assert Path(p).exists() and Path(p).stat().st_size > 0


def test_daily_builder_on_small_weather(tmp_path: Path) -> None:
    from fireline.model.loader import build_daily_table_from_weather

    t = pd.to_datetime(["2018-01-01T00:00Z", "2018-01-01T00:10Z",
                        "2018-01-02T00:00Z", "2018-01-02T00:10Z"])
    csv = tmp_path / "weather.csv"
    pd.DataFrame({
        "time_utc": t.astype(str),
        "wind_speed_ms": [3.0, 5.0, 4.0, 6.0],
        "temp_c": [20.0, 22.0, 21.0, 23.0],
        "rh_pct": [50.0, 40.0, 55.0, 45.0],
        "soil_moisture": [0.3, 0.31, 0.25, 0.24],
        "vpd_kpa": [1.0, 1.2, 0.9, 1.1],
        "wind_dir_deg": [350.0, 10.0, 90.0, 90.0],
        "rain_mm": [0.0, 0.3, 0.0, 0.0],
    }).to_csv(csv, index=False)
    fires = pd.DataFrame({"time_utc": ["2018-01-02T06:00Z"]})
    d = build_daily_table_from_weather(csv, fires)
    assert len(d) == 2
    assert set(DAILY_COLUMNS).issubset(d.columns)
    assert int(d["fire_day"].iloc[0]) == 0 and int(d["fire_day"].iloc[1]) == 1
    assert d["rain_mm"].iloc[0] > 0 and d["days_since_rain"].iloc[1] == 1
    assert 0 <= float(d["wind_dir_deg"].iloc[0]) < 360


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
