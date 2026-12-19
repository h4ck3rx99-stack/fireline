"""Pytest suite for fireline.model. Runs on fireline.testworld; also passes with real data."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fireline.contracts import FEATURE_COLUMNS, CellState, RiskMaps
from fireline.model.bundle import load_bundle
from fireline.model.ignition import FEATURE_COLS, train_ignition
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

    fires, _ = load_fires(0)
    assert list(fires.columns) == list(FIRE_COLUMNS)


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


def test_spatial_folds_are_blocks() -> None:
    from fireline.model.ignition import spatial_folds

    fb = load_training_features(0)
    folds = spatial_folds(fb.df, fb.block_size, 4, 0)
    assert len(folds) >= 2
    for tr, te in folds:
        assert len(np.intersect1d(tr, te)) == 0


def test_ignition_model() -> None:
    fb = load_training_features(0)
    small = fb.df.sample(n=min(2000, len(fb.df)), random_state=0).reset_index(drop=True)
    b = train_ignition(small, seed=0, block=fb.block_size, n_splits=3)
    p = b.predict_proba(small)
    assert p.shape == (len(small),)
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
    for k in ("roc_auc", "pr_auc", "brier", "oof_cells"):
        assert k in b.metrics
    assert b.neg_ratio_log["negatives"] > b.neg_ratio_log["positives"]
    assert len(b.calibration_curve) > 0


def test_temporal_model() -> None:
    b = train_temporal(load_daily(0), seed=0, n_splits=3)
    for k in ("roc_auc", "pr_auc", "brier", "oof_days"):
        assert k in b.metrics
    w = make_weather(18, seed=0)
    d = b.danger_from_weather(w)
    assert 0.0 <= d <= 1.0
    assert 0.25 <= b.scale_factor(d) <= 2.5
    assert abs(b.scale_factor(b.base_rate) - 1.0) < 1e-6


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
    m = train(seed=0, out_dir=art, report_dir=rep, max_cells=2500)
    assert Path(m["artifact"]).exists()
    b = load_bundle(art)
    assert b is not None and b.ignition.metrics["oof_cells"] > 0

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
