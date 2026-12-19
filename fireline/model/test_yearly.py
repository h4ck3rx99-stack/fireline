"""Tests for leakage-safe cell-month ignition features and model selection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fireline.model.ignition import FEATURE_COLS
from fireline.model.yearly import (
    CandidateFit, NEW_FEATURES, OLD_FEATURES, build_yearly_month_samples,
    choose_served_model,
)
from fireline.model.ignition import spatial_folds


def _static(n: int = 16) -> pd.DataFrame:
    out = pd.DataFrame({"row": np.repeat(np.arange(n), n), "col": np.tile(np.arange(n), n),
                        "fuel_class": np.ones(n * n, dtype=np.int8)})
    for name in FEATURE_COLS:
        if name not in out:
            out[name] = np.zeros(n * n, dtype=np.float32)
    return out


def test_yearly_month_features_use_strictly_prior_years() -> None:
    static = _static()
    fires = pd.DataFrame({
        "time_utc": ["2018-06-03T00:00Z", "2019-09-10T00:00Z",
                     "2020-01-05T00:00Z", "2021-01-07T00:00Z"],
        "wide_row": [0, 0, 1, 0], "wide_col": [0, 0, 1, 0],
    })
    aux = {name: np.zeros(16 * 16, dtype=np.float32) for name in
           ("dist_to_built_m", "dist_to_cropland_m", "frac_wc10", "frac_wc30")}
    stack = build_yearly_month_samples(
        static, fires, aux=aux, start_year=2020, end_year=2021,
        min_negatives_per_month=1000, seed=4,
    ).rows
    cell0_y2020 = stack[(stack.label_year == 2020) & (stack.label_month == 1)
                        & (stack.row == 0) & (stack.col == 0)].iloc[0]
    cell1_y2020 = stack[(stack.label_year == 2020) & (stack.label_month == 1)
                        & (stack.row == 1) & (stack.col == 1)].iloc[0]
    cell1_y2021 = stack[(stack.label_year == 2021) & (stack.label_month == 1)
                        & (stack.row == 1) & (stack.col == 1)].iloc[0]
    assert cell0_y2020.prior_year_burn_freq == 1.0
    assert cell1_y2020.prior_year_burn_freq == 0.0  # 2020 target cannot enter its own history.
    assert np.isclose(cell1_y2021.prior_year_burn_freq, 1 / 3)  # 2020 is now strictly prior.
    assert cell1_y2020.label == 1 and cell1_y2021.label == 0
    assert np.isclose(cell1_y2020.month_sin, 0.0) and np.isclose(cell1_y2020.month_cos, 1.0)
    assert set(OLD_FEATURES).issubset(NEW_FEATURES)
    assert {"month_sin", "month_cos", "prior_year_burn_freq", "frac_wc10", "frac_wc30"}.issubset(NEW_FEATURES)
    assert np.isclose(stack.sample_weight.sum(), 13 * 16 * 16)


def test_all_months_of_spatial_block_stay_in_one_fold() -> None:
    static = _static()
    fires = pd.DataFrame({"time_utc": ["2018-06-03T00:00Z", "2020-01-05T00:00Z",
                                       "2021-01-07T00:00Z"],
                          "wide_row": [0, 1, 15], "wide_col": [0, 1, 15]})
    aux = {name: np.zeros(16 * 16, dtype=np.float32) for name in
           ("dist_to_built_m", "dist_to_cropland_m", "frac_wc10", "frac_wc30")}
    stack = build_yearly_month_samples(
        static, fires, aux=aux, start_year=2020, end_year=2021,
        min_negatives_per_month=1000, seed=2,
    ).rows
    folds = spatial_folds(stack, block=8, n_splits=4, seed=3)
    blocks = (stack.row.to_numpy() // 8) * 2 + (stack.col.to_numpy() // 8)
    for train_idx, test_idx in folds:
        assert not (set(blocks[train_idx]) & set(blocks[test_idx]))


def test_strict_decision_requires_both_new_feature_metrics() -> None:
    def fit(model_type: str, auc: float, ap: float) -> CandidateFit:
        return CandidateFit({"roc_auc": auc, "pr_auc": ap}, (), model_type, None, None, {})

    assert choose_served_model({
        "new_lightgbm": fit("lightgbm", 0.80, 0.10),
        "new_logistic": fit("logistic", 0.79, 0.10),
    }).model_type == "logistic"
    assert choose_served_model({
        "new_lightgbm": fit("lightgbm", 0.80, 0.11),
        "new_logistic": fit("logistic", 0.79, 0.10),
    }).model_type == "lightgbm"


if __name__ == "__main__":  # smoke run (<20 s)
    test_yearly_month_features_use_strictly_prior_years()
    test_strict_decision_requires_both_new_feature_metrics()
    print("yearly feature smoke ok")
