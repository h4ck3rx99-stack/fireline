"""Temporal fire-danger model: daily FIRMS occurrence from daily weather.

Validation is time-blocked (train on earlier days, test on the next contiguous
block); rows are never shuffled. Its output is a 0..1 danger score used to scale
ignition_prob for the scenario date/weather.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from fireline.contracts import Weather
from fireline.model.loader import (
    DAILY_DATE, DAILY_FEATURES, DAILY_TARGET, _vpd,
)


@dataclass
class TemporalBundle:
    booster: lgb.Booster
    base_rate: float
    mean_daily_danger: float      # climatology: mean predicted daily danger over training years
    median_soil: float
    median_days_since_rain: float
    metrics: dict[str, float] = field(default_factory=dict)
    folds: list[dict[str, Any]] = field(default_factory=list)
    importance: dict[str, list[float]] = field(default_factory=dict)

    def danger(self, row: dict[str, float]) -> float:
        x = np.array([[float(row.get(c, 0.0)) for c in DAILY_FEATURES]], dtype=np.float32)
        return float(np.clip(self.booster.predict(x)[0], 0.0, 1.0))

    def danger_from_weather(self, weather: Sequence[Weather], timestamp_utc: str | None = None) -> float:
        """Aggregate a scenario WeatherSeries into one daily row, then predict danger."""
        if len(weather) == 0:
            return float(np.clip(self.base_rate, 0, 1))
        temp = np.array([float(w.temp_c) for w in weather])
        rh = np.array([float(w.rh_pct) for w in weather])
        ws = np.array([float(w.wind_speed_ms) for w in weather])
        rain = np.array([float(w.rain_mm) for w in weather])
        wd = np.array([float(w.wind_dir_deg) for w in weather])
        to = timestamp_utc or weather[0].timestamp_utc
        if to:
            doy = pd.Timestamp(to).day_of_year
        else:
            doy = 105  # mid-April, Ooty fire season, when no timestamp is given
        row = {
            "temp_c": float(temp.mean()), "rh_pct": float(rh.mean()),
            "vpd_kpa": float(_vpd(temp.mean(), rh.mean())),
            "wind_speed_ms": float(ws.mean()),
            "wind_dir_deg": float(np.degrees(np.arctan2(np.sin(np.radians(wd)).mean(),
                                                         np.cos(np.radians(wd)).mean())) % 360),
            "rain_mm": float(rain.sum()),
            "soil_moisture": float(np.clip(self.median_soil + 0.01 * rain.sum(), 0, 1)),
            "days_since_rain": 0.0 if rain.sum() > 0.5 else float(self.median_days_since_rain + 1),
            "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
            "doy_cos": float(np.cos(2 * np.pi * doy / 365.25)),
        }
        return self.danger(row)

    def scale_factor(self, danger: float) -> float:
        """Danger relative to daily climatology, clipped to [0.2, 5].

        Applied in LOG-ODDS space by the caller (`logit(p) + log(factor)`), so a
        factor of 1.0 is a no-op and high-danger days do not saturate p to ~1.
        """
        return float(np.clip(danger / max(self.mean_daily_danger, 1e-3), 0.2, 5.0))


def time_folds(n: int, n_splits: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding, contiguous blocks: no shuffling, train always earlier than test."""
    if n < 60:
        return []
    start = int(0.3 * n)
    bounds = np.linspace(start, n, n_splits + 1).astype(int)
    out = []
    for i in range(n_splits):
        tr, te = np.arange(0, bounds[i]), np.arange(bounds[i], bounds[i + 1])
        if len(tr) and len(te):
            out.append((tr, te))
    return out


def _fit(X: np.ndarray, y: np.ndarray, seed: int) -> lgb.Booster:
    dset = lgb.Dataset(X, label=y, feature_name=list(DAILY_FEATURES), free_raw_data=False)
    params = dict(
        objective="binary", metric="auc", learning_rate=0.05, num_leaves=15,
        min_data_in_leaf=25, feature_fraction=0.9, bagging_fraction=0.9,
        bagging_freq=1, lambda_l2=2.0, verbosity=-1, num_threads=1,
        seed=int(seed), deterministic=True, force_col_wise=True,
    )
    return lgb.train(params, dset, num_boost_round=150)


def train_temporal(df: pd.DataFrame, *, seed: int = 0, n_splits: int = 3) -> TemporalBundle:
    ordered = df.sort_values(DAILY_DATE).reset_index(drop=True)
    y = ordered[DAILY_TARGET].to_numpy(dtype=np.int8)
    X = ordered[list(DAILY_FEATURES)].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    X = np.nan_to_num(X, nan=-999.0, posinf=-999.0, neginf=-999.0)

    oof = np.full(len(y), np.nan)
    folds_log = []
    for k, (tr, te) in enumerate(time_folds(len(y), n_splits)):
        if len(np.unique(y[tr])) < 2:
            continue
        booster = _fit(X[tr], y[tr], seed + k)
        oof[te] = booster.predict(X[te])
        folds_log.append({"fold": k, "train_end": str(ordered[DAILY_DATE].iloc[tr[-1]].date()),
                          "test_start": str(ordered[DAILY_DATE].iloc[te[0]].date()),
                          "test_end": str(ordered[DAILY_DATE].iloc[te[-1]].date()),
                          "train_pos": int(y[tr].sum()), "test_pos": int(y[te].sum())})

    valid = np.isfinite(oof)
    metrics = {
        "roc_auc": _auc(y[valid], oof[valid]),
        "pr_auc": _ap(y[valid], oof[valid]),
        "brier": float(brier_score_loss(y[valid], np.clip(oof[valid], 0, 1))) if valid.sum() else float("nan"),
        "oof_days": int(valid.sum()),
        "fire_day_rate": float(y.mean()),
    }
    full = _fit(X, y, seed)
    importance = {
        "gain": [float(v) for v in full.feature_importance("gain")],
        "split": [float(v) for v in full.feature_importance("split")],
    }
    mean_danger = float(np.clip(full.predict(X), 0.0, 1.0).mean())
    return TemporalBundle(
        booster=full, base_rate=float(y.mean()), mean_daily_danger=mean_danger,
        median_soil=float(np.median(ordered["soil_moisture"])),
        median_days_since_rain=float(np.median(ordered["days_since_rain"])),
        metrics=metrics, folds=folds_log, importance=importance,
    )


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def _ap(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


if __name__ == "__main__":  # smoke run (<20 s)
    from fireline.model.loader import load_daily

    b = train_temporal(load_daily(0), seed=0)
    print(f"temporal ok: auc={b.metrics['roc_auc']:.3f} pr={b.metrics['pr_auc']:.3f} "
          f"brier={b.metrics['brier']:.3f} base_rate={b.base_rate:.3f} folds={len(b.folds)}")
