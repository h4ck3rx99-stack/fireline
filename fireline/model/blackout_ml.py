"""THE BLACKOUT — ML components: ``SpreadKernel``, ``SensorModel``, ``Calibrator``.

All three classes implement the Protocols in :mod:`fireline.blackout.contract`:

* ``SpreadKernel`` fits the per-neighbour ignition probability on
  ``historical_transitions`` (logistic vs LightGBM, grouped CV by scenario),
  calibrates it (identity / Platt / isotonic, cross-fitted) and exposes a fast
  vectorised ``p_ignite``.
* ``SensorModel`` learns per-source likelihoods ``P(reading | cell state)``
  from CAL01 calibration truth only, with age decay, per-source reliability and
  conflict down-weighting.  ``fit(..., exclude_cutoffs=...)`` never reads truth
  at excluded checkpoints.
* ``Calibrator`` calibrates per-target probability maps (isotonic or Platt,
  clipped to ``[1e-4, 1 - 1e-4]``).

The CLI ``python -m fireline.model.blackout_ml --raw <dir>`` fits the spread
kernel and the sensor model, prints the reports and writes parameters to
``runs/blackout_models/``.  The private ``_dev_load_blackout`` loader is a
temporary stand-in until ``fireline.data.blackout.load_blackout`` lands on
main; the CLI prefers the real loader as soon as it is importable.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fireline.blackout.contract import (
    BURNING,
    BURNT,
    N,
    TARGETS,
    THERMAL_COLS,
    UNBURNT,
    WEATHER_COLS,
    BlackoutData,
    Resource,
    Terrain,
    cell_xy,
)

__all__ = [
    "SpreadKernel",
    "SensorModel",
    "Calibrator",
    "FEATURE_NAMES",
    "SENSOR_SOURCES",
    "sensor_loo_report",
    "conflict_report",
    "quality_hint_report",
]

FEATURE_NAMES = [
    "fuel_density",
    "moisture",
    "slope_deg",
    "wind_toward_target_ms",
    "distance_m",
]
SENSOR_SOURCES = ("DRONE_A", "DRONE_B", "SAT_A", "GROUND_A")
LOG_THIRD = float(np.log(1.0 / 3.0))


# --------------------------------------------------------------------------- helpers
def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=float), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank AUC (ties averaged); NaN when only one class is present."""
    y = np.asarray(y).astype(bool).ravel()
    if y.size == 0 or y.all() or (~y).all():
        return float("nan")
    return float(roc_auc_score(y, np.asarray(p, dtype=float).ravel()))


def _binary_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float).ravel()
    p = np.clip(np.asarray(p, dtype=float).ravel(), 1e-6, 1.0 - 1e-6)
    return {
        "auc": _auc(y, p),
        "logloss": float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))),
        "brier": float(np.mean((p - y) ** 2)),
    }


def _reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict[str, float]]:
    y = np.asarray(y, dtype=float).ravel()
    p = np.clip(np.asarray(p, dtype=float).ravel(), 0.0, 1.0)
    if len(p) == 0:
        return []
    edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            rows.append({
                "bin": int(b),
                "n": int(m.sum()),
                "pred_mean": float(p[m].mean()),
                "obs_rate": float(y[m].mean()),
            })
    return rows


def _softmax_rows(ll: np.ndarray) -> np.ndarray:
    ll = np.asarray(ll, dtype=float)
    z = ll - ll.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _poly2_features(X: np.ndarray) -> np.ndarray:
    """Degree-2 expansion of the five spread features (5 raw + 5 squares + 10 products)."""
    f, m, s, w, d = (X[:, i] for i in range(5))
    return np.column_stack([
        f, m, s, w, d,
        f * f, m * m, s * s, w * w, d * d,
        f * m, f * s, f * w, f * d,
        m * s, m * w, m * d,
        s * w, s * d,
        w * d,
    ])


# --------------------------------------------------------------------------- calibration helpers
def _fit_calibration_one(name: str, p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    y = np.asarray(y, dtype=int)
    if name == "platt":
        lr = LogisticRegression(C=1e4, max_iter=1000, solver="lbfgs")
        lr.fit(_logit(p)[:, None], y)
        return {"kind": "platt", "a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}
    if name == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p, y)
        xs = getattr(iso, "X_thresholds_", None)
        ys = getattr(iso, "y_thresholds_", None)
        if xs is None or ys is None:  # very old sklearn fallback
            return {"kind": "isotonic_obj", "obj": iso}
        return {"kind": "isotonic", "x": np.asarray(xs, dtype=float), "y": np.asarray(ys, dtype=float)}
    return {"kind": "identity"}


def _apply_calibration_one(model: dict[str, Any], p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    kind = model.get("kind", "identity")
    if kind == "platt":
        return _sigmoid(model["a"] * _logit(p) + model["b"])
    if kind == "isotonic":
        return np.interp(p, model["x"], model["y"])
    if kind == "isotonic_obj":
        return np.asarray(model["obj"].predict(p.ravel()), dtype=float).reshape(p.shape)
    if kind == "constant":
        return np.full(p.shape, float(model["value"]), dtype=float)
    return p


def _logloss(y: np.ndarray, p: np.ndarray, eps: float = 1e-6) -> float:
    y = np.asarray(y, dtype=float).ravel()
    p = np.clip(np.asarray(p, dtype=float).ravel(), eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


# =========================================================================== SpreadKernel
class SpreadKernel:
    """Calibrated P(neighbour ignites next step | one burning source).

    Fit on ``historical_transitions`` (columns :data:`FEATURE_NAMES` plus
    ``ignited_next_step`` and ``scenario_id``).  Logistic regression and
    LightGBM are compared with the same GroupKFold splits (grouped by
    ``scenario_id``) and the lower out-of-fold log loss wins.  The winning model
    is calibrated with a cross-fitted identity / Platt / isotonic calibrator
    (lowest out-of-fold log loss) and ``p_ignite`` always uses a vectorised
    fast path: the logistic coefficients directly, or a logistic distillation
    of the GBM when LightGBM wins.
    """

    def __init__(self, seed: int = 0, force: str | None = None, n_splits: int = 5):
        if force not in (None, "logistic", "lightgbm"):
            raise ValueError("force must be None, 'logistic' or 'lightgbm'")
        self.seed = int(seed)
        self.force = force
        self.n_splits = int(n_splits)
        self._fitted = False

    # ------------------------------------------------------------------ fit
    def fit(self, transitions: pd.DataFrame) -> "SpreadKernel":
        df = transitions.copy()
        needed = FEATURE_NAMES + ["ignited_next_step"]
        for col in needed:
            if col not in df.columns:
                raise KeyError(f"transitions is missing column {col!r}")
        df = df.replace([np.inf, -np.inf], np.nan)
        before = len(df)
        df = df.dropna(subset=needed).reset_index(drop=True)
        self.n_dropped_rows_ = int(before - len(df))
        if len(df) < 20 or df["ignited_next_step"].nunique() < 2:
            raise ValueError("transitions needs at least 20 rows and both classes")

        X = df[FEATURE_NAMES].to_numpy(dtype=float)
        y = (df["ignited_next_step"].to_numpy(dtype=float) > 0.5).astype(int)
        groups = (
            df["scenario_id"].to_numpy()
            if "scenario_id" in df.columns
            else np.zeros(len(df), dtype=int)
        )
        self.n_train_ = int(len(df))
        self.base_rate_ = float(y.mean())
        self.n_groups_ = int(pd.unique(groups).size)

        folds = self._make_folds(X, y, groups)
        self.n_folds_ = len(folds)

        # ---- candidate 1: logistic regression (standardised)
        oof_log = self._oof_logistic(X, y, folds)
        self.logistic_model_ = self._fit_logistic(X, y)
        log_metrics = _binary_metrics(y, oof_log)

        # ---- candidate 2: LightGBM
        oof_gbm = None
        gbm_metrics: dict[str, float] | None = None
        self.gbm_model_ = None
        try:
            oof_gbm = self._oof_gbm(X, y, folds)
            self.gbm_model_ = self._fit_gbm(X, y)
            gbm_metrics = _binary_metrics(y, oof_gbm)
        except Exception as exc:  # pragma: no cover - lightgbm is installed
            self.gbm_error_ = repr(exc)

        # ---- choose by out-of-fold log loss
        if self.force == "logistic" or gbm_metrics is None:
            winner = "logistic"
        elif self.force == "lightgbm":
            winner = "lightgbm"
        else:
            winner = "logistic" if log_metrics["logloss"] <= gbm_metrics["logloss"] else "lightgbm"
        self.kind_ = winner
        oof_winner = oof_log if winner == "logistic" else oof_gbm

        # ---- fast path parameters
        self._poly_ = False
        if winner == "logistic":
            # The pipeline is StandardScaler -> LogisticRegression: fold the scaler into the
            # raw-feature coefficients (the fast path is applied to unscaled inputs).
            scaler, lr = self.logistic_model_[0], self.logistic_model_[-1]
            self._coef_ = np.asarray(lr.coef_[0] / scaler.scale_, dtype=float)
            self._intercept_ = float(lr.intercept_[0]
                                     - np.sum(lr.coef_[0] * scaler.mean_ / scaler.scale_))
            self.fast_path_ = "logistic"
        else:
            dist = self._distill_logistic(X, oof_gbm)
            self._coef_ = dist[0]
            self._intercept_ = dist[1]
            self._poly_ = True
            self.fast_path_ = "distilled_logistic_poly2"
            agree = _sigmoid(_poly2_features(X) @ self._coef_ + self._intercept_)
            self.distill_metrics_ = {
                "logloss_vs_gbm_oof": _logloss(oof_gbm, agree),
                "mean_abs_diff": float(np.mean(np.abs(agree - oof_gbm))),
                "pearson_r": float(np.corrcoef(agree, oof_gbm)[0, 1]),
            }

        # ---- calibrate the winner (cross-fitted selection)
        calib_scores: dict[str, float] = {}
        crossfit_preds: dict[str, np.ndarray] = {}
        skf = StratifiedKFold(
            n_splits=min(5, int(np.bincount(y).min())),
            shuffle=True,
            random_state=self.seed,
        )
        for name in ("identity", "platt", "isotonic"):
            cal = np.empty(len(y), dtype=float)
            for tr_idx, te_idx in skf.split(oof_winner, y):
                model = _fit_calibration_one(name, oof_winner[tr_idx], y[tr_idx])
                cal[te_idx] = _apply_calibration_one(model, oof_winner[te_idx])
            cal = np.clip(cal, 1e-6, 1.0 - 1e-6)
            crossfit_preds[name] = cal
            calib_scores[name] = _logloss(y, cal)
        # deterministic tie-break: identity, platt, isotonic
        chosen_cal = min(("identity", "platt", "isotonic"), key=lambda k: (calib_scores[k], ("identity", "platt", "isotonic").index(k)))
        self.calibrator_kind_ = chosen_cal
        self.calibrator_ = _fit_calibration_one(chosen_cal, oof_winner, y)
        if chosen_cal == "platt":
            # Platt on the logit is an affine map of the logit: fold it in.
            self._coef_ = self._coef_ * self.calibrator_["a"]
            self._intercept_ = self.calibrator_["b"] + self._intercept_ * self.calibrator_["a"]
            self.calibrator_ = {"kind": "identity"}
        self.iso_ = self.calibrator_ if chosen_cal == "isotonic" else None

        calib_metrics = {k: _binary_metrics(y, v) for k, v in crossfit_preds.items()}
        chosen_oof = np.clip(crossfit_preds[chosen_cal], 1e-6, 1.0 - 1e-6)

        coef_raw = None
        if winner == "logistic":
            coef_raw = {
                name: float(c)
                for name, c in zip(FEATURE_NAMES, self.logistic_model_[-1].coef_[0] / self.logistic_model_[0].scale_)
            }
            coef_raw["_intercept"] = float(
                self.logistic_model_[-1].intercept_[0]
                - np.sum(self.logistic_model_[-1].coef_[0] * self.logistic_model_[0].mean_ / self.logistic_model_[0].scale_)
            )
        self.metrics_ = {
            "n": int(len(y)),
            "positives": int(y.sum()),
            "base_rate": self.base_rate_,
            "n_groups": self.n_groups_,
            "n_folds": self.n_folds_,
            "n_dropped_rows": self.n_dropped_rows_,
            "logistic": log_metrics,
            "lightgbm": gbm_metrics,
            "winner": winner,
            "fast_path": self.fast_path_,
            "calibration_cv": calib_scores,
            "calibration": calib_metrics,
            "calibrator_chosen": chosen_cal,
            "chosen_oof": _binary_metrics(y, chosen_oof),
            "reliability": _reliability_table(y, chosen_oof),
            "raw_logistic_coefficients": coef_raw,
        }
        if winner == "lightgbm" and hasattr(self, "distill_metrics_"):
            self.metrics_["distillation"] = self.distill_metrics_
        self._fitted = True
        return self

    # ------------------------------------------------------------------ internals
    def _make_folds(self, X, y, groups):
        n_groups = pd.unique(groups).size
        n_splits = max(2, min(self.n_splits, n_groups))
        if n_groups >= 2:
            return list(GroupKFold(n_splits=n_splits).split(X, y, groups))
        skf = StratifiedKFold(n_splits=min(self.n_splits, int(np.bincount(y).min())), shuffle=True, random_state=self.seed)
        return list(skf.split(X, y))

    def _fit_logistic(self, X, y):
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs"),
        )
        pipe.fit(X, y)
        return pipe

    def _oof_logistic(self, X, y, folds):
        oof = np.zeros(len(y), dtype=float)
        for tr, te in folds:
            pipe = self._fit_logistic(X[tr], y[tr])
            oof[te] = pipe.predict_proba(X[te])[:, 1]
        return oof

    @staticmethod
    def _gbm_params(seed: int) -> dict[str, Any]:
        return {
            "n_estimators": 400,
            "learning_rate": 0.03,
            "num_leaves": 7,
            "min_child_samples": 40,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "random_state": seed,
            "deterministic": True,
            "force_row_wise": True,
            "n_jobs": 1,
            "verbose": -1,
        }

    def _fit_gbm(self, X, y):
        import lightgbm as lgb

        model = lgb.LGBMClassifier(**self._gbm_params(self.seed))
        model.fit(X, y)
        return model

    def _oof_gbm(self, X, y, folds):
        oof = np.zeros(len(y), dtype=float)
        for tr, te in folds:
            model = self._fit_gbm(X[tr], y[tr])
            oof[te] = model.predict_proba(X[te])[:, 1]
        return oof

    @staticmethod
    def _distill_logistic(X: np.ndarray, p_soft: np.ndarray) -> tuple[np.ndarray, float]:
        """Soft-label degree-2 logistic distillation of GBM probabilities (fast path)."""
        p = np.clip(np.asarray(p_soft, dtype=float), 1e-6, 1.0 - 1e-6)
        P = _poly2_features(X)
        P2 = np.vstack([P, P])
        y2 = np.concatenate([np.ones(len(P)), np.zeros(len(P))])
        w2 = np.concatenate([p, 1.0 - p])
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs"),
        )
        pipe.fit(P2, y2, logisticregression__sample_weight=w2)
        coef = pipe[-1].coef_[0] / pipe[0].scale_
        intercept = float(pipe[-1].intercept_[0] - np.sum(pipe[-1].coef_[0] * pipe[0].mean_ / pipe[0].scale_))
        return np.asarray(coef, dtype=float), intercept

    # ------------------------------------------------------------------ predict
    def _design(self, *arrays) -> tuple[np.ndarray, tuple[int, ...]]:
        arrs = np.broadcast_arrays(*[np.asarray(a, dtype=float) for a in arrays])
        shape = arrs[0].shape
        X = np.empty((arrs[0].size, len(FEATURE_NAMES)), dtype=float)
        for i, a in enumerate(arrs):
            X[:, i] = np.ravel(a)
        return X, shape

    def p_ignite(
        self,
        fuel_density: np.ndarray,
        moisture: np.ndarray,
        slope_deg: np.ndarray,
        wind_toward_target_ms: np.ndarray,
        distance_m: np.ndarray,
    ) -> np.ndarray:
        """Vectorised calibrated ignition probability (fast path)."""
        if not self._fitted:
            raise RuntimeError("SpreadKernel.fit must be called before p_ignite")
        X, shape = self._design(
            fuel_density, moisture, slope_deg, wind_toward_target_ms, distance_m
        )
        if self._poly_:
            X = _poly2_features(X)
        z = X @ self._coef_ + self._intercept_
        p = _sigmoid(z)
        if self.iso_ is not None:
            p = np.interp(p, self.iso_["x"], self.iso_["y"])
        return np.clip(p, 1e-6, 1.0 - 1e-6).reshape(shape)

    def p_ignite_exact(
        self,
        fuel_density: np.ndarray,
        moisture: np.ndarray,
        slope_deg: np.ndarray,
        wind_toward_target_ms: np.ndarray,
        distance_m: np.ndarray,
    ) -> np.ndarray:
        """Exact LightGBM prediction (diagnostic; slower than ``p_ignite``)."""
        if not self._fitted:
            raise RuntimeError("SpreadKernel.fit must be called before p_ignite_exact")
        if self.kind_ != "lightgbm" or self.gbm_model_ is None:
            return self.p_ignite(
                fuel_density, moisture, slope_deg, wind_toward_target_ms, distance_m
            )
        X, shape = self._design(
            fuel_density, moisture, slope_deg, wind_toward_target_ms, distance_m
        )
        p = self.gbm_model_.predict_proba(X)[:, 1]
        if self.iso_ is not None:
            p = np.interp(p, self.iso_["x"], self.iso_["y"])
        return np.clip(p, 1e-6, 1.0 - 1e-6).reshape(shape)

    def benchmark(self, n: int = 1_000_000, seed: int = 0) -> dict[str, float]:
        """Throughput of ``p_ignite`` on ``n`` random rows (calls/sec, seconds)."""
        rng = np.random.default_rng(seed)
        fd = rng.uniform(0.05, 1.0, n)
        mo = rng.uniform(0.05, 0.5, n)
        sl = rng.uniform(-30.0, 30.0, n)
        wi = rng.uniform(-12.0, 12.0, n)
        di = rng.choice([100.0, 141.42], n)
        t0 = time.perf_counter()
        out = self.p_ignite(fd, mo, sl, wi, di)
        dt = max(time.perf_counter() - t0, 1e-9)
        return {
            "n": int(n),
            "seconds": float(dt),
            "calls_per_sec": float(n / dt),
            "mean_p": float(out.mean()),
        }


# =========================================================================== SensorModel
def _with_xy(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with integer x, y columns (parsed from cell_id if needed)."""
    if "x" in df.columns and "y" in df.columns:
        out = df.copy()
        out["x"] = out["x"].astype(int)
        out["y"] = out["y"].astype(int)
        return out
    if "cell_id" in df.columns:
        out = df.copy()
        ids = out["cell_id"].astype(str).str.lstrip("C").astype(int)
        out["x"] = (ids % N).astype(int)
        out["y"] = (ids // N).astype(int)
        return out
    raise KeyError("frame needs x,y or cell_id columns")


def _packet_values(packets: pd.DataFrame) -> np.ndarray:
    """Extract thermal readings in [0, 1] from contract or raw columns."""
    if "value" in packets.columns:
        return pd.to_numeric(packets["value"], errors="coerce").to_numpy(dtype=float)
    if "thermal_value" in packets.columns:
        v = pd.to_numeric(packets["thermal_value"], errors="coerce").to_numpy(dtype=float)
        if "thermal_unit" in packets.columns:
            unit = packets["thermal_unit"].astype(str).str.lower().to_numpy()
            v = np.where(unit == "pct", v / 100.0, v)
        return v
    return np.full(len(packets), 0.5, dtype=float)


def _cal01(frame: pd.DataFrame) -> pd.DataFrame:
    if "scenario_id" in frame.columns:
        return frame[frame["scenario_id"].astype(str) == "CAL01"].copy()
    return frame.copy()


def _clean_thermal(frame: pd.DataFrame) -> pd.DataFrame:
    """Private helper: x/y columns + cleaned ``_v`` value (drops invalid)."""
    out = _with_xy(frame.copy())
    out["_v"] = _packet_values(out)
    ok = np.isfinite(out["_v"]) & (out["_v"] >= 0.0) & (out["_v"] <= 1.0)
    out = out[ok].copy()
    out["_v"] = out["_v"].astype(float)
    return out


def _labeled_packets(
    data: BlackoutData,
    cutoffs: list[int] | tuple[int, ...],
    burnable_only: bool = True,
) -> pd.DataFrame:
    """CAL01 packets at exact checkpoint steps, labelled with truth state."""
    thermal = _clean_thermal(_cal01(data.thermal))
    truth = _with_xy(_cal01(data.truth))
    truth["cutoff_step"] = truth["cutoff_step"].astype(int)
    truth = truth.drop_duplicates(subset=["cutoff_step", "x", "y"])
    if burnable_only and "burnable" in truth.columns:
        truth = truth[truth["burnable"].astype(bool)]
    truth = truth[truth["cutoff_step"].isin([int(c) for c in cutoffs])]
    m = truth[["cutoff_step", "x", "y", "burning_now", "affected_now"]].copy()
    m["event_step"] = m["cutoff_step"]
    j = thermal.merge(m, on=["event_step", "x", "y"], how="inner")
    affected = j["affected_now"].to_numpy(dtype=int) > 0
    burning = j["burning_now"].to_numpy(dtype=int) > 0
    j["_state"] = np.where(~affected, UNBURNT, np.where(burning, BURNING, BURNT)).astype(int)
    return j


class SensorModel:
    """Per-source likelihood ``P(thermal reading | cell state)`` with age decay.

    Design choices
    --------------
    * Training labels come from CAL01 truth at checkpoint steps, restricted to
      packets whose ``event_step`` equals that checkpoint (the only steps where
      the state is known).  Readings at other steps are used at inference with
      an age-decay factor; labelling them from a distant checkpoint would mix
      states and blur the likelihoods.
    * Per source and state, a smoothed histogram over 20 bins on [0, 1]
      (Dirichlet alpha = 1 per bin), floored at 1e-4 and renormalised, converted
      to a log density.  A floor guarantees one bad reading can never zero a
      particle weight.
    * Age decay: ``w_age = age / (age + tau)`` with ``tau = 6`` steps (60 min):
      a one-hour-old reading keeps half of its evidence.  The tempered log
      likelihood is ``w_eff * log_density + (1 - w_eff) * log(1/3)`` with
      ``w_eff = reliability[source] * (1 - w_age)``, optionally multiplied by
      ``conflict_scale`` when two sources disagree strongly on the same cell and
      step.
    * Per-source reliability is ``clip(2 * AUC_burning - 1, 0.2, 1.0)`` measured
      on the included labelled packets.
    * ``fit(..., exclude_cutoffs=...)`` never reads truth at excluded cutoffs.
    """

    def __init__(
        self,
        n_bins: int = 20,
        smoothing: float = 1.0,
        floor: float = 1e-4,
        age_tau: float = 6.0,
        conflict_threshold: float = 0.35,
        conflict_scale: float = 0.6,
        downweight_conflicts: bool = True,
    ):
        self.n_bins = int(n_bins)
        self.smoothing = float(smoothing)
        self.floor = float(floor)
        self.age_tau = float(age_tau)
        self.conflict_threshold = float(conflict_threshold)
        self.conflict_scale = float(conflict_scale)
        self.downweight_conflicts = bool(downweight_conflicts)
        self._fitted = False

    # ------------------------------------------------------------------ fit
    def fit(self, data: BlackoutData, exclude_cutoffs: tuple[int, ...] = ()) -> "SensorModel":
        excluded = {int(c) for c in exclude_cutoffs}
        self.exclude_cutoffs_ = tuple(sorted(excluded))

        thermal = _clean_thermal(_cal01(data.thermal))
        truth = _with_xy(_cal01(data.truth))
        truth["cutoff_step"] = truth["cutoff_step"].astype(int)
        truth = truth.drop_duplicates(subset=["cutoff_step", "x", "y"])
        truth = truth[~truth["cutoff_step"].isin(excluded)]
        if "burnable" in truth.columns:
            truth = truth[truth["burnable"].astype(bool)]

        self.cutoffs_used_ = tuple(sorted(int(c) for c in truth["cutoff_step"].unique()))
        self.exclude_cutoffs_ = tuple(sorted(excluded))
        j = _labeled_packets_from(thermal, truth)
        self.n_labeled_ = int(len(j))

        edges = np.linspace(0.0, 1.0, self.n_bins + 1)
        self.edges_ = edges
        extra_sources = sorted(set(j["source_id"].astype(str)) - set(SENSOR_SOURCES)) if len(j) else []
        self.sources_ = list(SENSOR_SOURCES) + extra_sources

        probs: dict[str, np.ndarray] = {}
        counts: dict[str, dict[str, int]] = {}
        for s in self.sources_:
            g = j[j["source_id"].astype(str) == s] if len(j) else j
            arr = np.full((3, self.n_bins), self.smoothing, dtype=float)
            cnt = {}
            for st in range(3):
                v = g.loc[g["_state"] == st, "_v"].to_numpy(dtype=float) if len(g) else np.array([])
                cnt[str(st)] = int(len(v))
                if len(v):
                    h, _ = np.histogram(v, bins=edges)
                    arr[st] += h
            arr = arr / arr.sum(axis=1, keepdims=True)
            arr = np.maximum(arr, self.floor)
            arr = arr / arr.sum(axis=1, keepdims=True)
            probs[s] = arr
            counts[s] = cnt
        self.probs_ = probs
        self.label_counts_ = counts

        # pooled fallback histogram for unseen sources / no data
        fallback = np.full((3, self.n_bins), self.smoothing, dtype=float)
        for st in range(3):
            v = j.loc[j["_state"] == st, "_v"].to_numpy(dtype=float) if len(j) else np.array([])
            if len(v):
                h, _ = np.histogram(v, bins=edges)
                fallback[st] += h
        fallback = fallback / fallback.sum(axis=1, keepdims=True)
        fallback = np.maximum(fallback, self.floor)
        self.fallback_probs_ = fallback / fallback.sum(axis=1, keepdims=True)

        # per-source reliability from burning AUC on the included labels
        reliability: dict[str, float] = {}
        for s in self.sources_:
            g = j[j["source_id"].astype(str) == s] if len(j) else j
            if len(g) < 2:
                reliability[s] = 0.7
                continue
            ll = self._ll_from_probs(self.probs_[s], g["_v"].to_numpy(dtype=float))
            p_burn = _softmax_rows(ll)[:, BURNING]
            y_burn = (g["_state"].to_numpy(dtype=int) == BURNING).astype(int)
            a = _auc(y_burn, p_burn)
            reliability[s] = float(np.clip(2.0 * a - 1.0, 0.2, 1.0)) if np.isfinite(a) else 0.7
        self.reliability_ = reliability
        self._fitted = True
        return self

    # ------------------------------------------------------------------ internals
    def _bin_index(self, v: np.ndarray) -> np.ndarray:
        return np.clip(np.searchsorted(self.edges_, v, side="right") - 1, 0, self.n_bins - 1)

    def _ll_from_probs(self, probs: np.ndarray, v: np.ndarray) -> np.ndarray:
        b = self._bin_index(np.clip(v, 0.0, 1.0))
        # probability mass -> density on [0, 1] so a uniform sensor has log 0
        return np.log(probs[:, b].T * self.n_bins)

    # ------------------------------------------------------------------ loglik
    def loglik(self, packets: pd.DataFrame, now_step: int) -> np.ndarray:
        """(n_packets, 3) log P(reading | cell state) for [UNBURNT, BURNING, BURNT]."""
        if not self._fitted:
            raise RuntimeError("SensorModel.fit must be called before loglik")
        n = len(packets)
        if n == 0:
            return np.zeros((0, 3), dtype=float)
        pk = _with_xy(packets) if ("x" not in packets.columns or "y" not in packets.columns) else packets
        v = _packet_values(pk)
        v = np.where(np.isfinite(v), v, 0.5)
        v = np.clip(v, 0.0, 1.0)
        src = pk["source_id"].astype(str).to_numpy() if "source_id" in pk.columns else np.full(n, "?")
        logp = np.empty((n, 3), dtype=float)
        for s in pd.unique(src):
            mask = src == s
            pr = self.probs_.get(s, self.fallback_probs_)
            logp[mask] = self._ll_from_probs(pr, v[mask])

        if "event_step" in pk.columns:
            age = np.maximum(float(now_step) - pk["event_step"].to_numpy(dtype=float), 0.0)
        else:
            age = np.zeros(n, dtype=float)
        w_age = age / (age + self.age_tau) if self.age_tau > 0 else np.zeros(n)
        rel = np.array([self.reliability_.get(s, 0.7) for s in src], dtype=float)
        we = rel * (1.0 - w_age)

        if (
            self.downweight_conflicts
            and n > 1
            and all(c in pk.columns for c in ("x", "y", "event_step"))
        ):
            keys = [c for c in ("scenario_id", "x", "y", "event_step") if c in pk.columns]
            tmp = pd.DataFrame({**{k: np.asarray(pk[k]) for k in keys}, "source_id": src, "v": v})
            g = tmp.groupby(keys, sort=False)
            rng = (g["v"].transform("max") - g["v"].transform("min")).to_numpy(dtype=float)
            nsrc = g["source_id"].transform("nunique").to_numpy()
            conflict = (rng > self.conflict_threshold) & (nsrc >= 2)
            we = np.where(conflict, we * self.conflict_scale, we)

        we = we[:, None]
        return we * logp + (1.0 - we) * LOG_THIRD


def _labeled_packets_from(thermal_clean: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Join cleaned CAL01 thermal packets to truth at exact checkpoint steps."""
    if len(thermal_clean) == 0 or len(truth) == 0:
        cols = list(thermal_clean.columns) + ["_state"]
        return pd.DataFrame(columns=cols)
    cutoffs = truth["cutoff_step"].astype(int).unique().tolist()
    t = thermal_clean[thermal_clean["event_step"].isin(cutoffs)].copy()
    m = truth[["cutoff_step", "x", "y", "burning_now", "affected_now"]].copy()
    m["event_step"] = m["cutoff_step"].astype(int)
    j = t.merge(m, on=["event_step", "x", "y"], how="inner")
    affected = j["affected_now"].to_numpy(dtype=int) > 0
    burning = j["burning_now"].to_numpy(dtype=int) > 0
    j["_state"] = np.where(~affected, UNBURNT, np.where(burning, BURNING, BURNT)).astype(int)
    return j


# =========================================================================== Calibrator
class Calibrator:
    """Per-target probability calibrator (isotonic / Platt / identity).

    ``fit(raw, truth)`` accepts dicts keyed by target name (normally
    :data:`TARGETS`) of equally shaped arrays.  With ``method="auto"`` each
    target compares identity, Platt and isotonic with stratified 5-fold CV on
    log loss and keeps the best.  ``apply`` clips outputs to
    ``[1e-4, 1 - 1e-4]`` and preserves array shapes.
    """

    def __init__(self, method: str = "auto", seed: int = 0, clip: float = 1e-4):
        if method not in ("auto", "identity", "platt", "isotonic"):
            raise ValueError("method must be auto, identity, platt or isotonic")
        self.method = method
        self.seed = int(seed)
        self.clip = float(clip)
        self.params_: dict[str, dict[str, Any]] = {}
        self.methods_: dict[str, str] = {}
        self.cv_scores_: dict[str, dict[str, float]] = {}
        self._fitted = False

    def fit(self, raw: dict[str, np.ndarray], truth: dict[str, np.ndarray]) -> "Calibrator":
        keys = [t for t in TARGETS if t in raw and t in truth]
        keys += sorted(k for k in raw if k in truth and k not in keys)
        for key in keys:
            p = np.asarray(raw[key], dtype=float).ravel()
            y = np.asarray(truth[key], dtype=float).ravel()
            ok = np.isfinite(p) & np.isfinite(y)
            p, y = p[ok], y[ok]
            if len(p) == 0:
                self.params_[key] = {"kind": "constant", "value": 0.5}
                self.methods_[key] = "constant"
                continue
            p = np.clip(p, 1e-6, 1.0 - 1e-6)
            yb = (y >= 0.5).astype(int)
            mean = float(np.clip(yb.mean(), self.clip, 1.0 - self.clip))
            min_class = int(np.bincount(yb, minlength=2).min()) if len(yb) else 0
            if len(p) < 20 or min_class < 2:
                self.params_[key] = {"kind": "constant", "value": mean}
                self.methods_[key] = "constant"
                self.cv_scores_[key] = {}
                continue

            candidates = ("identity", "platt", "isotonic")
            if self.method == "auto":
                n_splits = min(5, min_class)
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
                scores: dict[str, float] = {}
                for name in candidates:
                    cal = np.empty(len(p), dtype=float)
                    for tr, te in skf.split(p, yb):
                        model = _fit_calibration_one(name, p[tr], yb[tr])
                        cal[te] = _apply_calibration_one(model, p[te])
                    scores[name] = _logloss(yb, np.clip(cal, self.clip, 1.0 - self.clip))
                self.cv_scores_[key] = scores
                chosen = min(candidates, key=lambda k: (scores[k], candidates.index(k)))
            else:
                chosen = self.method
                self.cv_scores_[key] = {}
            self.params_[key] = _fit_calibration_one(chosen, p, yb)
            self.methods_[key] = chosen
        self._fitted = True
        return self

    def apply(self, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for key, arr in raw.items():
            a = np.asarray(arr, dtype=float)
            shape = a.shape
            flat = np.nan_to_num(a.ravel(), nan=0.5, posinf=1.0, neginf=0.0)
            flat = np.clip(flat, 1e-6, 1.0 - 1e-6)
            model = self.params_.get(key, {"kind": "identity"})
            cal = _apply_calibration_one(model, flat)
            out[key] = np.clip(cal, self.clip, 1.0 - self.clip).reshape(shape)
        return out


# =========================================================================== reports
def sensor_loo_report(data: BlackoutData, **sensor_kwargs: Any) -> dict[str, Any]:
    """Leave-one-checkpoint-out per-source burning AUC and NLL on CAL01."""
    truth = _with_xy(_cal01(data.truth))
    cutoffs = sorted(int(c) for c in truth["cutoff_step"].unique())
    per_ckpt: dict[str, dict[str, dict[str, float]]] = {}
    acc: dict[str, dict[str, list]] = {s: {"ll": [], "state": []} for s in SENSOR_SOURCES}

    for cp in cutoffs:
        model = SensorModel(**sensor_kwargs).fit(data, exclude_cutoffs=(cp,))
        j = _labeled_packets(data, [cp], burnable_only=True)
        if len(j) == 0:
            continue
        ll_all = np.empty((len(j), 3), dtype=float)
        for s in pd.unique(j["source_id"].astype(str)):
            mask = (j["source_id"].astype(str) == s).to_numpy()
            sub = j.loc[mask].copy()
            if "_v" in sub.columns and "value" not in sub.columns:
                sub["value"] = sub["_v"]
            ll_all[mask] = model.loglik(sub, now_step=cp)
        j = j.assign(_ll0=ll_all[:, 0], _ll1=ll_all[:, 1], _ll2=ll_all[:, 2])
        ckpt_rows: dict[str, dict[str, float]] = {}
        for s in SENSOR_SOURCES:
            g = j[j["source_id"].astype(str) == s]
            if len(g) == 0:
                continue
            ll = g[["_ll0", "_ll1", "_ll2"]].to_numpy(dtype=float)
            prob = _softmax_rows(ll)[:, BURNING]
            y = (g["_state"].to_numpy(dtype=int) == BURNING).astype(int)
            nll = float(-ll[np.arange(len(g)), g["_state"].to_numpy(dtype=int)].mean())
            ckpt_rows[s] = {"n": int(len(g)), "burning_positives": int(y.sum()),
                            "auc": _auc(y, prob), "nll": nll}
            acc[s]["ll"].append(ll)
            acc[s]["state"].append(g["_state"].to_numpy(dtype=int))
        per_ckpt[str(cp)] = ckpt_rows

    per_source: dict[str, dict[str, float]] = {}
    for s in SENSOR_SOURCES:
        if not acc[s]["ll"]:
            continue
        ll = np.vstack(acc[s]["ll"])
        st = np.concatenate(acc[s]["state"])
        prob = _softmax_rows(ll)[:, BURNING]
        y = (st == BURNING).astype(int)
        nll = float(-ll[np.arange(len(st)), st].mean())
        per_source[s] = {"n": int(len(st)), "burning_positives": int(y.sum()),
                         "auc": _auc(y, prob), "nll": nll}
    return {"per_source": per_source, "per_checkpoint": per_ckpt}


def conflict_report(data: BlackoutData) -> dict[str, Any]:
    """Cross-source disagreement on the same CAL01 cell/step, and who is right."""
    thermal = _clean_thermal(_cal01(data.thermal))
    pairs: dict[str, dict[str, float]] = {}
    for a, b in combinations(SENSOR_SOURCES, 2):
        sub = thermal[thermal["source_id"].astype(str).isin([a, b])]
        if len(sub) == 0:
            continue
        piv = sub.pivot_table(
            index=["x", "y", "event_step"], columns="source_id", values="_v", aggfunc="mean"
        ).dropna()
        if len(piv) == 0:
            pairs[f"{a}_vs_{b}"] = {"pairs": 0, "strong_disagreements": 0, "mean_abs_diff": 0.0}
            continue
        d = (piv[a] - piv[b]).abs()
        pairs[f"{a}_vs_{b}"] = {
            "pairs": int(len(piv)),
            "strong_disagreements": int((d > 0.35).sum()),
            "mean_abs_diff": float(d.mean()),
        }

    # which source is right on conflicting DRONE_A vs DRONE_B checkpoint pairs
    truth = _with_xy(_cal01(data.truth))
    truth["cutoff_step"] = truth["cutoff_step"].astype(int)
    m = truth[["cutoff_step", "x", "y", "burning_now"]].copy()
    m["event_step"] = m["cutoff_step"]
    sub = thermal[
        (thermal["source_id"].astype(str).isin(["DRONE_A", "DRONE_B"]))
        & (thermal["event_step"].isin(m["event_step"].unique()))
    ]
    piv = sub.pivot_table(
        index=["x", "y", "event_step"], columns="source_id", values="_v", aggfunc="mean"
    ).dropna()
    detailed = {"checkpoint_pairs": 0, "strong_disagreements": 0,
                "DRONE_A_correct": 0, "DRONE_B_correct": 0,
                "both_correct": 0, "neither_correct": 0}
    if len(piv):
        conf = piv[(piv["DRONE_A"] - piv["DRONE_B"]).abs() > 0.35].reset_index()
        conf = conf.merge(m, on=["x", "y", "event_step"], how="left")
        conf = conf[conf["burning_now"].notna()]
        detailed["checkpoint_pairs"] = int(len(piv))
        detailed["strong_disagreements"] = int(len(conf))
        if len(conf):
            truth_burn = conf["burning_now"].to_numpy(dtype=int) == 1
            ok_a = (conf["DRONE_A"].to_numpy() > 0.5) == truth_burn
            ok_b = (conf["DRONE_B"].to_numpy() > 0.5) == truth_burn
            detailed["DRONE_A_correct"] = int(ok_a.sum())
            detailed["DRONE_B_correct"] = int(ok_b.sum())
            detailed["both_correct"] = int((ok_a & ok_b).sum())
            detailed["neither_correct"] = int((~ok_a & ~ok_b).sum())
    return {"pairs": pairs, "drone_a_vs_b_checkpoints": detailed}


def _rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def quality_hint_report(data: BlackoutData, seed: int = 0, n_perm: int = 2000) -> dict[str, Any]:
    """Is quality_hint correlated with correctness?  Spearman + AUC + permutation p."""
    truth = _with_xy(_cal01(data.truth))
    cutoffs = sorted(int(c) for c in truth["cutoff_step"].unique())
    j = _labeled_packets(data, cutoffs, burnable_only=True)
    out: dict[str, Any] = {"definition": "correct = (value > 0.5) == (state == BURNING)",
                           "threshold": 0.5, "per_source": {}, "pooled": {}}
    if len(j) == 0 or "quality_hint" not in j.columns:
        return out

    def summarize(g: pd.DataFrame, rng: np.random.Generator) -> dict[str, float]:
        v = g["_v"].to_numpy(dtype=float)
        q = g["quality_hint"].to_numpy(dtype=float)
        burn = (g["_state"].to_numpy(dtype=int) == BURNING).astype(float)
        correct = ((v > 0.5).astype(int) == burn.astype(int)).astype(int)
        abs_err = np.abs(v - burn)
        auc_obs = _auc(correct, q)
        rho = _rank_corr(q, abs_err)
        n_pos = int(correct.sum())
        n_neg = int(len(correct) - n_pos)
        if n_pos > 0 and n_neg > 0 and n_perm > 0:
            # fast permutation test: AUC from average ranks of q
            ranks = pd.Series(q).rank(method="average").to_numpy(dtype=float)
            obs_rank_auc = (ranks[correct == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
            ge = 0
            for _ in range(n_perm):
                perm = rng.permutation(correct)
                a = (ranks[perm == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
                if a >= obs_rank_auc - 1e-12:
                    ge += 1
            pval = float((ge + 1) / (n_perm + 1))
        else:
            pval = float("nan")
        return {"n": int(len(g)), "correct_rate": float(correct.mean()),
                "spearman_q_vs_abs_error": rho, "auc_q_for_correct": auc_obs,
                "auc_perm_p": pval}

    rng = np.random.default_rng(seed)
    for s in SENSOR_SOURCES:
        g = j[j["source_id"].astype(str) == s]
        if len(g):
            out["per_source"][s] = summarize(g, rng)
    out["pooled"] = summarize(j, rng)
    pooled = out["pooled"]
    if np.isfinite(pooled["auc_q_for_correct"]) and np.isfinite(pooled["spearman_q_vs_abs_error"]):
        weak = abs(pooled["auc_q_for_correct"] - 0.5) < 0.06 and abs(pooled["spearman_q_vs_abs_error"]) < 0.06
        out["verdict"] = "ignore" if weak else "weak_signal_check_per_source"
    else:
        out["verdict"] = "ignore"
    return out


# =========================================================================== private dev loader
def _dev_load_blackout(raw_dir: str = "data/raw_twist") -> BlackoutData:
    """Small private stand-in for ``fireline.data.blackout.load_blackout``.

    Only used by the CLI/tests until the data worker's loader lands on main.
    Implements the brief's cleaning rules: pct/100, drop -999/negative/NaN,
    dedupe packet_id, clip thermal values to [0, 1], C{y*64+x} -> x, y.
    """
    raw = Path(raw_dir)
    clean: dict[str, Any] = {}
    fixes: dict[str, int] = {}

    # ---- thermal packets
    t = pd.read_csv(raw / "thermal_packets.csv")
    before = len(t)
    t = t.drop_duplicates(subset="packet_id").reset_index(drop=True)
    fixes["thermal_duplicate_packet_ids"] = int(before - len(t))
    v = pd.to_numeric(t["thermal_value"], errors="coerce").to_numpy(dtype=float)
    unit = t["thermal_unit"].astype(str).str.lower().to_numpy()
    v = np.where(unit == "pct", v / 100.0, v)
    fixes["thermal_pct_converted"] = int((unit == "pct").sum())
    bad = ~np.isfinite(v) | (v < 0.0) | (v > 1.0)
    fixes["thermal_invalid_dropped"] = int(bad.sum())
    t = t.loc[~bad].copy()
    t["value"] = np.clip(v[~bad], 0.0, 1.0)
    t["quality_hint"] = pd.to_numeric(t["quality_hint"], errors="coerce").fillna(0.5).clip(0.0, 1.0)
    ids = t["cell_id"].astype(str).str.lstrip("C").astype(int)
    t["x"] = (ids % N).astype(int)
    t["y"] = (ids // N).astype(int)
    t["event_step"] = t["event_step"].astype(int)
    t["available_step"] = t["available_step"].astype(int)
    thermal = t.reindex(columns=THERMAL_COLS).reset_index(drop=True)

    # ---- weather packets
    w = pd.read_csv(raw / "weather_packets.csv")
    before = len(w)
    w = w.drop_duplicates(subset="packet_id").reset_index(drop=True)
    fixes["weather_duplicate_packet_ids"] = int(before - len(w))
    ws = pd.to_numeric(w["wind_speed"], errors="coerce").to_numpy(dtype=float)
    wu = w["speed_unit"].astype(str).str.lower().to_numpy()
    ws = np.where(wu == "km/h", ws / 3.6, ws)
    ws = np.where(np.isfinite(ws) & (ws >= 0.0), ws, np.nan)
    wd = pd.to_numeric(w["wind_from_deg"], errors="coerce").to_numpy(dtype=float)
    wd = np.where(np.isfinite(wd) & (wd >= 0.0) & (wd < 360.0), wd, np.nan)
    fixes["weather_invalid_wind_dir"] = int(np.isnan(wd).sum())
    weather = pd.DataFrame({
        "scenario_id": w["scenario_id"].astype(str),
        "packet_id": w["packet_id"].astype(str),
        "station_id": w["station_id"].astype(str),
        "x_m": pd.to_numeric(w["x_m"], errors="coerce"),
        "y_m": pd.to_numeric(w["y_m"], errors="coerce"),
        "event_step": w["event_step"].astype(int),
        "available_step": w["available_step"].astype(int),
        "wind_speed_ms": ws,
        "wind_from_deg": wd,
        "temp_c": pd.to_numeric(w["temp_c"], errors="coerce"),
        "rh_pct": pd.to_numeric(w["humidity_pct"], errors="coerce"),
    }).reindex(columns=WEATHER_COLS)

    # ---- calibration truth
    tr = pd.read_csv(raw / "calibration_truth.csv")
    tr = _with_xy(tr)
    truth = tr.reindex(columns=["scenario_id", "cutoff_step", "x", "y", "burning_now",
                                "affected_now", "new_affected_3", "new_affected_6", "burnable"])
    truth = truth.copy()
    truth["cutoff_step"] = truth["cutoff_step"].astype(int)
    truth["burnable"] = truth["burnable"].astype(int)

    # ---- historical transitions
    trans = pd.read_csv(raw / "core_reference" / "historical_transitions.csv")
    before = len(trans)
    trans = trans.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    fixes["transition_nan_rows_dropped"] = int(before - len(trans))

    # ---- terrain
    ter = pd.read_csv(raw / "core_reference" / "terrain.csv")
    ter = _with_xy(ter)
    elev = np.full((N, N), np.nan, dtype=np.float32)
    elev[ter["y"].to_numpy(), ter["x"].to_numpy()] = pd.to_numeric(ter["elevation"], errors="coerce")
    bad_e = ~np.isfinite(elev) | (elev <= -900)
    fixes["terrain_invalid_elevation"] = int(bad_e.sum())
    elev[bad_e] = np.nanmedian(elev[~bad_e]) if (~bad_e).any() else 0.0
    gy, gx = np.gradient(elev.astype(float), 100.0)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    aspect_deg = (np.degrees(np.arctan2(-gy, -gx)) % 360.0).astype(np.float32)
    fd = np.full((N, N), np.nan, dtype=np.float32)
    fm = np.full((N, N), np.nan, dtype=np.float32)
    lc = np.zeros((N, N), dtype=np.int32)
    cover = ("forest", "grass", "shrub", "rock")
    fd[ter["y"].to_numpy(), ter["x"].to_numpy()] = pd.to_numeric(ter["fuel_density"], errors="coerce")
    fm[ter["y"].to_numpy(), ter["x"].to_numpy()] = pd.to_numeric(ter["fuel_moisture"], errors="coerce")
    lc_map = {c: i for i, c in enumerate(cover)}
    lc[ter["y"].to_numpy(), ter["x"].to_numpy()] = ter["land_cover"].map(lc_map).fillna(3).astype(int)
    for arr in (fd, fm):
        bad = ~np.isfinite(arr) | (arr < 0.0) | (arr > 1.0)
        fixes["terrain_invalid_fuel"] = fixes.get("terrain_invalid_fuel", 0) + int(bad.sum())
        arr[bad] = np.nanmedian(arr[~bad]) if (~bad).any() else 0.0
    terrain = Terrain(
        elevation_m=elev.astype(np.float32),
        slope_deg=slope_deg,
        aspect_deg=aspect_deg,
        fuel_density=fd.astype(np.float32),
        fuel_moisture=fm.astype(np.float32),
        land_cover=lc,
        burnable=(lc != lc_map["rock"]),
    )

    # ---- resources / climatology / checkpoints / catalog
    res = pd.read_csv(raw / "core_reference" / "resources.csv")
    resources = []
    for _, r in res.iterrows():
        xy = cell_xy(str(r["start_cell"]))
        resources.append(Resource(
            unit_id=str(r["unit_id"]), start_xy=(int(xy[0]), int(xy[1])),
            speed_m_per_min=float(r["speed_m_per_min"]),
            capacity_cells=int(r["capacity_cells"]), cooldown_min=float(r["cooldown_min"]),
        ))
    cw = pd.read_csv(raw / "core_reference" / "weather.csv")
    cws = pd.to_numeric(cw["wind_speed"], errors="coerce").to_numpy(dtype=float)
    cws = np.where(cw["speed_unit"].astype(str).str.lower().to_numpy() == "km/h", cws / 3.6, cws)
    climatology = pd.DataFrame({
        "station_id": cw["station_id"].astype(str), "hour": pd.to_numeric(cw["hour"], errors="coerce"),
        "x_m": pd.to_numeric(cw["x_m"], errors="coerce"), "y_m": pd.to_numeric(cw["y_m"], errors="coerce"),
        "wind_speed_ms": cws, "wind_from_deg": pd.to_numeric(cw["wind_from_deg"], errors="coerce"),
        "temp_c": pd.to_numeric(cw["temp_c"], errors="coerce"),
        "rh_pct": pd.to_numeric(cw["humidity_pct"], errors="coerce"),
    })
    climatology = climatology[np.isfinite(climatology["wind_speed_ms"])].reset_index(drop=True)

    ck = pd.read_csv(raw / "checkpoints.csv")
    checkpoints = ck.copy()
    checkpoints["cutoff_step"] = checkpoints["cutoff_step"].astype(int)
    checkpoints["horizons"] = [
        (int(a), int(b)) for a, b in zip(ck["forecast_horizon_steps_1"], ck["forecast_horizon_steps_2"])
    ]
    cat = pd.read_csv(raw / "scenario_catalog.csv")
    catalog = cat.copy()
    catalog["ignition_xy"] = [cell_xy(str(c)) for c in cat["initial_ignition_cell"]]

    clean.update(fixes)
    return BlackoutData(
        terrain=terrain, resources=resources, thermal=thermal, weather=weather,
        climatology=climatology, checkpoints=checkpoints, catalog=catalog,
        truth=truth, transitions=trans, cleaning_report=clean,
    )


def _load_data(raw_dir: str) -> BlackoutData:
    try:
        from fireline.data.blackout import load_blackout  # type: ignore
    except ImportError:
        return _dev_load_blackout(raw_dir)
    return load_blackout(raw_dir)


# =========================================================================== CLI
def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    return obj


def _print_kernel_report(kernel: SpreadKernel) -> None:
    m = kernel.metrics_
    print("\n== SpreadKernel ==")
    print(f"rows={m['n']} positives={m['positives']} base_rate={m['base_rate']:.4f} "
          f"groups={m['n_groups']} folds={m['n_folds']} dropped={m['n_dropped_rows']}")
    print(f"{'model':<10} {'AUC':>8} {'logloss':>9} {'Brier':>8}")
    for name in ("logistic", "lightgbm"):
        mm = m.get(name)
        if mm:
            print(f"{name:<10} {mm['auc']:8.4f} {mm['logloss']:9.4f} {mm['brier']:8.4f}")
    print(f"winner={m['winner']} fast_path={m['fast_path']}")
    print("calibration CV logloss:", {k: round(v, 5) for k, v in m["calibration_cv"].items()})
    print(f"calibrator chosen={m['calibrator_chosen']} "
          f"chosen OOF AUC={m['chosen_oof']['auc']:.4f} "
          f"logloss={m['chosen_oof']['logloss']:.4f} Brier={m['chosen_oof']['brier']:.4f}")
    if m.get("raw_logistic_coefficients"):
        print("logistic coefficients (raw scale):",
              {k: round(v, 4) for k, v in m["raw_logistic_coefficients"].items()})
    print("reliability (pred_mean -> obs_rate):")
    print("  " + "  ".join(f"{r['pred_mean']:.3f}->{r['obs_rate']:.3f}(n={r['n']})"
                           for r in m["reliability"]))


def _print_sensor_report(loo: dict[str, Any], conflict: dict[str, Any],
                         quality: dict[str, Any]) -> None:
    print("\n== SensorModel: leave-one-checkpoint-out (CAL01, burnable) ==")
    print(f"{'source':<10} {'n':>6} {'burn_pos':>9} {'AUC_burn':>9} {'NLL(density)':>13}")
    for s, r in loo["per_source"].items():
        print(f"{s:<10} {r['n']:6d} {r['burning_positives']:9d} "
              f"{r['auc']:9.4f} {r['nll']:13.4f}")
    print("per checkpoint AUC_burn:")
    for cp, rows in loo["per_checkpoint"].items():
        print(f"  cp={cp}: " + ", ".join(f"{s}={r['auc']:.3f}(n={r['n']})" for s, r in rows.items()))
    print("\n== Conflict analysis (CAL01) ==")
    for pair, r in conflict["pairs"].items():
        print(f"  {pair:<22} pairs={r['pairs']:4d} strong(|d|>0.35)={r['strong_disagreements']:3d} "
              f"mean|d|={r['mean_abs_diff']:.3f}")
    d = conflict["drone_a_vs_b_checkpoints"]
    print(f"  DRONE_A vs DRONE_B at checkpoints: pairs={d['checkpoint_pairs']} "
          f"strong={d['strong_disagreements']} A_correct={d['DRONE_A_correct']} "
          f"B_correct={d['DRONE_B_correct']} both={d['both_correct']} neither={d['neither_correct']}")
    print("\n== quality_hint vs correctness ==")
    for s, r in quality.get("per_source", {}).items():
        print(f"  {s:<10} n={r['n']:4d} acc={r['correct_rate']:.3f} "
              f"rho(q,|err|)={r['spearman_q_vs_abs_error']:+.3f} "
              f"AUC(q->correct)={r['auc_q_for_correct']:.3f} p={r['auc_perm_p']:.3f}")
    p = quality.get("pooled", {})
    if p:
        print(f"  POOLED     n={p['n']:4d} acc={p['correct_rate']:.3f} "
              f"rho(q,|err|)={p['spearman_q_vs_abs_error']:+.3f} "
              f"AUC(q->correct)={p['auc_q_for_correct']:.3f} p={p['auc_perm_p']:.3f}")
    print(f"  verdict: {quality.get('verdict')}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fit Blackout ML models (SpreadKernel, SensorModel)")
    ap.add_argument("--raw", default="data/raw_twist", help="raw_twist directory")
    ap.add_argument("--out", default="runs/blackout_models", help="output directory (CLI only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bench", type=int, default=1_000_000, help="rows for p_ignite throughput")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    data = _load_data(args.raw)
    print(f"loaded data in {time.perf_counter() - t0:.2f}s "
          f"(thermal={len(data.thermal)}, transitions={len(data.transitions)})")

    t1 = time.perf_counter()
    kernel = SpreadKernel(seed=args.seed).fit(data.transitions)
    print(f"SpreadKernel fit in {time.perf_counter() - t1:.2f}s")
    _print_kernel_report(kernel)
    bench = kernel.benchmark(n=args.bench, seed=args.seed)
    print(f"p_ignite throughput: {bench['n']} inputs in {bench['seconds']*1000:.1f} ms "
          f"= {bench['calls_per_sec']:.0f} calls/sec (mean p={bench['mean_p']:.4f})")

    t2 = time.perf_counter()
    sensor = SensorModel().fit(data)
    loo = sensor_loo_report(data)
    conflict = conflict_report(data)
    quality = quality_hint_report(data, seed=args.seed)
    print(f"SensorModel fit + reports in {time.perf_counter() - t2:.2f}s")
    print(f"reliability weights: { {k: round(v, 3) for k, v in sensor.reliability_.items()} }")
    print(f"cutoffs used: {sensor.cutoffs_used_}, labeled packets: {sensor.n_labeled_}")
    _print_sensor_report(loo, conflict, quality)

    report = {
        "kernel": kernel.metrics_,
        "kernel_benchmark": bench,
        "sensor": {
            "n_labeled": sensor.n_labeled_,
            "cutoffs_used": list(sensor.cutoffs_used_),
            "reliability": sensor.reliability_,
            "label_counts": sensor.label_counts_,
            "age_tau": sensor.age_tau,
            "loo": loo,
            "conflict": conflict,
            "quality_hint": quality,
        },
    }
    if not args.no_save:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "spread_kernel.pkl", "wb") as fh:
            pickle.dump(kernel, fh)
        with open(out / "sensor_model.pkl", "wb") as fh:
            pickle.dump(sensor, fh)
        with open(out / "report.json", "w", encoding="utf-8") as fh:
            json.dump(_jsonable(report), fh, indent=2)
        print(f"\nsaved to {out}/ (spread_kernel.pkl, sensor_model.pkl, report.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
