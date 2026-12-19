"""Spatial ignition estimators and spatial block validation."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fireline.contracts import FEATURE_COLUMNS

SPATIAL_EXCLUDE = ("row", "col")
FEATURE_COLS: tuple[str, ...] = tuple(c for c in FEATURE_COLUMNS if c not in SPATIAL_EXCLUDE)
# These are derived from the SAME detections used as the label in the stand-in
# feature builder (hist_burn_freq == counts/9). Using them would leak the target.
# Re-enable explicitly with `use_history_features=True` once real historical
# burn frequency is available from a period prior to the label detections.
LEAKY_FEATURES: tuple[str, ...] = ("dist_to_past_fire_m", "hist_burn_freq")
BASELINE_FEATURES: tuple[str, ...] = (
    "fuel_density", "slope_deg", "elevation_m", "dist_to_water_m",
)


@dataclass
class IgnitionBundle:
    booster: lgb.Booster | None
    feature_cols: tuple[str, ...] = FEATURE_COLS
    calibrator: IsotonicRegression | None = None
    neg_per_pos: float | None = None
    neg_ratio_log: dict[str, Any] = field(default_factory=dict)
    block_size: int = 16
    metrics: dict[str, float] = field(default_factory=dict)
    calibration_curve: list[dict[str, float]] = field(default_factory=list)
    importance: dict[str, list[float]] = field(default_factory=dict)
    model_type: str = "lightgbm"
    logistic_model: Any | None = None

    def raw_proba(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32) if not isinstance(X, pd.DataFrame) else X[list(self.feature_cols)].to_numpy(np.float32)
        if self.model_type == "logistic":
            if self.logistic_model is None:
                raise ValueError("logistic model artifact is missing")
            return self.logistic_model.predict_proba(arr)[:, 1].astype(np.float64)
        if self.booster is None:
            raise ValueError("LightGBM booster is missing")
        return self.booster.predict(arr).astype(np.float64)

    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        raw = self.raw_proba(X)
        return calibrate(self.calibrator, raw)


def calibrate(cal: IsotonicRegression | None, raw: np.ndarray) -> np.ndarray:
    if cal is None:
        return np.clip(raw, 0.0, 1.0)
    return np.clip(cal.predict(raw), 0.0, 1.0).astype(np.float64)


def _matrix(df: pd.DataFrame, cols: tuple[str, ...]) -> np.ndarray:
    X = df[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    return np.nan_to_num(X, nan=-999.0, posinf=-999.0, neginf=-999.0)


def spatial_folds(df: pd.DataFrame, block: int, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """KFold over 8x8-km blocks (80x80 wide cells), never random cell splits."""
    row = df["row"].to_numpy(dtype=np.int64)
    col = df["col"].to_numpy(dtype=np.int64)
    n_col_blocks = int(col.max() // block) + 1 if len(col) else 1
    ids = (row // block) * n_col_blocks + (col // block)  # integer block id, ~1 M rows
    uniq = np.unique(ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    k = max(2, min(int(n_splits), len(uniq)))
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for tr_blocks, te_blocks in KFold(n_splits=k, shuffle=False).split(uniq):
        tr = np.flatnonzero(np.isin(ids, uniq[tr_blocks]))
        te = np.flatnonzero(np.isin(ids, uniq[te_blocks]))
        if len(tr) and len(te):
            out.append((tr, te))
    return out


def _subsample(idx: np.ndarray, y: np.ndarray, neg_per_pos: float | None, seed: int) -> np.ndarray:
    if neg_per_pos is None:
        return idx
    pos = idx[y[idx] == 1]
    neg = idx[y[idx] == 0]
    if len(pos) == 0 or len(neg) == 0:
        return idx
    keep = min(len(neg), int(round(neg_per_pos * len(pos))))
    if keep >= len(neg):
        return idx
    rng = np.random.default_rng(seed)
    chosen = rng.choice(neg, size=keep, replace=False)
    return np.sort(np.concatenate([pos, chosen]))


def _fit(X: np.ndarray, y: np.ndarray, seed: int, cols: tuple[str, ...],
         n_estimators: int = 120) -> lgb.Booster:
    dset = lgb.Dataset(X, label=y, feature_name=list(cols), free_raw_data=False)
    params = dict(
        objective="binary", metric="binary_logloss", learning_rate=0.05,
        num_leaves=15, min_data_in_leaf=20, feature_fraction=0.9,
        bagging_fraction=0.9, bagging_freq=1, lambda_l2=1.0,
        verbosity=-1, num_threads=1, seed=int(seed), deterministic=True,
        force_col_wise=True,
    )
    return lgb.train(params, dset, num_boost_round=n_estimators)


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def _safe_ap(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def _reliability(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum():
            out.append({"bin_lo": float(lo), "bin_hi": float(hi),
                        "mean_pred": float(p[m].mean()), "observed": float(y[m].mean()),
                        "n": int(m.sum())})
    return out


def train_ignition(
    df: pd.DataFrame, *, seed: int = 0, neg_per_pos: float | None = 12.0,
    block: int = 16, n_splits: int = 4, n_estimators: int = 120,
    use_history_features: bool = False,
) -> IgnitionBundle:
    """Fit on subsampled negatives, calibrate on out-of-block (representative) folds."""
    y = df["label"].to_numpy(dtype=np.int8)
    cols = FEATURE_COLS if use_history_features else tuple(
        c for c in FEATURE_COLS if c not in LEAKY_FEATURES)
    X = _matrix(df, cols)
    folds = spatial_folds(df, block, n_splits, seed)

    oof = np.full(len(df), np.nan)
    log: dict[str, Any] = {}
    for k, (tr, te) in enumerate(folds):
        tr2 = _subsample(tr, y, neg_per_pos, seed + k)
        if len(np.unique(y[tr2])) < 2:
            continue
        booster = _fit(X[tr2], y[tr2], seed + k, cols, n_estimators)
        oof[te] = booster.predict(X[te])
        log[f"fold_{k}"] = {"train": len(tr2), "test": len(te),
                            "pos_train": int(y[tr2].sum()), "pos_test": int(y[te].sum())}

    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    log.update(positives=n_pos, negatives=n_neg,
               full_neg_per_pos=round(n_neg / max(n_pos, 1), 2),
               trained_neg_per_pos=neg_per_pos)

    valid = np.isfinite(oof)
    cal: IsotonicRegression | None = None
    if valid.sum() > 20 and len(np.unique(y[valid])) > 1:
        # Isotonic maps inflated (subsampled) scores to the TRUE prevalence of the
        # held-out blocks, so no separate prior correction is needed.
        cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        cal.fit(oof[valid], y[valid])
    cal_oof = calibrate(cal, oof[valid])
    metrics = {
        "roc_auc": _safe_auc(y[valid], cal_oof),
        "pr_auc": _safe_ap(y[valid], cal_oof),
        "brier": float(brier_score_loss(y[valid], cal_oof)) if valid.sum() else float("nan"),
        "brier_raw": float(brier_score_loss(y[valid], np.clip(oof[valid], 0, 1))) if valid.sum() else float("nan"),
        "oof_cells": int(valid.sum()),
        "prevalence": float(y.mean()),
    }
    curve = _reliability(y[valid], cal_oof) if valid.sum() else []

    train_idx = _subsample(np.arange(len(df)), y, neg_per_pos, seed)
    booster = _fit(X[train_idx], y[train_idx], seed, cols, n_estimators)
    importance = {
        "gain": [float(v) for v in booster.feature_importance("gain")],
        "split": [float(v) for v in booster.feature_importance("split")],
    }
    log["features_used"] = list(cols)
    return IgnitionBundle(
        booster=booster, feature_cols=cols, calibrator=cal, neg_per_pos=neg_per_pos,
        neg_ratio_log=log, block_size=block, metrics=metrics,
        calibration_curve=curve, importance=importance,
    )


def train_baseline(df: pd.DataFrame, *, seed: int = 0, block: int = 16,
                   n_splits: int = 4) -> dict[str, float]:
    """Simple logistic-regression baseline on fuel, slope, elevation, and water distance.

    Trained on ALL negatives (no subsampling) so its Brier score is directly
    comparable to the calibrated LightGBM. Provided so the model's lift is visible.
    """
    y = df["label"].to_numpy(dtype=np.int8)
    X = df[list(BASELINE_FEATURES)].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    X = np.nan_to_num(X, nan=-999.0, posinf=-999.0, neginf=-999.0)
    oof = np.full(len(y), np.nan)
    for k, (tr, te) in enumerate(spatial_folds(df, block, n_splits, seed)):
        if len(np.unique(y[tr])) < 2:
            continue
        model = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=300, C=1.0, random_state=seed + k))
        model.fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]
    valid = np.isfinite(oof)
    return {
        "model": "logreg[fuel+slope+elevation+dist_to_water]",
        "roc_auc": _safe_auc(y[valid], oof[valid]),
        "pr_auc": _safe_ap(y[valid], oof[valid]),
        "brier": float(brier_score_loss(y[valid], np.clip(oof[valid], 0, 1))),
        "oof_cells": int(valid.sum()), "prevalence": float(y.mean()),
        "positives": int(y.sum()), "negatives": int((y == 0).sum()),
    }


if __name__ == "__main__":  # smoke run (<20 s)
    from fireline.model.loader import load_training_features

    fb = load_training_features(0)
    small = fb.df.sample(n=min(2500, len(fb.df)), random_state=0)
    b = train_ignition(small, seed=0, block=fb.block_size)
    print(f"ignition ok: source={fb.source} auc={b.metrics['roc_auc']:.3f} "
          f"pr={b.metrics['pr_auc']:.3f} brier={b.metrics['brier']:.3f} "
          f"neg/pos={b.neg_ratio_log['full_neg_per_pos']}")
