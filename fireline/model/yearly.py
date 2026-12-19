"""Year-aware spatial ignition data and CV, kept inside the model owner folder.

Each example is a 100 m cell in a label-month. For label year Y, prior burn
frequency only sees years 2018..Y-1. Spatial CV keeps every month for a given
8x8 km block in the same fold. Rare negative cells are sampled deterministically
and carry expansion weights for population-level metrics and fitting.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.neighbors import KDTree
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fireline.contracts import CELL_M, GridState
from fireline.model.ignition import FEATURE_COLS, LEAKY_FEATURES, IgnitionBundle, spatial_folds
from fireline.model.loader import WIDE_TERRAIN_NPZ, FeatureBundle, load_fires, load_training_features

OLD_FEATURES: tuple[str, ...] = tuple(c for c in FEATURE_COLS if c not in LEAKY_FEATURES)
NEW_FEATURES: tuple[str, ...] = OLD_FEATURES + (
    "dist_to_built_m", "dist_to_cropland_m", "frac_wc10", "frac_wc30",
    "month_sin", "month_cos", "prior_year_burn_freq",
)
WORLD_COVER_BUILT = 50
WORLD_COVER_CROPLAND = 40
HISTORY_START_YEAR = 2018
LABEL_START_YEAR = 2020
LABEL_END_YEAR = 2026
NEGATIVES_PER_POSITIVE = 20
MIN_NEGATIVES_PER_MONTH = 512


@dataclass
class YearlyIgnitionData:
    rows: pd.DataFrame
    source: str
    block_size: int
    label_years: list[int]
    prevalence: float
    positive_exposure: float
    negative_exposure: float
    note: str = ""


@dataclass
class CandidateFit:
    metrics: dict[str, float]
    feature_cols: tuple[str, ...]
    model_type: str
    estimator: Any
    calibrator: IsotonicRegression | None
    importance: dict[str, list[float]]
    calibration_curve: list[dict[str, float]] | None = None


def _distance_to_class_m(mask: np.ndarray) -> np.ndarray:
    """Euclidean nearest-class distance on the 100 m projected raster grid."""
    h, w = mask.shape
    points = np.argwhere(mask)
    if len(points) == 0:
        return np.full((h, w), 100_000.0, dtype=np.float32)
    tree = KDTree(points.astype(np.float64) * CELL_M)
    out = np.empty(h * w, dtype=np.float32)
    flat_idx = np.arange(h * w, dtype=np.int64)
    for start in range(0, len(flat_idx), 100_000):
        idx = flat_idx[start:start + 100_000]
        rc = np.column_stack(np.divmod(idx, w)).astype(np.float64) * CELL_M
        out[start:start + len(idx)] = tree.query(rc, k=1, return_distance=True)[0][:, 0]
    return out.reshape(h, w)


@lru_cache(maxsize=1)
def _load_wide_aux() -> dict[str, Any] | None:
    """Cached model-side derivatives from WorldCover and its supplied fractions."""
    if os.environ.get("FIRELINE_MODEL_DATA", "").strip().lower() == "testworld":
        return None
    if not WIDE_TERRAIN_NPZ.exists():
        return None
    with np.load(WIDE_TERRAIN_NPZ) as z:
        required = {"landcover_class", "lat", "lon"}
        if not required.issubset(z.files):
            return None
        lc = z["landcover_class"].astype(np.uint8)
        lat, lon = z["lat"].astype(np.float32), z["lon"].astype(np.float32)
        shape = lc.shape
        frac_tree = z["frac_wc10"].astype(np.float32) if "frac_wc10" in z else (lc == 10).astype(np.float32)
        frac_grass = z["frac_wc30"].astype(np.float32) if "frac_wc30" in z else (lc == 30).astype(np.float32)
    wide_latlon = np.column_stack((lat.ravel(), lon.ravel())).astype(np.float64)
    return {
        "shape": shape,
        "latlon_tree": KDTree(wide_latlon),
        "dist_to_built_m": _distance_to_class_m(lc == WORLD_COVER_BUILT).ravel(),
        "dist_to_cropland_m": _distance_to_class_m(lc == WORLD_COVER_CROPLAND).ravel(),
        "dist_to_water_m": _distance_to_class_m(lc == 80).ravel(),
        "frac_wc10": frac_tree.ravel(),
        "frac_wc30": frac_grass.ravel(),
    }


def _fallback_aux(static: pd.DataFrame, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Neutral/synthetic fallbacks when a wide WorldCover raster is unavailable."""
    n = int(np.prod(shape))
    fuel = static["fuel_class"].to_numpy(dtype=np.int8)
    return {
        "dist_to_built_m": np.full(n, 100_000.0, dtype=np.float32),
        "dist_to_cropland_m": np.full(n, 100_000.0, dtype=np.float32),
        "frac_wc10": (fuel == 3).astype(np.float32),
        "frac_wc30": (fuel == 1).astype(np.float32),
    }


def _linear_detection_cells(fires: pd.DataFrame, nrow: int, ncol: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Return cleaned detections with UTC date parts and valid wide-cell indices."""
    f = fires.copy()
    f["_time"] = pd.to_datetime(f["time_utc"], utc=True, errors="coerce")
    f = f.dropna(subset=["_time"])
    if {"wide_row", "wide_col"}.issubset(f.columns):
        rr = pd.to_numeric(f["wide_row"], errors="coerce").fillna(-1).to_numpy(np.int64)
        cc = pd.to_numeric(f["wide_col"], errors="coerce").fillna(-1).to_numpy(np.int64)
    else:
        rr = pd.to_numeric(f.get("row", -1), errors="coerce")
        cc = pd.to_numeric(f.get("col", -1), errors="coerce")
        rr = np.asarray(rr, dtype=np.int64)
        cc = np.asarray(cc, dtype=np.int64)
    good = (rr >= 0) & (rr < nrow) & (cc >= 0) & (cc < ncol)
    f = f.loc[good].copy()
    ids = rr[good] * ncol + cc[good]
    f["_cell_id"] = ids
    f["_year"] = f["_time"].dt.year.astype(np.int16)
    f["_month"] = f["_time"].dt.month.astype(np.int8)
    return f, ids


def _cap_rows(frame: pd.DataFrame, max_rows: int | None, seed: int) -> pd.DataFrame:
    """Cap smoke/test runs with stratified sampling and correct inclusion weights."""
    if max_rows is None or len(frame) <= max_rows:
        return frame.reset_index(drop=True)
    groups = list(frame.groupby(["label_year", "label_month", "label"], sort=True).indices.items())
    if max_rows < len(groups):
        raise ValueError(f"max_rows must be at least {len(groups)} to retain each year/month/class stratum")
    sizes = np.array([len(idx) for _, idx in groups], dtype=np.int64)
    exact = sizes * (max_rows / sizes.sum())
    alloc = np.maximum(1, np.floor(exact).astype(np.int64))
    while int(alloc.sum()) > max_rows:
        candidates = np.flatnonzero(alloc > 1)
        j = int(candidates[np.argmax(alloc[candidates] - exact[candidates])])
        alloc[j] -= 1
    while int(alloc.sum()) < max_rows:
        candidates = np.flatnonzero(alloc < sizes)
        if not len(candidates):
            break
        j = int(candidates[np.argmax(exact[candidates] - alloc[candidates])])
        alloc[j] += 1
    rng = np.random.default_rng(seed)
    pieces = []
    for (key, indices), keep in zip(groups, alloc):
        indices = np.asarray(indices, dtype=np.int64)
        chosen = indices if keep >= len(indices) else np.sort(rng.choice(indices, size=int(keep), replace=False))
        part = frame.iloc[chosen].copy()
        part["sample_weight"] *= len(indices) / len(chosen)
        pieces.append(part)
    return pd.concat(pieces, ignore_index=True)


def build_yearly_month_samples(
    static: pd.DataFrame,
    fires: pd.DataFrame,
    *,
    aux: dict[str, np.ndarray] | None = None,
    start_year: int = LABEL_START_YEAR,
    end_year: int = LABEL_END_YEAR,
    history_start_year: int = HISTORY_START_YEAR,
    neg_per_positive: int = NEGATIVES_PER_POSITIVE,
    min_negatives_per_month: int = MIN_NEGATIVES_PER_MONTH,
    max_rows: int | None = None,
    seed: int = 0,
) -> YearlyIgnitionData:
    """Stack cell-month labels with strictly prior-year history and expansion weights."""
    if static.empty or not {"row", "col", "fuel_class"}.issubset(static.columns):
        raise ValueError("static table needs row, col, fuel_class, and at least one cell")
    nrow = int(static["row"].max()) + 1
    ncol = int(static["col"].max()) + 1
    if len(static) != nrow * ncol:
        raise ValueError("static feature table must contain each raster cell exactly once")
    if not np.array_equal(static["row"].to_numpy(), np.repeat(np.arange(nrow), ncol)) or not np.array_equal(
        static["col"].to_numpy(), np.tile(np.arange(ncol), nrow)
    ):
        raise ValueError("static feature rows must be in row-major raster order")

    aux = aux or _fallback_aux(static, (nrow, ncol))
    for name in ("dist_to_built_m", "dist_to_cropland_m", "frac_wc10", "frac_wc30"):
        if name not in aux or np.asarray(aux[name]).size != nrow * ncol:
            raise ValueError(f"missing or mis-shaped raster feature {name}")
    detections, _ = _linear_detection_cells(fires, nrow, ncol)
    observed_max_year = int(detections["_year"].max()) if not detections.empty else start_year
    end = min(end_year, observed_max_year)
    if end < start_year:
        end = start_year
    years = list(range(start_year, end + 1))
    if not detections.empty:
        dates = detections["_time"]
        last_observation_month = int(dates.loc[dates.dt.year == end].dt.month.max()) if (dates.dt.year == end).any() else 12
    else:
        last_observation_month = 12

    cells = np.arange(nrow * ncol, dtype=np.int64)
    cell_by_year = {
        int(y): np.unique(g["_cell_id"].to_numpy(np.int64))
        for y, g in detections.groupby("_year", sort=True)
    }
    by_year_month = {
        (int(y), int(m)): np.unique(g["_cell_id"].to_numpy(np.int64))
        for (y, m), g in detections.groupby(["_year", "_month"], sort=True)
    }
    history = np.zeros(len(cells), dtype=np.uint16)
    for y in range(history_start_year, start_year):
        if y in cell_by_year:
            history[cell_by_year[y]] += 1

    static_old = static[list(OLD_FEATURES)].reset_index(drop=True)
    extras = {name: np.asarray(aux[name], dtype=np.float32).reshape(-1) for name in (
        "dist_to_built_m", "dist_to_cropland_m", "frac_wc10", "frac_wc30",
    )}
    rng = np.random.default_rng(seed)
    pieces: list[pd.DataFrame] = []
    months_per_year: dict[int, int] = {}
    for year in years:
        month_limit = last_observation_month if year == end else 12
        months_per_year[year] = month_limit
        prior_n_years = max(1, year - history_start_year)
        prior_freq = history.astype(np.float32) / float(prior_n_years)
        for month in range(1, month_limit + 1):
            positive = by_year_month.get((year, month), np.empty(0, dtype=np.int64))
            n_negative_total = len(cells) - len(positive)
            want_negative = max(min_negatives_per_month, int(neg_per_positive * len(positive)))
            n_negative = min(n_negative_total, want_negative)
            if n_negative_total:
                negative_pool = np.setdiff1d(cells, positive, assume_unique=True)
                negative = negative_pool if n_negative >= len(negative_pool) else np.sort(
                    rng.choice(negative_pool, size=n_negative, replace=False))
            else:
                negative = np.empty(0, dtype=np.int64)
            sample_ids = np.concatenate((positive, negative))
            y = np.concatenate((np.ones(len(positive), dtype=np.int8),
                                np.zeros(len(negative), dtype=np.int8)))
            weights = np.concatenate((np.ones(len(positive), dtype=np.float64),
                                      np.full(len(negative), n_negative_total / max(len(negative), 1), dtype=np.float64)))
            if not len(sample_ids):
                continue
            part = static_old.iloc[sample_ids].copy()
            part["row"] = static["row"].to_numpy(dtype=np.int32)[sample_ids]
            part["col"] = static["col"].to_numpy(dtype=np.int32)[sample_ids]
            part["dist_to_built_m"] = extras["dist_to_built_m"][sample_ids]
            part["dist_to_cropland_m"] = extras["dist_to_cropland_m"][sample_ids]
            part["frac_wc10"] = extras["frac_wc10"][sample_ids]
            part["frac_wc30"] = extras["frac_wc30"][sample_ids]
            angle = (2.0 * np.pi * (month - 1) / 12.0)
            part["month_sin"] = np.float32(np.sin(angle))
            part["month_cos"] = np.float32(np.cos(angle))
            part["prior_year_burn_freq"] = prior_freq[sample_ids]
            part["label"] = y
            part["sample_weight"] = weights
            part["label_year"] = year
            part["label_month"] = month
            pieces.append(part)
        if year in cell_by_year:
            history[cell_by_year[year]] += 1

    if not pieces:
        raise ValueError("no cell-month rows available for the requested label years")
    stacked = pd.concat(pieces, ignore_index=True)
    stacked = _cap_rows(stacked, max_rows, seed)
    exposure_positive = float(stacked.loc[stacked["label"] == 1, "sample_weight"].sum())
    exposure_negative = float(stacked.loc[stacked["label"] == 0, "sample_weight"].sum())
    prevalence = exposure_positive / max(exposure_positive + exposure_negative, 1.0)
    return YearlyIgnitionData(
        rows=stacked, source="real_wide" if WIDE_TERRAIN_NPZ.exists() else "feature_fallback",
        block_size=80 if WIDE_TERRAIN_NPZ.exists() else 16, label_years=years,
        prevalence=prevalence, positive_exposure=exposure_positive,
        negative_exposure=exposure_negative,
        note=(f"cell-month labels; label years={years[0]}..{years[-1]}; "
              f"month coverage={months_per_year}; prior history years={history_start_year}..Y-1"),
    )


def load_yearly_month_samples(*, seed: int = 0, max_rows: int | None = None) -> tuple[FeatureBundle, YearlyIgnitionData]:
    """Load real/fallback static features and attach model-side WorldCover features."""
    fb = load_training_features(seed, "cell")
    aux = None
    if fb.source.startswith("wide"):
        wide = _load_wide_aux()
        if wide is not None and tuple(wide["shape"]) == (
            int(fb.df["row"].max()) + 1, int(fb.df["col"].max()) + 1
        ):
            aux = {k: wide[k] for k in ("dist_to_built_m", "dist_to_cropland_m", "frac_wc10", "frac_wc30")}
    data = build_yearly_month_samples(
        fb.df, fb.fires if fb.fires is not None else load_fires(seed)[0], aux=aux,
        max_rows=max_rows, seed=seed,
    )
    data.source, data.block_size = fb.source, fb.block_size
    return fb, data


def add_grid_yearly_features(
    frame: pd.DataFrame,
    grid: GridState,
    *,
    timestamp_utc: str | None,
    fires: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Add inference-time WorldCover, month, and strictly historical fire features."""
    out = frame.copy()
    try:
        ts = pd.Timestamp(timestamp_utc) if timestamp_utc else None
        if ts is not None and ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
    except (TypeError, ValueError):
        ts = None
    if fires is None:
        fires, _ = load_fires(0)
    if ts is None:
        observed = pd.to_datetime(fires.get("time_utc", pd.Series(dtype=str)), utc=True, errors="coerce")
        latest = observed.max() if len(observed) else pd.Timestamp("2026-04-15", tz="UTC")
        target_year, month = int(latest.year + 1), 4
    else:
        target_year, month = int(ts.year), int(ts.month)

    wide = _load_wide_aux()
    if wide is not None and grid.lat is not None and grid.lon is not None:
        coords = np.column_stack((np.asarray(grid.lat).ravel(), np.asarray(grid.lon).ravel()))
        valid = np.isfinite(coords).all(axis=1)
        indices = np.zeros(len(coords), dtype=np.int64)
        if valid.any():
            indices[valid] = wide["latlon_tree"].query(coords[valid], k=1, return_distance=False)[:, 0]
        for name in ("dist_to_built_m", "dist_to_cropland_m", "dist_to_water_m", "frac_wc10", "frac_wc30"):
            out[name] = np.asarray(wide[name])[indices]
    else:
        fuel = out["fuel_class"].to_numpy(dtype=np.int8)
        out["dist_to_built_m"] = 100_000.0
        out["dist_to_cropland_m"] = 100_000.0
        out["frac_wc10"] = (fuel == 3).astype(np.float32)
        out["frac_wc30"] = (fuel == 1).astype(np.float32)

    if wide is not None:
        nrow, ncol = wide["shape"]
    else:
        nrow, ncol = grid.shape
    history = np.zeros(nrow * ncol, dtype=np.uint16)
    if target_year > HISTORY_START_YEAR and {"wide_row", "wide_col"}.issubset(fires.columns):
        dates = pd.to_datetime(fires["time_utc"], utc=True, errors="coerce")
        years = dates.dt.year
        for y in range(HISTORY_START_YEAR, target_year):
            mask = years == y
            if not mask.any():
                continue
            rr = pd.to_numeric(fires.loc[mask, "wide_row"], errors="coerce").fillna(-1).to_numpy(np.int64)
            cc = pd.to_numeric(fires.loc[mask, "wide_col"], errors="coerce").fillna(-1).to_numpy(np.int64)
            good = (rr >= 0) & (rr < nrow) & (cc >= 0) & (cc < ncol)
            ids = np.unique(rr[good] * ncol + cc[good])
            history[ids] += 1
        freq = history / float(max(target_year - HISTORY_START_YEAR, 1))
        if wide is not None and grid.lat is not None and grid.lon is not None:
            coords = np.column_stack((np.asarray(grid.lat).ravel(), np.asarray(grid.lon).ravel()))
            idx = wide["latlon_tree"].query(coords, k=1, return_distance=False)[:, 0]
            idx = np.clip(idx, 0, len(freq) - 1)
            out["prior_year_burn_freq"] = freq[idx]
        else:
            out["prior_year_burn_freq"] = 0.0
    else:
        out["prior_year_burn_freq"] = 0.0
    angle = 2.0 * np.pi * (month - 1) / 12.0
    out["month_sin"], out["month_cos"] = np.sin(angle), np.cos(angle)
    return out


def _fit_lgb(X: np.ndarray, y: np.ndarray, weights: np.ndarray, names: tuple[str, ...], seed: int) -> lgb.Booster:
    dset = lgb.Dataset(X, label=y, weight=weights, feature_name=list(names), free_raw_data=False)
    params = dict(
        objective="binary", metric="binary_logloss", learning_rate=0.05,
        num_leaves=15, min_data_in_leaf=20, feature_fraction=0.9,
        bagging_fraction=0.9, bagging_freq=1, lambda_l2=1.0,
        verbosity=-1, num_threads=1, seed=int(seed), deterministic=True,
        force_col_wise=True,
    )
    return lgb.train(params, dset, num_boost_round=120)


def _fit_logistic(X: np.ndarray, y: np.ndarray, weights: np.ndarray, seed: int):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0, random_state=seed))
    w = weights / max(float(np.mean(weights)), 1e-12)
    model.fit(X, y, standardscaler__sample_weight=w, logisticregression__sample_weight=w)
    return model


def _metrics(y: np.ndarray, p: np.ndarray, weights: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(y, p, sample_weight=weights)),
        "pr_auc": float(average_precision_score(y, p, sample_weight=weights)),
        "brier": float(brier_score_loss(y, np.clip(p, 0.0, 1.0), sample_weight=weights)),
        "prevalence": float(np.average(y, weights=weights)),
        "oof_rows": int(len(y)),
    }


def _reliability(y: np.ndarray, p: np.ndarray, weights: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (p >= low) & (p < high if high < 1.0 else p <= high)
        if mask.any() and weights[mask].sum() > 0:
            rows.append({"bin_lo": float(low), "bin_hi": float(high),
                         "mean_pred": float(np.average(p[mask], weights=weights[mask])),
                         "observed": float(np.average(y[mask], weights=weights[mask])),
                         "weight": float(weights[mask].sum())})
    return rows


def evaluate_candidate(data: YearlyIgnitionData, *, feature_cols: tuple[str, ...], model_type: str,
                       seed: int = 0, n_splits: int = 4) -> CandidateFit:
    """Cross-validate a model using identical spatial folds and population weights."""
    df = data.rows
    y = df["label"].to_numpy(np.int8)
    weights = df["sample_weight"].to_numpy(np.float64)
    X = df[list(feature_cols)].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    X = np.nan_to_num(X, nan=-999.0, posinf=-999.0, neginf=-999.0)
    oof = np.full(len(df), np.nan, dtype=np.float64)
    folds = spatial_folds(df, data.block_size, n_splits, seed)
    for fold, (tr, te) in enumerate(folds):
        train_weights = weights[tr] / max(float(np.mean(weights[tr])), 1e-12)
        if model_type == "lightgbm":
            model = _fit_lgb(X[tr], y[tr], train_weights, feature_cols, seed + fold)
            oof[te] = model.predict(X[te])
        elif model_type == "logistic":
            model = _fit_logistic(X[tr], y[tr], weights[tr], seed + fold)
            oof[te] = model.predict_proba(X[te])[:, 1]
        else:
            raise ValueError(f"unknown model_type: {model_type}")
    valid = np.isfinite(oof)
    if not valid.all():
        raise ValueError("spatial CV did not assign every sampled row to a test fold")
    calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    calibrator.fit(oof[valid], y[valid], sample_weight=weights[valid])
    calibrated = calibrator.predict(oof[valid])
    metrics = _metrics(y[valid], calibrated, weights[valid])
    curve = _reliability(y[valid], calibrated, weights[valid])
    return CandidateFit(metrics, feature_cols, model_type, None, calibrator, {}, curve)


def fit_candidate_full(data: YearlyIgnitionData, candidate: CandidateFit, *, seed: int = 0) -> CandidateFit:
    """Fit the selected estimator on all sampled rows after model selection."""
    df = data.rows
    y = df["label"].to_numpy(np.int8)
    weights = df["sample_weight"].to_numpy(np.float64)
    X = df[list(candidate.feature_cols)].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
    X = np.nan_to_num(X, nan=-999.0, posinf=-999.0, neginf=-999.0)
    fit_weights = weights / max(float(np.mean(weights)), 1e-12)
    if candidate.model_type == "lightgbm":
        final = _fit_lgb(X, y, fit_weights, candidate.feature_cols, seed)
        importance = {"gain": [float(v) for v in final.feature_importance("gain")],
                      "split": [float(v) for v in final.feature_importance("split")]}
    elif candidate.model_type == "logistic":
        final = _fit_logistic(X, y, weights, seed)
        coef = np.abs(final.named_steps["logisticregression"].coef_[0])
        importance = {"gain": coef.astype(float).tolist(), "split": (coef > 1e-8).astype(float).tolist()}
    else:
        raise ValueError(f"unknown model_type: {candidate.model_type}")
    return CandidateFit(candidate.metrics, candidate.feature_cols, candidate.model_type,
                        final, candidate.calibrator, importance, candidate.calibration_curve)


def evaluate_feature_sets(data: YearlyIgnitionData, *, seed: int = 0,
                          n_splits: int = 4) -> dict[str, CandidateFit]:
    results = {}
    for feature_set, cols in (("old", OLD_FEATURES), ("new", NEW_FEATURES)):
        for model_type in ("lightgbm", "logistic"):
            results[f"{feature_set}_{model_type}"] = evaluate_candidate(
                data, feature_cols=cols, model_type=model_type, seed=seed, n_splits=n_splits)
    return results


def choose_served_model(results: dict[str, CandidateFit]) -> CandidateFit:
    """Serve LightGBM only when new features beat logistic on both ranking metrics."""
    lgb_fit, log_fit = results["new_lightgbm"], results["new_logistic"]
    if (lgb_fit.metrics["roc_auc"] > log_fit.metrics["roc_auc"]
            and lgb_fit.metrics["pr_auc"] > log_fit.metrics["pr_auc"]):
        return lgb_fit
    return log_fit


def as_bundle_model(fit: CandidateFit, data: YearlyIgnitionData) -> IgnitionBundle:
    """Convert the selected final estimator into the persistence/inference contract."""
    model = IgnitionBundle(
        booster=fit.estimator if fit.model_type == "lightgbm" else None,
        feature_cols=fit.feature_cols, calibrator=fit.calibrator,
        neg_per_pos=None,
        neg_ratio_log={"positives": data.positive_exposure, "negatives": data.negative_exposure,
                       "sampled_rows": int(len(data.rows)), "note": data.note},
        block_size=data.block_size, metrics=fit.metrics, importance=fit.importance,
        model_type=fit.model_type,
        logistic_model=fit.estimator if fit.model_type == "logistic" else None,
    )
    return model


def main() -> None:
    """Small deterministic smoke check for the temporal feature builder."""
    n = 8
    static = pd.DataFrame({"row": np.repeat(np.arange(n), n), "col": np.tile(np.arange(n), n),
                           "fuel_class": np.ones(n * n, dtype=np.int8),
                           **{c: np.zeros(n * n, dtype=np.float32) for c in OLD_FEATURES if c not in ("fuel_class",)}})
    fires = pd.DataFrame({"time_utc": ["2018-05-01T00:00Z", "2020-04-01T00:00Z"],
                          "wide_row": [1, 2], "wide_col": [1, 2]})
    aux = {k: np.zeros(n * n, dtype=np.float32) for k in
           ("dist_to_built_m", "dist_to_cropland_m", "frac_wc10", "frac_wc30")}
    sample = build_yearly_month_samples(static, fires, aux=aux, end_year=2020,
                                        min_negatives_per_month=16, seed=0)
    print(f"yearly smoke ok: rows={len(sample.rows)} prevalence={sample.prevalence:.4f}")


if __name__ == "__main__":
    main()
