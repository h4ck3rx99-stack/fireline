"""Persistence and inference for the ignition and temporal-danger models."""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
from fireline.contracts import GridState, Weather
from fireline.model.ignition import FEATURE_COLS, IgnitionBundle
from fireline.model.loader import feature_frame_from_grid
from fireline.model.temporal import TemporalBundle
from fireline.model.yearly import add_grid_yearly_features

ARTIFACT_DIR = Path("runs/model_artifacts")
BUNDLE_FILE = "bundle.pkl"
IGN_FILE = "ignition_lgb.txt"
TMP_FILE = "temporal_lgb.txt"


def _scale_probabilities_by_factor(probability: np.ndarray, factor: float) -> np.ndarray:
    """Apply a relative odds multiplier without flattening rare-event scores."""
    p = np.asarray(probability, dtype=np.float64)
    eps = np.finfo(np.float64).eps
    p = np.clip(p, np.finfo(np.float64).tiny, 1.0 - eps)
    shifted_logit = np.log(p) - np.log1p(-p) + np.log(float(factor))

    # Stable sigmoid: avoid overflow for tiny cell-month probabilities.
    out = np.empty_like(shifted_logit)
    positive = shifted_logit >= 0.0
    out[positive] = 1.0 / (1.0 + np.exp(-shifted_logit[positive]))
    exp_logit = np.exp(shifted_logit[~positive])
    out[~positive] = exp_logit / (1.0 + exp_logit)
    return out.astype(np.float32)


@dataclass
class ModelBundle:
    ignition: IgnitionBundle
    temporal: TemporalBundle
    meta: dict[str, Any] = field(default_factory=dict)

    def ignition_for_grid(self, grid: GridState, timestamp_utc: str | None = None) -> np.ndarray:
        # Always enrich the base frame. Older bundles may use only columns that
        # exist in feature_frame_from_grid(), but those columns still need the
        # matching wide-raster derivations (notably distance to water) rather
        # than values calculated from the clipped 64x64 simulation window.
        df = add_grid_yearly_features(
            feature_frame_from_grid(grid), grid, timestamp_utc=timestamp_utc)
        missing = set(self.ignition.feature_cols).difference(df.columns)
        if missing:
            raise ValueError(f"inference feature frame missing model columns: {sorted(missing)}")
        p = self.ignition.predict_proba(df)
        return p.reshape(grid.shape).astype(np.float32)

    def danger_for_weather(self, weather: Sequence[Weather], ts: str | None = None) -> float:
        return self.temporal.danger_from_weather(weather, ts)

    def scaled_ignition(self, grid: GridState, weather: Sequence[Weather]) -> tuple[np.ndarray, float]:
        """Scale priors by today's danger RELATIVE TO CLIMATOLOGY in log-odds space.

        p' = sigmoid(logit(p) + log(factor)), factor in [0.2, 5]. A fire-season day
        therefore shifts probabilities without pushing the grid mean to ~1.
        """
        timestamp = weather[0].timestamp_utc if len(weather) else None
        p = self.ignition_for_grid(grid, timestamp)
        danger = self.danger_for_weather(weather, timestamp)
        factor = self.temporal.scale_factor(danger)
        return _scale_probabilities_by_factor(p, factor), factor


def save_bundle(bundle: ModelBundle, out_dir: Path = ARTIFACT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if bundle.ignition.model_type == "lightgbm":
        if bundle.ignition.booster is None:
            raise ValueError("cannot save LightGBM artifact without a booster")
        bundle.ignition.booster.save_model(str(out_dir / IGN_FILE))
    bundle.temporal.booster.save_model(str(out_dir / TMP_FILE))
    payload = dict(
        ign_model_type=bundle.ignition.model_type,
        ign_logistic_model=bundle.ignition.logistic_model,
        ign_calibrator=bundle.ignition.calibrator,
        ign_feature_cols=list(bundle.ignition.feature_cols),
        ign_neg_per_pos=bundle.ignition.neg_per_pos,
        ign_neg_ratio_log=bundle.ignition.neg_ratio_log,
        ign_block_size=bundle.ignition.block_size,
        ign_metrics=bundle.ignition.metrics,
        ign_calibration_curve=bundle.ignition.calibration_curve,
        ign_importance=bundle.ignition.importance,
        base_rate=bundle.temporal.base_rate,
        mean_daily_danger=bundle.temporal.mean_daily_danger,
        median_soil=bundle.temporal.median_soil,
        median_days_since_rain=bundle.temporal.median_days_since_rain,
        temporal_metrics=bundle.temporal.metrics,
        temporal_folds=bundle.temporal.folds,
        temporal_importance=bundle.temporal.importance,
        meta=bundle.meta,
    )
    path = out_dir / BUNDLE_FILE
    with path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_bundle(out_dir: Path = ARTIFACT_DIR) -> ModelBundle | None:
    path = out_dir / BUNDLE_FILE
    if not path.exists():
        return None
    with path.open("rb") as f:
        d = pickle.load(f)
    ign_model_type = str(d.get("ign_model_type", "lightgbm"))
    booster = (lgb.Booster(model_file=str(out_dir / IGN_FILE))
               if ign_model_type == "lightgbm" else None)
    ign = IgnitionBundle(
        booster=booster,
        feature_cols=tuple(d.get("ign_feature_cols", FEATURE_COLS)),
        calibrator=d.get("ign_calibrator"),
        neg_per_pos=d.get("ign_neg_per_pos"),
        neg_ratio_log=d.get("ign_neg_ratio_log", {}),
        block_size=int(d.get("ign_block_size", 16)),
        metrics=d.get("ign_metrics", {}),
        calibration_curve=d.get("ign_calibration_curve", []),
        importance=d.get("ign_importance", {}),
        model_type=ign_model_type,
        logistic_model=d.get("ign_logistic_model"),
    )
    tmp = TemporalBundle(
        booster=lgb.Booster(model_file=str(out_dir / TMP_FILE)),
        base_rate=float(d.get("base_rate", 0.1)),
        mean_daily_danger=float(d.get("mean_daily_danger", d.get("base_rate", 0.1))),
        median_soil=float(d.get("median_soil", 0.35)),
        median_days_since_rain=float(d.get("median_days_since_rain", 3.0)),
        metrics=d.get("temporal_metrics", {}),
        folds=d.get("temporal_folds", []),
        importance=d.get("temporal_importance", {}),
    )
    return ModelBundle(ignition=ign, temporal=tmp, meta=d.get("meta", {}))
