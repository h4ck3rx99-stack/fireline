"""Persistence for the two trained models (LightGBM boosters stored as text)."""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd

from fireline.contracts import GridState, Weather
from fireline.model.ignition import FEATURE_COLS, IgnitionBundle, calibrate
from fireline.model.loader import feature_frame_from_grid
from fireline.model.temporal import TemporalBundle

ARTIFACT_DIR = Path("runs/model_artifacts")
BUNDLE_FILE = "bundle.pkl"
IGN_FILE = "ignition_lgb.txt"
TMP_FILE = "temporal_lgb.txt"


@dataclass
class ModelBundle:
    ignition: IgnitionBundle
    temporal: TemporalBundle
    meta: dict[str, Any] = field(default_factory=dict)

    def ignition_for_grid(self, grid: GridState) -> np.ndarray:
        df = feature_frame_from_grid(grid)
        X = df[list(self.ignition.feature_cols)].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
        X = np.nan_to_num(X, nan=-999.0, posinf=-999.0, neginf=-999.0)
        p = calibrate(self.ignition.calibrator, self.ignition.booster.predict(X))
        return p.reshape(grid.shape).astype(np.float32)

    def danger_for_weather(self, weather: Sequence[Weather], ts: str | None = None) -> float:
        return self.temporal.danger_from_weather(weather, ts)

    def scaled_ignition(self, grid: GridState, weather: Sequence[Weather]) -> tuple[np.ndarray, float]:
        """Scale priors by today's danger RELATIVE TO CLIMATOLOGY in log-odds space.

        p' = sigmoid(logit(p) + log(factor)), factor in [0.2, 5]. A fire-season day
        therefore shifts probabilities without pushing the grid mean to ~1.
        """
        p = np.clip(self.ignition_for_grid(grid), 1e-4, 1 - 1e-4).astype(np.float64)
        danger = self.danger_for_weather(weather, weather[0].timestamp_utc if len(weather) else None)
        factor = self.temporal.scale_factor(danger)
        logit = np.log(p / (1.0 - p)) + np.log(factor)
        return (1.0 / (1.0 + np.exp(-logit))).astype(np.float32), factor


def save_bundle(bundle: ModelBundle, out_dir: Path = ARTIFACT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle.ignition.booster.save_model(str(out_dir / IGN_FILE))
    bundle.temporal.booster.save_model(str(out_dir / TMP_FILE))
    payload = dict(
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
    ign = IgnitionBundle(
        booster=lgb.Booster(model_file=str(out_dir / IGN_FILE)),
        feature_cols=tuple(d.get("ign_feature_cols", FEATURE_COLS)),
        calibrator=d.get("ign_calibrator"),
        neg_per_pos=d.get("ign_neg_per_pos"),
        neg_ratio_log=d.get("ign_neg_ratio_log", {}),
        block_size=int(d.get("ign_block_size", 16)),
        metrics=d.get("ign_metrics", {}),
        calibration_curve=d.get("ign_calibration_curve", []),
        importance=d.get("ign_importance", {}),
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
