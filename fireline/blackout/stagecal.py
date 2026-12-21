"""Stage-dependent calibration (lead).

Per target: logistic regression on [logit(p_raw), stage, logit(p_raw) * stage] where
stage = log(1 + expected affected cells at the cutoff) computed from the filter's OWN raw
p_affected_now (no truth). Fitted on the training checkpoints only (LOCO in the pipeline), so a
held-out first/last checkpoint (18 / 66) is an extrapolation in `stage` and is reported apart.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from fireline.blackout.contract import TARGETS

EPS = 1e-4


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def stage_of(raw: dict[str, np.ndarray], mask: np.ndarray) -> float:
    return float(np.log1p(raw["p_affected_now"][mask].sum()))


class StageCalibrator:
    def __init__(self, C: float = 1.0):
        self.C = C
        self.models: dict[str, LogisticRegression] = {}
        self.stage_range: tuple[float, float] | None = None

    @staticmethod
    def _X(p: np.ndarray, stage: float) -> np.ndarray:
        z = _logit(p)
        s = np.full_like(z, stage)
        return np.column_stack([z, s, z * s])

    def fit(self, raws: list[dict], truths: list[dict], mask: np.ndarray) -> "StageCalibrator":
        stages = [stage_of(r, mask) for r in raws]
        self.stage_range = (min(stages), max(stages))
        for t in TARGETS:
            X = np.vstack([self._X(r[t][mask], s) for r, s in zip(raws, stages)])
            y = np.concatenate([tr[t][mask] for tr in truths]).astype(int)
            m = LogisticRegression(C=self.C, max_iter=1000)
            m.fit(X, y)
            self.models[t] = m
        return self

    def apply(self, raw: dict, mask: np.ndarray) -> dict[str, np.ndarray]:
        s = stage_of(raw, mask)
        out = {}
        for t in TARGETS:
            g = np.zeros_like(raw[t], dtype=np.float32)
            g[mask] = np.clip(self.models[t].predict_proba(self._X(raw[t][mask], s))[:, 1],
                              EPS, 1 - EPS)
            out[t] = g
        return out

    def extrapolating(self, raw: dict, mask: np.ndarray) -> bool:
        s = stage_of(raw, mask)
        return self.stage_range is not None and not (self.stage_range[0] <= s <= self.stage_range[1])
