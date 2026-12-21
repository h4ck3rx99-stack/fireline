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


CAP_TARGETS = ("p_new_affected_3", "p_new_affected_6")
CAP_EDGES = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


class TailCap:
    """Recalibrate the unsupported top tail of the forecast targets (fitted LOCO only).

    On the training checkpoints' calibrated predictions: `edge` = the highest of CAP_EDGES with
    >= min_n cells at or above it; predictions above `edge` are replaced by the observed rate of
    training cells above `edge` (or clipped to `edge` if there are none)."""

    def __init__(self, min_n: int = 50):
        self.min_n = min_n
        self.params: dict[str, tuple[float, float]] = {}

    def fit(self, preds: list[dict], truths: list[dict], mask: np.ndarray) -> "TailCap":
        for t in CAP_TARGETS:
            p = np.concatenate([q[t][mask] for q in preds])
            y = np.concatenate([tr[t][mask] for tr in truths])
            edge = max([e for e in CAP_EDGES if (p >= e).sum() >= self.min_n], default=0.3)
            above = p > edge
            rate = float(y[above].mean()) if above.any() else edge
            # ceiling: highest observed frequency among well-populated (n >= min_n) bins on the
            # training checkpoints; nothing may be predicted above what was ever observed there
            bins = np.array([0, .02, .05, .1, .2, .3, .4, .5, .7, 1.0001])
            idx = np.clip(np.digitize(p, bins) - 1, 0, len(bins) - 2)
            obs = [float(y[idx == b].mean()) for b in range(len(bins) - 1)
                   if (idx == b).sum() >= self.min_n]
            ceiling = max(obs) if obs else 1.0
            self.params[t] = (edge, rate, ceiling)
        return self

    def apply(self, pred: dict) -> dict:
        out = dict(pred)
        for t, (edge, rate, ceiling) in self.params.items():
            q = np.where(pred[t] > edge, rate, pred[t])
            out[t] = np.minimum(q, ceiling).astype(np.float32)
        return out
