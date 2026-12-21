"""Probabilistic scores for Blackout targets (Brier, log loss, AUC) on burnable cells."""
from __future__ import annotations

import numpy as np

from fireline.blackout.contract import TARGETS

EPS = 1e-4


def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank AUC (ties averaged); NaN when only one class is present."""
    y = np.asarray(y).astype(bool).ravel()
    p = np.asarray(p, float).ravel()
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), float)
    sp = p[order]
    i = 0
    while i < len(sp):           # average ranks over ties
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def score_one(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, float).ravel()
    p = np.clip(np.asarray(p, float).ravel(), EPS, 1 - EPS)
    return {"brier": float(np.mean((p - y) ** 2)),
            "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "auc": auc(y, p), "n": int(len(y)), "positives": int(y.sum())}


def score_checkpoint(pred: dict[str, np.ndarray], truth: dict[str, np.ndarray],
                     burnable: np.ndarray) -> dict[str, dict[str, float]]:
    """pred/truth: {target: (64,64)}; scored on burnable cells only."""
    m = np.asarray(burnable, bool)
    return {t: score_one(truth[t][m], pred[t][m]) for t in TARGETS}


def truth_grids(truth_df, cutoff: int) -> dict[str, np.ndarray]:
    """calibration truth rows (x, y, ...) at one cutoff -> {target: (64,64)} + 'burnable'."""
    from fireline.blackout.contract import N, TRUTH_COLS
    rows = truth_df[truth_df["cutoff_step"] == cutoff]
    out: dict[str, np.ndarray] = {}
    for target, col in {**TRUTH_COLS, "burnable": "burnable"}.items():
        g = np.zeros((N, N), np.float32)
        g[rows["y"].to_numpy(), rows["x"].to_numpy()] = rows[col].to_numpy()
        out[target] = g
    return out
