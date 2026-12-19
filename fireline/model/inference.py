"""Inference API: ``predict(grid, weather) -> RiskMaps`` (the ModelAPI contract)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from fireline.contracts import GridState, RiskMaps, Weather
from fireline.model.bundle import ARTIFACT_DIR, ModelBundle, load_bundle
from fireline.model.report import top_zones, vulnerability
from fireline.model.spread import monte_carlo_burn_prob

_CACHE: dict[str, ModelBundle | None] = {}


def clear_model_cache() -> None:
    _CACHE.clear()


def load_model(path: Path = ARTIFACT_DIR) -> ModelBundle | None:
    key = str(path)
    if key not in _CACHE:
        _CACHE[key] = load_bundle(path)
    return _CACHE[key]


def predict(
    grid: GridState, weather: Sequence[Weather], *, seed: int = 0,
    model_path: Path = ARTIFACT_DIR, n_seeds: int = 8,
) -> RiskMaps:
    """Ignition probability, 1/3/6 h burn probabilities, vulnerability, top zones.

    Falls back to the grid's prior ignition_prob if no trained artifact exists,
    so the sim/eval pipeline is never blocked by a missing model file.
    """
    bundle = load_model(model_path)
    if bundle is not None:
        ignition, factor = bundle.scaled_ignition(grid, weather)
        danger = bundle.danger_for_weather(weather, weather[0].timestamp_utc if len(weather) else None)
    else:
        ignition = np.clip(np.asarray(grid.ignition_prob, dtype=np.float32), 0, 1)
        factor, danger = 1.0, float("nan")

    maps, mc_meta = monte_carlo_burn_prob(
        grid, weather, ignition, seed=seed, n_seeds=n_seeds,
        horizons=(6, 18, 36),
    )
    vuln = vulnerability(maps[36], grid.value)
    zones = top_zones(vuln, grid)
    return RiskMaps(
        ignition_prob=ignition.astype(np.float32),
        burn_prob_1h=maps[6].astype(np.float32),
        burn_prob_3h=maps[18].astype(np.float32),
        burn_prob_6h=maps[36].astype(np.float32),
        vulnerability=vuln.astype(np.float32),
        top_zones=zones,
    )


def predict_meta(*, model_path: Path = ARTIFACT_DIR) -> dict[str, Any]:
    b = load_model(model_path)
    if b is None:
        return {"model": "prior_fallback"}
    return {"model": "trained", "source": b.meta.get("source"),
            "seed": b.meta.get("seed"),
            "ign_metrics": b.ignition.metrics, "temporal_metrics": b.temporal.metrics}
