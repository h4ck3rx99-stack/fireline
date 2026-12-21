"""THE BLACKOUT — shared contract (LEAD ONLY). Every Blackout module codes against this file.

Task: for BLIND01/BLIND02 at cutoff steps 18/30/42/54/66 output per cell
p_burning_now, p_affected_now, p_new_affected_3 (30 min), p_new_affected_6 (60 min).
CAL01 has truth at the same cutoffs (development only, leave-one-checkpoint-out).

HARD RULE: at cutoff c only packets with available_step <= c may be used (thermal AND weather).
All packet access goes through `available()` below. Never filter on event_step alone.

Ownership (one module each; do not edit other owners' files):
  data    fireline/data/blackout.py        load_blackout(), wind_field()
  ml      fireline/model/blackout_ml.py    SpreadKernel, SensorModel, Calibrator
  physics fireline/sim/particle_filter.py  ParticleFilter (estimate + forecast)
  lead    fireline/blackout/*              pipeline, scoring, containment, outputs, CLI
  design  web/ + fireline/api (blackout route)  Blackout tab reading DASHBOARD JSON below
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd

N = 64
CELL_M = 100.0
DT_MIN = 10
UNBURNT, BURNING, BURNT = 0, 1, 2          # hidden per-cell state; "affected" = BURNING or BURNT
TARGETS = ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6")
TRUTH_COLS = {"p_burning_now": "burning_now", "p_affected_now": "affected_now",
              "p_new_affected_3": "new_affected_3", "p_new_affected_6": "new_affected_6"}
LAND_COVER = ("forest", "grass", "shrub", "rock")   # rock is non-burnable


def cell_xy(cell_id: str) -> tuple[int, int]:
    """'C2015' -> (x=31, y=31). Index = y*64 + x; x_m = x*100, y_m = y*100."""
    i = int(str(cell_id).lstrip("C"))
    return i % N, i // N


def cell_id(x: int, y: int) -> str:
    return f"C{y * N + x:04d}"


# ----------------------------------------------------------------------------- data shapes
@dataclass
class Terrain:
    """All arrays (64, 64), indexed [y, x]. Cleaned: elevation in metres, no -999/NaN left."""
    elevation_m: np.ndarray
    slope_deg: np.ndarray
    aspect_deg: np.ndarray
    fuel_density: np.ndarray       # 0..1
    fuel_moisture: np.ndarray      # 0..1
    land_cover: np.ndarray         # int index into LAND_COVER
    burnable: np.ndarray           # bool, False for rock


@dataclass
class Resource:
    unit_id: str
    start_xy: tuple[int, int]
    speed_m_per_min: float
    capacity_cells: int
    cooldown_min: float


# Canonical cleaned packet columns (exact names; one row per unique packet_id).
THERMAL_COLS = ["scenario_id", "packet_id", "source_id", "x", "y", "event_step",
                "available_step", "value", "quality_hint"]       # value: fraction, clipped 0..1
WEATHER_COLS = ["scenario_id", "packet_id", "station_id", "x_m", "y_m", "event_step",
                "available_step", "wind_speed_ms", "wind_from_deg", "temp_c", "rh_pct"]
# wind_from_deg in [0, 360) or NaN when invalid (e.g. 400); wind_speed_ms NaN when unknown.


@dataclass
class BlackoutData:
    terrain: Terrain
    resources: list[Resource]
    thermal: pd.DataFrame          # THERMAL_COLS, all scenarios
    weather: pd.DataFrame          # WEATHER_COLS, all scenarios
    climatology: pd.DataFrame      # core_reference/weather.csv cleaned: station_id, hour, x_m, y_m,
                                   #   wind_speed_ms, wind_from_deg, temp_c, rh_pct
    checkpoints: pd.DataFrame      # scenario_id, cutoff_step, horizons
    catalog: pd.DataFrame          # scenario_id, split, initial_step, last_truth_step, ignition_xy
    truth: pd.DataFrame            # CAL01 only: scenario_id, cutoff_step, x, y, burning_now,
                                   #   affected_now, new_affected_3, new_affected_6, burnable
    transitions: pd.DataFrame      # fuel_density, moisture, slope_deg, wind_toward_target_ms,
                                   #   distance_m, ignited_next_step (NaN rows dropped)
    cleaning_report: dict[str, Any] = field(default_factory=dict)   # {fix_name: count, ...}


def available(df: pd.DataFrame, scenario_id: str, cutoff: int) -> pd.DataFrame:
    """THE hard rule. Packets of one scenario that have ARRIVED by `cutoff`."""
    out = df[(df["scenario_id"] == scenario_id) & (df["available_step"] <= cutoff)]
    assert out["available_step"].max() <= cutoff if len(out) else True
    return out


@dataclass
class WindField:
    speed_ms: np.ndarray           # (64, 64)
    from_deg: np.ndarray           # (64, 64), meteorological: direction wind blows FROM


# ----------------------------------------------------------------------------- signatures
class LoadBlackout(Protocol):      # data: fireline.data.blackout.load_blackout
    def __call__(self, raw_dir: str = "data/raw_twist") -> BlackoutData: ...


class WindFieldFn(Protocol):       # data: fireline.data.blackout.wind_field
    def __call__(self, weather_available: pd.DataFrame, step: int) -> WindField:
        """Spatial interpolation (e.g. IDW) of each station's latest packet with
        event_step <= step, using ONLY the rows passed in (already filtered by available())."""
        ...


class SpreadKernel(Protocol):      # ml: fit on transitions, calibrated probabilities
    def fit(self, transitions: pd.DataFrame) -> "SpreadKernel": ...
    def p_ignite(self, fuel_density: np.ndarray, moisture: np.ndarray, slope_deg: np.ndarray,
                 wind_toward_target_ms: np.ndarray, distance_m: np.ndarray) -> np.ndarray:
        """Vectorised P(neighbour ignites next step | one burning source). Same feature
        definitions as historical_transitions.csv (slope_deg signed, uphill source->target
        positive; wind_toward_target_ms = wind component along source->target)."""
        ...


class SensorModel(Protocol):       # ml: per-source likelihoods with age decay
    def fit(self, data: BlackoutData, exclude_cutoffs: tuple[int, ...] = ()) -> "SensorModel":
        """Learn on CAL01 only, never using truth at exclude_cutoffs (leave-one-checkpoint-out)."""
        ...
    def loglik(self, packets: pd.DataFrame, now_step: int) -> np.ndarray:
        """(n_packets, 3) log P(reading | cell state at the packet's event_step) for
        [UNBURNT, BURNING, BURNT]; packet age = now_step - event_step may widen/flatten it."""
        ...


class Calibrator(Protocol):        # ml: per-target probability calibration
    def fit(self, raw: dict[str, np.ndarray], truth: dict[str, np.ndarray]) -> "Calibrator": ...
    def apply(self, raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]: ...


@dataclass
class Posterior:
    cutoff: int
    states: np.ndarray             # (P, 64, 64) uint8 UNBURNT/BURNING/BURNT at cutoff
    burn_age: np.ndarray           # (P, 64, 64) int16 steps since ignition (-1 if unburnt)
    weights: np.ndarray            # (P,) normalised
    diagnostics: dict[str, Any] = field(default_factory=dict)  # ESS per step, resample count, ...


class ParticleFilterAPI(Protocol):  # physics: fireline.sim.particle_filter.ParticleFilter
    def __init__(self, terrain: Terrain, kernel: SpreadKernel, sensor: SensorModel,
                 ignition_xy: tuple[int, int], n_particles: int = 300, seed: int = 0): ...
    def run(self, thermal_available: pd.DataFrame, weather_available: pd.DataFrame,
            cutoff: int) -> Posterior:
        """Step 0..cutoff with the kernel + assimilated wind; reweight/resample with thermal
        packets as they become usable. Inputs are ALREADY filtered by available(…, cutoff)."""
        ...
    def forecast(self, post: Posterior, weather_available: pd.DataFrame,
                 horizons: tuple[int, ...] = (3, 6), seed: int = 0) -> dict[str, np.ndarray]:
        """Roll posterior particles forward (hold last wind + direction noise).
        Returns {TARGETS[i]: (64, 64) float32 in 0..1}. Non-burnable cells -> 0."""
        ...


# ----------------------------------------------------------------------------- outputs
PREDICTION_COLS = ["scenario_id", "cutoff_step", "cell_id", *TARGETS]
# outputs/blackout/predictions_BLIND01.csv, predictions_BLIND02.csv (+ predictions_CAL01.csv LOCO)

# outputs/blackout/dashboard_<scenario>.json  (design consumes; lead produces)
DASHBOARD_SCHEMA = {
    "scenario_id": "str",
    "terrain": {"burnable": "64x64 0/1", "elevation_m": "64x64", "land_cover": "64x64 int"},
    "units": [{"unit_id": "str", "x": "int", "y": "int"}],
    "checkpoints": [{
        "cutoff_step": "int",
        "packets": [{"x": "int", "y": "int", "source_id": "str", "value": "0..1",
                     "age_steps": "int", "weight": "0..1 trust used by the filter"}],
        "wind": {"speed_ms": "float", "from_deg": "float"},   # domain mean at cutoff
        "p_burning_now": "64x64", "p_affected_now": "64x64",
        "p_new_affected_3": "64x64", "p_new_affected_6": "64x64",
        "uncertainty": "64x64 (particle std of affected)",
        "plan": {"optimised": [{"unit_id": "str", "action": "str", "x": "int", "y": "int"}],
                 "greedy": "same"},
    }],
    "scores": "CAL01 only: {target: {cutoff: {brier, logloss, auc}}}",
    "containment": {"greedy": "metrics dict", "optimised": "metrics dict"},
}
