"""FIRELINE shared contracts. LEAD ONLY: workers import from here, never edit.

Conventions (read once, rely on everywhere):
- Grid arrays are shape (N, N) = (64, 64), indexed [row, col] = [y, x].
  Row 0 is the NORTH edge, col 0 is the WEST edge. Cell = 100 m. x = col, y = row.
- Angles are degrees clockwise from north. wind_dir_deg = direction wind blows FROM
  (meteorological). Aspect = direction the slope faces (downhill direction).
- Time: one sim step = 10 min. All timestamps are UTC inside the code; convert IST at ingest.
- Units: SI. Wind m/s, temp degC, RH %, rain mm per step, elevation m.
- Every function that uses randomness takes `seed: int` or `rng: np.random.Generator`.
- Dataset column names NEVER appear outside fireline/data/ (they live in config/schema.yaml).
  The canonical names below are the only names other modules use.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import IntEnum, Enum
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np

# ---------------------------------------------------------------- constants
GRID_N = 64
CELL_M = 100.0
DIAG_M = CELL_M * np.sqrt(2.0)
DT_MIN = 10
CELL_HA = CELL_M * CELL_M / 10_000.0  # 1 ha per cell

# 8-neighbour offsets (drow, dcol) and their bearing (deg clockwise from north) and distance (m).
NEIGHBOURS: tuple[tuple[int, int], ...] = (
    (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1),
)
NEIGHBOUR_BEARING_DEG: tuple[float, ...] = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
NEIGHBOUR_DIST_M: tuple[float, ...] = tuple(DIAG_M if dr and dc else CELL_M for dr, dc in NEIGHBOURS)


class CellState(IntEnum):
    UNBURNT = 0
    BURNING = 1
    BURNT = 2
    SUPPRESSED = 3  # firebreak / suppressed: never burns


# Canonical fuel classes (data agent maps the dataset's land cover onto these).
class FuelClass(IntEnum):
    NONE = 0      # water, built, bare, snow -> not burnable
    GRASS = 1
    SHRUB = 2
    TREE = 3
    CROP = 4
    WETLAND = 5


# ---------------------------------------------------------------- grid
GRID_FLOAT_FIELDS = (
    "elevation_m", "slope_deg", "aspect_deg", "fuel_density", "fuel_moisture", "ignition_prob",
)


@dataclass
class GridState:
    """Canonical 64x64 world. Float arrays are float32; `burnable` bool; `state`, `fuel_class`
    and `burn_steps_left` int8/int16. Optional layers default to zeros/ones so consumers can
    rely on them existing."""
    elevation_m: np.ndarray
    slope_deg: np.ndarray
    aspect_deg: np.ndarray
    fuel_density: np.ndarray          # 0..1
    fuel_moisture: np.ndarray         # 0..1 (1 = saturated)
    burnable: np.ndarray              # bool
    state: np.ndarray                 # CellState values, int8
    ignition_prob: np.ndarray         # 0..1, from the ML model (uniform prior until it lands)
    fuel_class: np.ndarray | None = None      # FuelClass values, int8
    burn_steps_left: np.ndarray | None = None  # int16, steps a BURNING cell keeps burning
    wetness: np.ndarray | None = None          # 0..1 extra moisture from wet_line; decays in sim
    value: np.ndarray | None = None            # 0..1 exposure/asset value (priority layer)
    travel_cost: np.ndarray | None = None      # >=1 multiplier for unit movement (roads < 1 ok)
    lat: np.ndarray | None = None
    lon: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        n = self.elevation_m.shape
        z = lambda dt: np.zeros(n, dtype=dt)  # noqa: E731
        if self.fuel_class is None:
            self.fuel_class = np.where(self.burnable, FuelClass.GRASS, FuelClass.NONE).astype(np.int8)
        if self.burn_steps_left is None:
            self.burn_steps_left = z(np.int16)
        if self.wetness is None:
            self.wetness = z(np.float32)
        if self.value is None:
            self.value = self.fuel_density.astype(np.float32).copy()
        if self.travel_cost is None:
            self.travel_cost = np.ones(n, dtype=np.float32)

    @property
    def shape(self) -> tuple[int, int]:
        return self.elevation_m.shape  # type: ignore[return-value]

    def copy(self) -> "GridState":
        kw = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in self.__dict__.items()}
        kw["meta"] = dict(self.meta)
        return GridState(**kw)

    def validate(self) -> None:
        """Raise ValueError if the grid breaks the contract. Call it in your tests."""
        shp = self.shape
        for k, v in self.__dict__.items():
            if isinstance(v, np.ndarray) and v.shape != shp:
                raise ValueError(f"{k} has shape {v.shape}, expected {shp}")
        for k in GRID_FLOAT_FIELDS:
            a = getattr(self, k)
            if a.dtype != np.float32:
                raise ValueError(f"{k} dtype {a.dtype}, expected float32")
            if not np.isfinite(a).all():
                raise ValueError(f"{k} contains NaN/inf")
        for k in ("fuel_density", "fuel_moisture", "ignition_prob", "wetness", "value"):
            a = getattr(self, k)
            if a.min() < 0 or a.max() > 1:
                raise ValueError(f"{k} outside [0,1]")
        if self.burnable.dtype != np.bool_:
            raise ValueError("burnable must be bool")
        if not np.isin(self.state, list(CellState)).all():
            raise ValueError("state has values outside CellState")
        if (self.state[~self.burnable] == CellState.BURNING).any():
            raise ValueError("non-burnable cell is burning")


# ---------------------------------------------------------------- weather
@dataclass(frozen=True)
class Weather:
    """Weather for ONE 10-min step."""
    wind_speed_ms: float
    wind_dir_deg: float   # FROM, 0..360
    temp_c: float
    rh_pct: float
    rain_mm: float = 0.0
    t_min: int = 0        # minutes since the start of the scenario
    timestamp_utc: str | None = None  # ISO string when known

    @property
    def wind_to_deg(self) -> float:
        return (self.wind_dir_deg + 180.0) % 360.0

    def with_overrides(self, **kw: Any) -> "Weather":
        return replace(self, **kw)


WeatherSeries = Sequence[Weather]

# Canonical FIRMS-style detection table (data agent output; ML + calibration input).
FIRE_COLUMNS = ("time_utc", "lat", "lon", "row", "col", "in_grid", "confidence", "frp", "source")
# confidence is 0..1 (VIIRS l/n/h -> 0.3/0.6/0.9); row/col = -1 when outside the grid.

# Canonical per-cell feature table (data/features.py output; model/ input). One row per cell
# (row, col) and optionally per date. Extra columns are allowed; these must exist.
FEATURE_COLUMNS = (
    "row", "col", "elevation_m", "slope_deg", "aspect_sin", "aspect_cos", "fuel_class",
    "fuel_density", "fuel_moisture", "dryness_index", "wind_upslope_align",
    "dist_to_past_fire_m", "hist_burn_freq", "dist_to_water_m",
)


# ---------------------------------------------------------------- units & actions
class ActionKind(str, Enum):
    IDLE = "idle"
    MOVE = "move"
    WET_LINE = "wet_line"            # cell wetness -> 1, ignition drops
    FIREBREAK = "firebreak"          # cell state -> SUPPRESSED
    DIRECT_ATTACK = "direct_attack"  # BURNING -> BURNT early
    REFILL = "refill"


@dataclass(frozen=True)
class UnitType:
    name: str
    speed_cells_per_step: float
    capacity: int                 # actions before refill
    action_cost: float            # resource cost per action (for resources_used)
    cooldown_steps: int           # steps after an action before the next one
    can_enter_slope_max: float    # degrees
    actions: tuple[ActionKind, ...] = (ActionKind.MOVE, ActionKind.WET_LINE, ActionKind.REFILL)
    reach_cells: int = 1          # Chebyshev distance at which it can act on a cell


DEFAULT_UNIT_TYPES: dict[str, UnitType] = {
    "ground_crew": UnitType("ground_crew", 1.0, 6, 1.0, 1, 35.0,
                            (ActionKind.MOVE, ActionKind.FIREBREAK, ActionKind.DIRECT_ATTACK, ActionKind.REFILL)),
    "engine": UnitType("engine", 3.0, 4, 2.0, 1, 20.0,
                       (ActionKind.MOVE, ActionKind.WET_LINE, ActionKind.DIRECT_ATTACK, ActionKind.REFILL)),
    "dozer": UnitType("dozer", 1.5, 10, 3.0, 0, 25.0,
                      (ActionKind.MOVE, ActionKind.FIREBREAK, ActionKind.REFILL)),
    "air_tanker": UnitType("air_tanker", 12.0, 1, 10.0, 6, 90.0,
                           (ActionKind.MOVE, ActionKind.WET_LINE, ActionKind.DIRECT_ATTACK, ActionKind.REFILL),
                           reach_cells=2),
}


@dataclass
class Unit:
    id: str
    type: str                  # key into the UnitType table
    x: int                     # col
    y: int                     # row
    capacity_left: int
    cooldown_left: int = 0
    travel_m: float = 0.0
    resources_used: float = 0.0
    base: tuple[int, int] | None = None  # (x, y) refill point
    action: ActionKind = ActionKind.IDLE


@dataclass(frozen=True)
class Action:
    unit_id: str
    kind: ActionKind
    target: tuple[int, int]           # (x, y) cell acted on or moved toward
    path: tuple[tuple[int, int], ...] = ()  # (x, y) cells for MOVE
    priority: float = 0.0
    reason: str = ""                  # short rationale (fed to the copilot)


# ---------------------------------------------------------------- results & replay
METRIC_KEYS = (
    "burned_area_ha", "containment_time_min", "resources_used", "total_travel_km",
    "cells_saved_high_risk",
)
SCENARIOS = ("no_intervention", "baseline_greedy", "optimised")


@dataclass
class Frame:
    t: int                         # minutes since start
    state: np.ndarray              # int8 (N, N)
    units: list[dict[str, Any]]    # [{id, type, x, y, action}]
    risk: np.ndarray | None = None  # float32 (N, N), optional per frame


@dataclass
class RunResult:
    run_id: str
    scenario: str
    seed: int
    frames: list[Frame]
    metrics: dict[str, float]      # keys from METRIC_KEYS (+ extras allowed)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class RiskMaps:
    """model.predict output. All float32 (N, N) in 0..1."""
    ignition_prob: np.ndarray
    burn_prob_1h: np.ndarray
    burn_prob_3h: np.ndarray
    burn_prob_6h: np.ndarray
    vulnerability: np.ndarray       # burn prob x value
    top_zones: list[dict[str, Any]] = field(default_factory=list)  # [{row, col, radius, score}]


# ---------------------------------------------------------------- module interfaces
# Each module implements these names. Signatures are the contract; bodies live in the module.

# hooks for sim.run: called every step BEFORE spread; may mutate and must return the grid.
StepHook = Callable[[int, GridState, Weather], GridState]


class DataAPI(Protocol):  # fireline.data.ingest
    def load_world(self, raw_dir: Path, schema_path: Path | None = None) -> GridState: ...
    def load_weather(self, raw_dir: Path, schema_path: Path | None = None,
                     start_utc: str | None = None, n_steps: int | None = None) -> list[Weather]: ...
    def load_fires(self, raw_dir: Path, schema_path: Path | None = None) -> "Any": ...  # pd.DataFrame[FIRE_COLUMNS]
    def build_features(self, grid: GridState, fires: "Any", weather: Sequence[Weather]) -> "Any": ...  # pd.DataFrame[FEATURE_COLUMNS]


class SimAPI(Protocol):  # fireline.sim.engine
    def step(self, grid: GridState, weather: Weather, rng: np.random.Generator,
             params: dict[str, float] | None = None) -> GridState: ...
    def run(self, grid: GridState, weather_series: WeatherSeries, n_steps: int, seed: int,
            hooks: StepHook | Sequence[StepHook] | None = None,
            params: dict[str, float] | None = None) -> list[np.ndarray]: ...  # state per step, len n_steps+1


class ModelAPI(Protocol):  # fireline.model
    def predict(self, grid: GridState, weather: WeatherSeries) -> RiskMaps: ...


class Policy(Protocol):  # fireline.agents
    name: str
    def plan(self, t: int, grid: GridState, weather: Weather, units: list[Unit],
             unit_types: dict[str, UnitType]) -> list[Action]: ...


def frame_to_json(f: Frame) -> dict[str, Any]:
    d: dict[str, Any] = {"t": f.t, "state": f.state.astype(int).tolist(), "units": f.units}
    d["risk"] = None if f.risk is None else np.round(f.risk, 3).tolist()
    return d


def grid_static_to_json(g: GridState) -> dict[str, Any]:
    r = lambda a, k=2: np.round(a.astype(float), k).tolist()  # noqa: E731
    return {
        "n": int(g.shape[0]), "cell_m": CELL_M,
        "elevation_m": r(g.elevation_m, 1), "slope_deg": r(g.slope_deg, 1),
        "fuel_class": g.fuel_class.astype(int).tolist(), "fuel_density": r(g.fuel_density),
        "burnable": g.burnable.astype(int).tolist(), "value": r(g.value),
        "ignition_prob": r(g.ignition_prob, 3),
    }


def replay_to_json(meta: dict[str, Any], grid: GridState, result: RunResult) -> dict[str, Any]:
    """The UI contract: runs/<run_id>/replay.json."""
    return {
        "meta": {"run_id": result.run_id, "scenario": result.scenario, "seed": result.seed,
                 "dt_min": DT_MIN, **meta, **result.meta},
        "grid_static": grid_static_to_json(grid),
        "frames": [frame_to_json(f) for f in result.frames],
        "metrics": result.metrics,
    }
