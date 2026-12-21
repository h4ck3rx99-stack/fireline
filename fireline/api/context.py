"""Builds copilot situation context via `fireline.agents.summary.situation_summary`."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from fireline.agents.summary import situation_summary
from fireline.api.storage import DEFAULT_RUNS_DIR, list_runs, load_replay
from fireline.contracts import (
    DEFAULT_UNIT_TYPES,
    Action,
    ActionKind,
    CellState,
    GridState,
    Unit,
    Weather,
)


def _safe_action_kind(value: Any) -> ActionKind:
    try:
        return ActionKind(str(value))
    except ValueError:
        return ActionKind.IDLE


def _labelled_wind(label: str) -> dict[str, Any]:
    """Nominal wind for a replay labelled 'steady' or 'wind_shift' (config/scenario.yaml)."""
    from fireline.eval.runner import load_yaml
    sc = load_yaml("scenario.yaml")
    w, ws = sc.get("weather") or {}, sc.get("wind_shift") or {}
    if w.get("source", "fixed") != "fixed":
        return {}
    out: dict[str, Any] = {"overrides": {k: w[k] for k in
                                         ("wind_speed_ms", "wind_dir_deg", "temp_c", "rh_pct") if k in w}}
    if label == "wind_shift" and ws:
        out.update(wind_shift_step=ws.get("at_step"), wind_shift_dir_deg=ws.get("wind_dir_deg", 45.0),
                   wind_shift_speed_ms=ws.get("wind_speed_ms"))
    return out


def _replay_frame_to_summary(replay: dict[str, Any], frame_idx: int) -> dict[str, Any]:
    """Convert a replay JSON + frame index into `situation_summary()` output."""
    frames = replay.get("frames") or []
    if not frames:
        return {
            "time_min": 0,
            "t_min": 0,
            "fire": {"burned_ha": 0.0, "burned_cells": 0, "burning_cells": 0, "growth_cells_since_previous_step": None},
            "weather": {"wind_speed_ms": 0.0, "wind_dir_from_deg": 0.0, "temp_c": 22.0, "rh_pct": 35.0, "rain_mm": 0.0},
            "top_risk_zones": [],
            "units": [],
            "assignments": [],
            "current_assignments": [],
            "warnings": [],
        }

    idx = max(0, min(len(frames) - 1, int(frame_idx)))
    fr = frames[idx]
    prev_fr = frames[idx - 1] if idx > 0 else None
    gs = replay.get("grid_static") or {}

    state_arr = np.asarray(fr["state"], dtype=np.int8)
    n = int(state_arr.shape[0])
    elev = np.asarray(gs.get("elevation_m", np.full((n, n), 2200.0)), dtype=np.float32)
    slope = np.asarray(gs.get("slope_deg", np.zeros((n, n))), dtype=np.float32)
    aspect = np.zeros((n, n), dtype=np.float32)
    fuel_density = np.clip(np.asarray(gs.get("fuel_density", np.ones((n, n)) * 0.5), dtype=np.float32), 0.0, 1.0)
    fuel_moisture = np.full((n, n), 0.2, dtype=np.float32)
    burnable = np.asarray(gs.get("burnable", np.ones((n, n))), dtype=bool)
    ignition_prob = np.clip(np.asarray(gs.get("ignition_prob", np.zeros((n, n))), dtype=np.float32), 0.0, 1.0)
    value = np.clip(np.asarray(gs.get("value", fuel_density), dtype=np.float32), 0.0, 1.0)

    grid = GridState(
        elevation_m=elev,
        slope_deg=slope,
        aspect_deg=aspect,
        fuel_density=fuel_density,
        fuel_moisture=fuel_moisture,
        burnable=burnable,
        state=state_arr,
        ignition_prob=ignition_prob,
        value=value,
    )

    # Latest available risk map up to idx
    risk_arr: np.ndarray | None = None
    for j in range(idx, -1, -1):
        if frames[j].get("risk") is not None:
            risk_arr = np.asarray(frames[j]["risk"], dtype=np.float32)
            break

    # Weather for current frame
    meta = replay.get("meta") or {}
    w_series = meta.get("weather")
    # meta.weather may be a scenario label (e.g. "steady") rather than a per-frame series.
    if not isinstance(w_series, list):
        w_series = []
    if idx < len(w_series) and isinstance(w_series[idx], dict):
        w_d = w_series[idx]
    else:
        if isinstance(meta.get("weather"), str):
            # Evaluation replays only store the scenario label; its wind is in scenario.yaml.
            meta = {**_labelled_wind(meta["weather"]), **meta}
        shift_step = meta.get("wind_shift_step")
        shifted = isinstance(shift_step, int) and idx >= shift_step
        ov = meta.get("overrides") or {}
        w_d = {
            "wind_speed_ms": meta.get("wind_shift_speed_ms") if shifted and meta.get("wind_shift_speed_ms") is not None else ov.get("wind_speed_ms", 6.0),
            "wind_dir_deg": meta.get("wind_shift_dir_deg", 45.0) if shifted else ov.get("wind_dir_deg", 270.0),
            "temp_c": ov.get("temp_c", 24.0),
            "rh_pct": ov.get("rh_pct", 30.0),
            "rain_mm": ov.get("rain_mm", 0.0),
        }
    weather = Weather(
        wind_speed_ms=float(w_d.get("wind_speed_ms", 6.0)),
        wind_dir_deg=float(w_d.get("wind_dir_deg", 270.0)),
        temp_c=float(w_d.get("temp_c", 24.0)),
        rh_pct=float(w_d.get("rh_pct", 30.0)),
        rain_mm=float(w_d.get("rain_mm", 0.0)),
        t_min=int(fr.get("t", idx * int(meta.get("dt_min", 10)))),
    )

    units: list[Unit] = []
    plan: list[Action] = []
    for u in fr.get("units") or []:
        kind = _safe_action_kind(u.get("action", "idle"))
        ut_name = str(u.get("type", "ground_crew"))
        ut = DEFAULT_UNIT_TYPES.get(ut_name)
        units.append(Unit(
            id=str(u.get("id", "unit")),
            type=ut_name,
            x=int(u.get("x", 0)),
            y=int(u.get("y", 0)),
            capacity_left=int(u.get("capacity_left", ut.capacity if ut else 0)),
            action=kind,
        ))
        plan.append(Action(
            unit_id=str(u.get("id", "unit")),
            kind=kind,
            target=(int(u.get("x", 0)), int(u.get("y", 0))),
            reason=f"{kind.value} at ({int(u.get('x', 0))},{int(u.get('y', 0))})",
        ))

    prev_burned_ha: float | None = None
    growth_cells: int | None = None
    cur_burned_cells = int(np.isin(state_arr, [CellState.BURNING, CellState.BURNT]).sum())
    if prev_fr is not None:
        prev_state = np.asarray(prev_fr["state"], dtype=np.int8)
        prev_burned_cells = int(np.isin(prev_state, [CellState.BURNING, CellState.BURNT]).sum())
        prev_burned_ha = float(prev_burned_cells)
        growth_cells = cur_burned_cells - prev_burned_cells

    summary = situation_summary(
        t=idx,
        grid=grid,
        weather=weather,
        units=units,
        unit_types=DEFAULT_UNIT_TYPES,
        plan=plan,
        prev_burned_ha=prev_burned_ha,
        p_arrive=risk_arr,
    )

    # Also compute top cell coordinates for commander.template_sitrep compatibility
    risk_layer = risk_arr if risk_arr is not None else ignition_prob
    scores = np.where(burnable & (state_arr == CellState.UNBURNT), risk_layer, -1.0).ravel()
    top_idx = np.argsort(scores)[-5:][::-1]
    top_cells: list[dict[str, Any]] = []
    for flat in top_idx:
        if scores[flat] < 0:
            continue
        yy, xx = divmod(int(flat), n)
        top_cells.append({"x": xx, "y": yy, "score": round(float(scores[flat]), 3)})

    # Alias fields expected by fireline.copilot.commander.template_sitrep
    summary["time_min"] = summary["t_min"]
    summary["fire"]["burned_cells"] = cur_burned_cells
    summary["fire"]["growth_cells_since_previous_step"] = growth_cells
    summary["weather"]["wind_speed_ms"] = summary["wind"]["speed_ms"]
    summary["weather"]["wind_dir_from_deg"] = summary["wind"]["from_deg"]
    summary["top_risk_zones"] = [
        {**z, "x": top_cells[i]["x"], "y": top_cells[i]["y"]} if i < len(top_cells) else {**z, "x": 0, "y": 0}
        for i, z in enumerate(summary["top_risk_zones"])
    ]
    summary["current_assignments"] = [
        {"unit_id": a["unit"], "action": a["action"], "target": a["target_xy"], "zone": a["zone"], "reason": a["reason"]}
        for a in summary["assignments"]
    ]
    warnings: list[str] = []
    shift_step = meta.get("wind_shift_step")
    if isinstance(shift_step, int) and idx >= shift_step:
        warnings.append(f"Mid-run wind shift active since step {shift_step}")
    summary["warnings"] = warnings
    return summary


class CopilotContextStore:
    """Thread-safe active replay/frame pointer shared with the mounted copilot router."""

    def __init__(self, runs_dir: Path = DEFAULT_RUNS_DIR):
        self.runs_dir = Path(runs_dir)
        self._lock = threading.Lock()
        self.run_id: str | None = None
        self.frame_idx: int = 0
        self.scenario: dict[str, Any] | None = None

    def set_scenario(self, scenario: dict[str, Any] | None) -> None:
        with self._lock:
            self.scenario = scenario if isinstance(scenario, dict) else None

    def update(self, run_id: str | None, frame_idx: int = 0) -> None:
        with self._lock:
            self.run_id = run_id
            self.frame_idx = max(0, int(frame_idx))

    def _active_replay(self) -> tuple[dict[str, Any] | None, int]:
        with self._lock:
            rid = self.run_id
            fidx = self.frame_idx
        if rid:
            try:
                rep = load_replay(rid, self.runs_dir)
                if rep is not None:
                    return rep, fidx
            except ValueError:
                pass
        runs = list_runs(self.runs_dir)
        if not runs:
            return None, 0
        preferred = next(
            (r for r in runs if r["run_id"] in ("real", "real__optimised", "testworld__optimised", "testworld")),
            runs[0],
        )
        rep = load_replay(preferred["run_id"], self.runs_dir)
        return rep, 0

    def get_summary(self) -> dict[str, Any]:
        rep, fidx = self._active_replay()
        if rep is None:
            return _replay_frame_to_summary({"frames": []}, 0)
        summary = _replay_frame_to_summary(rep, fidx)
        with self._lock:
            sc = self.scenario
        if sc:
            summary["scenario_overrides"] = sc
            summary.setdefault("warnings", []).append("Scenario builder overrides active: " + ", ".join(sorted(sc)))
        return summary

    def get_metrics(self) -> dict[str, Any] | None:
        rep, _ = self._active_replay()
        return rep.get("metrics") if rep else None
