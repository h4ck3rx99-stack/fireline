"""Leave-one-event-out calibration on the FIRMS validation pairs.

Searches ``p_h``, ``c1``, ``c2`` and ``a`` against cumulative 400 m block IoU
on 14 events, then scores the held-out event. ``physics.yaml`` is never edited
by this module; a caller may apply the all-event fit only after the CV and test
gates pass.
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from fireline.contracts import CellState, GridState, Weather
from fireline.sim.calibrate import SEARCH_GRID
from fireline.sim.engine import load_params, run
from fireline.sim.validate import (
    _event_masks,
    _new_only_scores,
    aggregate_blocks,
    binary_scores,
    binary_scores_from_counts,
    find_event_pairs,
    load_fires_table,
)

FIT_KEYS = ("p_h", "c1", "c2", "a")
DEFAULT_OUT = Path("runs/calibration_loeo.json")
DEFAULT_SEED = 20261219


@dataclass
class ValidationCase:
    event_id: str
    initial_grid: GridState
    weather: list[Weather]
    steps: int
    seed: int
    seed_blocks: np.ndarray
    day2_blocks: np.ndarray


def prepare_cases(fires: pd.DataFrame, raw_dir: str | Path = "data/raw",
                  schema_path: str | Path | None = None, seed: int = DEFAULT_SEED,
                  world_loader: Callable | None = None,
                  weather_loader: Callable | None = None) -> tuple[list[ValidationCase], dict]:
    """Prepare the same paired events, grid, weather and seed masks as validate.py."""
    from fireline.data import ingest

    world_loader = world_loader or ingest.load_world
    weather_loader = weather_loader or ingest.load_weather
    events, in_grid = find_event_pairs(fires)
    cases: list[ValidationCase] = []
    rejected: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="fireline-loeo-") as temp:
        report_path = Path(temp) / "cleaning_report.json"
        try:
            world = world_loader(raw_dir, schema_path, report_path=report_path)
        except (ValueError, OSError) as exc:
            world = None
            rejected.extend({"event_id": event.event_id, "reason": f"world load failed: {exc}"}
                            for event in events)
        if world is not None:
            for index, event in enumerate(events):
                try:
                    grid = world.copy()
                    seed_blocks, day2_blocks = _event_masks(event, grid)
                    steps = max(1, int(math.ceil(event.elapsed_minutes / 10.0)))
                    weather = weather_loader(raw_dir, schema_path,
                                             start_utc=event.start_utc.isoformat(),
                                             n_steps=steps, report_path=report_path)
                    if not weather or len(weather) < steps:
                        raise ValueError("weather loader returned fewer than requested steps")
                    stamps = [w.timestamp_utc for w in weather]
                    if any(stamp is None for stamp in stamps):
                        raise ValueError("weather rows are missing timestamp_utc")
                    if any(pd.Timestamp(stamps[k]) >= pd.Timestamp(stamps[k + 1])
                           for k in range(len(stamps) - 1)):
                        raise ValueError("weather timestamps are not strictly increasing")
                    if abs((pd.Timestamp(stamps[0]) - event.start_utc).total_seconds()) > 60:
                        raise ValueError("weather does not start at the day-1 seed time")
                    initial = grid.copy()
                    initial.state[:] = int(CellState.UNBURNT)
                    initial.burn_steps_left[:] = 0
                    cells = np.zeros(grid.shape, dtype=bool)
                    rows = event.day1["_row"].astype(int).to_numpy()
                    cols = event.day1["_col"].astype(int).to_numpy()
                    cells[rows, cols] = True
                    cells &= grid.burnable
                    initial.state[cells] = int(CellState.BURNING)
                    cases.append(ValidationCase(
                        event_id=event.event_id, initial_grid=initial, weather=list(weather),
                        steps=steps, seed=seed + index * 1009,
                        seed_blocks=seed_blocks, day2_blocks=day2_blocks,
                    ))
                except (ValueError, OSError, IndexError) as exc:
                    rejected.append({"event_id": event.event_id, "reason": str(exc)})
    return cases, {"in_grid_detections": int(in_grid),
                   "spatial_temporal_event_pairs": len(events),
                   "usable_events": len(cases), "unusable_event_pairs": len(rejected),
                   "unusable_events": rejected}


def score_case(case: ValidationCase, params: dict[str, float]) -> dict[str, dict]:
    """Score one event in both modes using the validator's block helpers."""
    states = run(case.initial_grid.copy(), case.weather, case.steps,
                 seed=case.seed, params=params)
    burned = np.isin(states[-1], (CellState.BURNING, CellState.BURNT))
    prediction = aggregate_blocks(burned) | case.seed_blocks
    cumulative_target = case.seed_blocks | case.day2_blocks
    new_prediction = prediction & ~case.seed_blocks
    new_observed = case.day2_blocks & ~case.seed_blocks
    return {
        "cumulative": binary_scores(prediction, cumulative_target),
        "new_only": _new_only_scores(new_prediction, new_observed),
    }


class _ScoreCache:
    def __init__(self) -> None:
        self.values: dict[tuple[int, tuple[float, ...]], dict[str, dict]] = {}

    def score(self, case: ValidationCase, params: dict[str, float]) -> dict[str, dict]:
        key = (id(case), tuple(float(params[k]) for k in FIT_KEYS))
        if key not in self.values:
            self.values[key] = score_case(case, params)
        return self.values[key]

    def mean_iou(self, cases: Sequence[ValidationCase], params: dict[str, float]) -> float:
        if not cases:
            return 0.0
        return float(np.mean([self.score(case, params)["cumulative"]["iou"]
                              for case in cases]))


def coordinate_search(cases: Sequence[ValidationCase], start_params: dict[str, float],
                      score_fn: Callable[[Sequence[ValidationCase], dict[str, float]], float],
                      search_grid: dict[str, Sequence[float]] = SEARCH_GRID,
                      passes: int = 2) -> tuple[dict[str, float], float]:
    """Deterministic coordinate search; ties keep the current value."""
    if passes < 1:
        raise ValueError("passes must be >= 1")
    params = dict(start_params)
    best = float(score_fn(cases, params))
    for _ in range(passes):
        changed = False
        for key in FIT_KEYS:
            best_value, best_score = float(params[key]), best
            values = list(dict.fromkeys([best_value, *(float(v) for v in search_grid[key])]))
            for value in values:
                candidate = dict(params)
                candidate[key] = value
                score = float(score_fn(cases, candidate))
                if score > best_score + 1e-12:
                    best_value, best_score = value, score
            if best_value != params[key]:
                params[key] = best_value
                best = best_score
                changed = True
        if not changed:
            break
    return params, best


def summarize(scores: Sequence[dict[str, dict]], mode: str) -> dict:
    per_event = [record[mode] for record in scores]
    counts = {key: sum(int(row[key]) for row in per_event) for key in ("tp", "fp", "fn")}
    pooled = binary_scores_from_counts(**counts)
    return {
        "event_count": len(per_event),
        "mean_iou": float(np.mean([row["iou"] for row in per_event])) if per_event else 0.0,
        "mean_precision": float(np.mean([row["precision"] for row in per_event])) if per_event else 0.0,
        "mean_recall": float(np.mean([row["recall"] for row in per_event])) if per_event else 0.0,
        "pooled_iou": pooled["iou"], "pooled_precision": pooled["precision"],
        "pooled_recall": pooled["recall"], **counts,
    }


def _summaries(scores: Sequence[dict[str, dict]]) -> dict[str, dict]:
    return {mode: summarize(scores, mode) for mode in ("cumulative", "new_only")}


def _stability(fold_params: Sequence[dict[str, float]]) -> dict[str, dict]:
    result = {}
    for key in FIT_KEYS:
        values = [float(row[key]) for row in fold_params]
        unique, counts = np.unique(values, return_counts=True)
        result[key] = {
            "distinct_values": int(len(unique)), "mean": float(np.mean(values)),
            "std": float(np.std(values)), "min": float(np.min(values)),
            "max": float(np.max(values)),
            "fold_counts": {format(float(v), ".6g"): int(n) for v, n in zip(unique, counts)},
        }
    return result


def calibrate_loeo(fires: pd.DataFrame, raw_dir: str | Path = "data/raw",
                   schema_path: str | Path | None = None, seed: int = DEFAULT_SEED,
                   passes: int = 2, progress: Callable[[str], None] | None = None,
                   world_loader: Callable | None = None,
                   weather_loader: Callable | None = None) -> dict:
    """Fit on 14 events per fold, then report held-out scores and all-event fit."""
    cases, counts = prepare_cases(fires, raw_dir, schema_path, seed,
                                  world_loader, weather_loader)
    if len(cases) < 2:
        raise ValueError(f"LOEO requires at least two usable events; found {len(cases)}")
    base = load_params()
    off = {**base, "c1": 0.0, "c2": 0.0, "a": 0.0}
    cache = _ScoreCache()

    before_scores = [cache.score(case, base) for case in cases]
    baseline_scores = [cache.score(case, off) for case in cases]
    before, baseline = _summaries(before_scores), _summaries(baseline_scores)
    folds: list[dict] = []
    heldout_scores: list[dict[str, dict]] = []
    chosen_params: list[dict[str, float]] = []
    for heldout_index, heldout in enumerate(cases):
        training = [case for i, case in enumerate(cases) if i != heldout_index]
        params, train_iou = coordinate_search(training, base, cache.mean_iou,
                                              SEARCH_GRID, passes)
        heldout_score = cache.score(heldout, params)
        folds.append({
            "held_out_event": heldout.event_id, "training_events": len(training),
            "training_mean_iou": train_iou,
            "params": {key: params[key] for key in FIT_KEYS},
            "held_out": heldout_score,
        })
        heldout_scores.append(heldout_score)
        chosen_params.append({key: params[key] for key in FIT_KEYS})
        if progress:
            progress(f"LOEO fold {heldout_index + 1}/{len(cases)} complete: "
                     f"{heldout.event_id}, train mean IoU {train_iou:.3f}")

    after = _summaries(heldout_scores)
    final_params, final_train_iou = coordinate_search(cases, base, cache.mean_iou,
                                                     SEARCH_GRID, passes)
    improvement = after["cumulative"]["mean_iou"] - before["cumulative"]["mean_iou"]
    clears_gate = (improvement >= 0.05 and
                   after["cumulative"]["mean_iou"] > baseline["cumulative"]["mean_iou"])
    return {
        "meta": {
            "event_count": len(cases), "fit_keys": list(FIT_KEYS),
            "training_objective": "mean cumulative IoU over training events",
            "scoring_modes": ["cumulative", "new_only"],
            "coordinate_search_passes": int(passes), "seed": int(seed),
            "same_event_seed_across_parameter_trials": True,
            "block_cells": 4, "block_size_m_approx": 400,
        },
        "counts": counts,
        "before_current_physics": before,
        "before_no_wind_no_slope": baseline,
        "after_loeo": after,
        "cumulative_mean_iou_improvement": improvement,
        "cv_gate_passed": bool(clears_gate),
        "cv_gate": {
            "minimum_absolute_improvement": 0.05,
            "better_than_no_wind_no_slope": bool(
                after["cumulative"]["mean_iou"] > baseline["cumulative"]["mean_iou"]),
        },
        "folds": folds,
        "parameter_stability": _stability(chosen_params),
        "final_fit_all_events": {
            "params": {key: final_params[key] for key in FIT_KEYS},
            "training_mean_iou": final_train_iou,
        },
        "application": {"status": "NOT APPLIED",
                        "reason": "CV gate passed; YAML/test decision pending" if clears_gate
                        else "CV improvement did not meet both decision thresholds"},
    }


def _smoke() -> int:
    from fireline import testworld
    from fireline.sim.validate import BLOCK_N

    grid = testworld.make_grid(0, "flat")
    grid.state[32, 32] = CellState.BURNING
    grid.burn_steps_left[32, 32] = 2
    weather = testworld.make_weather(3, seed=0, wind_speed_ms=0.0)
    case = ValidationCase("smoke", grid, weather, 3, 0,
                          np.pad(np.ones((1, 1), bool), ((8, 7), (8, 7))),
                          np.zeros((BLOCK_N, BLOCK_N), dtype=bool))
    p = load_params()
    score = score_case(case, p)
    print(f"LOEO calibration smoke ok: cumulative IoU={score['cumulative']['iou']:.3f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fires", type=Path, default=Path("data/processed/fires.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--schema", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        return _smoke()
    with tempfile.TemporaryDirectory(prefix="fireline-loeo-load-") as temp:
        fires, source = load_fires_table(args.fires, args.raw, args.schema,
                                         report_path=Path(temp) / "cleaning_report.json")
    result = calibrate_loeo(fires, args.raw, args.schema, args.seed, args.passes,
                            progress=lambda message: print(message, flush=True))
    result["meta"]["fires_source"] = source
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    cumulative = result["after_loeo"]["cumulative"]
    print(f"LOEO: before mean IoU={result['before_current_physics']['cumulative']['mean_iou']:.3f}; "
          f"after={cumulative['mean_iou']:.3f}; pooled IoU={cumulative['pooled_iou']:.3f}; "
          f"CV gate={'PASS' if result['cv_gate_passed'] else 'FAIL'}")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
