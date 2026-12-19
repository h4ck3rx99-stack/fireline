"""Replay the best multi-overpass in-grid FIRMS event with/without assimilation."""
from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from fireline.contracts import (
    CELL_HA, CELL_M, DT_MIN, FIRE_COLUMNS, GRID_N, CellState, Frame, GridState,
    RunResult, Weather, replay_to_json,
)
from fireline.sim.assimilate import assimilation_hook, normalize_observation
from fireline.sim.engine import step
from fireline.sim.validate import (
    _distance_matrix_m, aggregate_blocks, binary_scores,
    binary_scores_from_counts, find_event_pairs, load_fires_table,
)

BLOCK_CELLS = 4
BLOCK_N = GRID_N // BLOCK_CELLS
RADIUS_M = 1_000.0
DEFAULT_SEED = 20261220
DEFAULT_OUT = Path("runs/real_event")


@dataclass(frozen=True)
class Overpass:
    date_utc: str
    timestamp_utc: pd.Timestamp
    rows: pd.DataFrame
    blocks: frozenset[tuple[int, int]]


@dataclass(frozen=True)
class EventTrack:
    event_id: str
    overpasses: tuple[Overpass, ...]
    pair_count: int
    detection_count: int
    block_count: int


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _block_set(rows: pd.DataFrame) -> frozenset[tuple[int, int]]:
    return frozenset((int(r) // BLOCK_CELLS, int(c) // BLOCK_CELLS)
                     for r, c in zip(rows["_row"], rows["_col"]))


def _pairs_connected(left, right) -> bool:
    """Two adjacent-date pair components join when their shared overpass overlaps."""
    left_date = left.day2["_time"].dt.floor("D").iloc[0]
    right_date = right.day1["_time"].dt.floor("D").iloc[0]
    if left_date != right_date:
        return False
    return bool((_distance_matrix_m(left.day2, right.day1) <= RADIUS_M).any())


def event_tracks(fires: pd.DataFrame, grid: GridState | None = None) -> list[EventTrack]:
    """Join consecutive-day validator pairs into multi-overpass spatial tracks.

    Ranking is by overpass count first, then distinct positive 400 m blocks, then
    detection count. This selects the most repeatedly observed sizable event.
    """
    pairs, _ = find_event_pairs(fires, association_radius_m=RADIUS_M)
    if not pairs:
        return []
    uf = _UnionFind(len(pairs))
    for i, left in enumerate(pairs):
        for j, right in enumerate(pairs):
            if i != j and _pairs_connected(left, right):
                uf.union(i, j)
    groups: dict[int, list] = {}
    for i, pair in enumerate(pairs):
        groups.setdefault(uf.find(i), []).append(pair)

    tracks: list[EventTrack] = []
    for members in groups.values():
        by_date: dict[pd.Timestamp, list[pd.DataFrame]] = {}
        for pair in members:
            for frame in (pair.day1, pair.day2):
                date = frame["_time"].dt.floor("D").iloc[0]
                by_date.setdefault(date, []).append(frame)
        overpasses: list[Overpass] = []
        previous_time: pd.Timestamp | None = None
        previous_rows: pd.DataFrame | None = None
        for date in sorted(by_date):
            frame = pd.concat(by_date[date], ignore_index=True)
            frame = frame.drop_duplicates(subset=["_time", "_row", "_col"])
            if previous_time is not None:
                frame = frame.loc[(frame["_time"] > previous_time) &
                                  (frame["_time"] - previous_time <= pd.Timedelta(hours=24))]
                if frame.empty or previous_rows is None:
                    continue
                near = (_distance_matrix_m(previous_rows, frame) <= RADIUS_M).any(axis=0)
                frame = frame.loc[near].copy()
                if frame.empty:
                    continue
            timestamp = frame["_time"].max()
            blocks = _block_set(frame)
            overpasses.append(Overpass(date.date().isoformat(), timestamp,
                                       frame.reset_index(drop=True), blocks))
            previous_time, previous_rows = timestamp, frame.reset_index(drop=True)
        if len(overpasses) < 2:
            continue
        if grid is not None:
            start_cells, _ = normalize_observation(set(overpasses[0].blocks), grid.burnable)
            if not start_cells.any():
                continue
        detection_count = sum(len(op.rows) for op in overpasses)
        block_count = sum(len(op.blocks) for op in overpasses)
        event_id = f"{overpasses[0].date_utc}_{overpasses[-1].date_utc}_{len(overpasses)}pass"
        tracks.append(EventTrack(event_id, tuple(overpasses), len(members),
                                 detection_count, block_count))
    tracks.sort(key=lambda track: (-len(track.overpasses), -track.block_count,
                                   -track.detection_count, track.event_id))
    return tracks


def _summary(per_overpass: Sequence[dict]) -> dict:
    counts = {key: sum(int(row[key]) for row in per_overpass) for key in ("tp", "fp", "fn")}
    pooled = binary_scores_from_counts(**counts)
    return {
        "overpass_count": len(per_overpass),
        "mean_iou": float(np.mean([row["iou"] for row in per_overpass])) if per_overpass else 0.0,
        "mean_precision": float(np.mean([row["precision"] for row in per_overpass])) if per_overpass else 0.0,
        "mean_recall": float(np.mean([row["recall"] for row in per_overpass])) if per_overpass else 0.0,
        "pooled_iou": pooled["iou"], "pooled_precision": pooled["precision"],
        "pooled_recall": pooled["recall"], **counts,
    }


def _timeline(initial: GridState, weather: list[Weather], end_step: int, seed: int,
              hooks=()) -> list[np.ndarray]:
    """Capture state at each 10-minute instant, after hooks and before spread."""
    if not weather:
        raise ValueError("weather series is empty")
    rng = np.random.default_rng(seed)
    grid = initial.copy()
    frames = []
    for t in range(end_step + 1):
        current_weather = weather[min(t, len(weather) - 1)]
        for hook in hooks:
            out = hook(t, grid, current_weather)
            grid = grid if out is None else out
        frames.append(np.array(grid.state, dtype=np.int8, copy=True))
        if t < end_step:
            grid = step(grid, current_weather, rng)
    return frames


def run_real_event(fires: pd.DataFrame, raw_dir: str | Path = "data/raw",
                   schema_path: str | Path | None = None, seed: int = DEFAULT_SEED,
                   output_dir: str | Path | None = DEFAULT_OUT,
                   world_loader: Callable | None = None,
                   weather_loader: Callable | None = None,
                   fires_source: str | None = None) -> dict:
    """Select the best multi-overpass event and write metrics plus replay JSON."""
    from fireline.data import ingest

    world_loader = world_loader or ingest.load_world
    weather_loader = weather_loader or ingest.load_weather
    with tempfile.TemporaryDirectory(prefix="fireline-real-event-") as temp:
        report_path = Path(temp) / "cleaning_report.json"
        grid = world_loader(raw_dir, schema_path, report_path=report_path)
        tracks = event_tracks(fires, grid)
        if not tracks:
            raise ValueError("no in-grid FIRMS event has at least two linked overpasses")
        chosen = tracks[0]
        first = chosen.overpasses[0]
        start = first.timestamp_utc
        steps_by_overpass: list[int] = []
        last_step = 0
        for overpass in chosen.overpasses:
            delta_min = (overpass.timestamp_utc - start).total_seconds() / 60.0
            step_index = max(last_step, int(round(delta_min / DT_MIN)))
            if steps_by_overpass and step_index <= last_step:
                step_index = last_step + 1
            steps_by_overpass.append(step_index)
            last_step = step_index
        seed_cells, _ = normalize_observation(set(first.blocks), grid.burnable)
        if not seed_cells.any():
            raise ValueError("selected event has no burnable start cells")
        initial = grid.copy()
        initial.state[:] = int(CellState.UNBURNT)
        initial.burn_steps_left[:] = 0
        initial.state[seed_cells] = int(CellState.BURNING)
        weather = weather_loader(raw_dir, schema_path, start_utc=start.isoformat(),
                                 n_steps=max(last_step, 1), report_path=report_path)
        if not weather or len(weather) < max(last_step, 1):
            raise ValueError("weather loader returned fewer than requested replay steps")
        weather_times = [item.timestamp_utc for item in weather]
        if any(ts is None for ts in weather_times):
            raise ValueError("weather rows are missing timestamp_utc")
        if abs((pd.Timestamp(weather_times[0]) - start).total_seconds()) > 60:
            raise ValueError("weather series does not start at the first FIRMS overpass")

    later_observations = [(step_index, set(overpass.blocks))
                          for step_index, overpass in zip(steps_by_overpass[1:],
                                                         chosen.overpasses[1:])]
    with_frames = _timeline(initial, weather, last_step, seed,
                            hooks=(assimilation_hook(later_observations),))
    without_frames = _timeline(initial, weather, last_step, seed)

    # Compare active-fire perimeter, rather than cumulative burnt ground: an
    # unobserved sim fire changed to BURNT by the hook is no longer a perimeter.
    without_overpass_scores = []
    with_overpass_scores = []
    detail_rows = []
    for step_index, overpass in zip(steps_by_overpass, chosen.overpasses):
        observed = np.zeros((BLOCK_N, BLOCK_N), dtype=bool)
        for br, bc in overpass.blocks:
            observed[br, bc] = True
        score_pair = []
        for states in (without_frames, with_frames):
            predicted = aggregate_blocks(states[step_index] == CellState.BURNING)
            score_pair.append(binary_scores(predicted, observed))
        without_score, with_score = score_pair
        without_overpass_scores.append(without_score)
        with_overpass_scores.append(with_score)
        detail_rows.append({
            "date_utc": overpass.date_utc,
            "timestamp_utc": overpass.timestamp_utc.isoformat(),
            "step": step_index, "t_min": step_index * DT_MIN,
            "firms_detections": int(len(overpass.rows)),
            "observed_blocks": int(len(overpass.blocks)),
            "without_assimilation": without_score,
            "with_assimilation": with_score,
        })
    summary = {
        "without_assimilation": _summary(without_overpass_scores),
        "with_assimilation": _summary(with_overpass_scores),
    }
    block_observations = [
        {"t": step_index * DT_MIN,
         "cells": [[bc, br] for br, bc in sorted(overpass.blocks)]}
        for step_index, overpass in zip(steps_by_overpass, chosen.overpasses)
    ]
    total_minutes = last_step * DT_MIN
    final_state = with_frames[-1]
    final_burned = np.isin(final_state, (CellState.BURNING, CellState.BURNT))
    run_metrics = {
        "burned_area_ha": float(final_burned.sum() * CELL_HA),
        "containment_time_min": float(total_minutes),
        "resources_used": 0.0, "total_travel_km": 0.0,
        "cells_saved_high_risk": 0.0,
        "observed_overpasses": float(len(chosen.overpasses)),
    }
    frames = [Frame(t=i * DT_MIN, state=state.astype(np.int8), units=[])
              for i, state in enumerate(with_frames)]
    result = RunResult(
        run_id="real_event", scenario="real_event_assimilated", seed=seed,
        frames=frames, metrics=run_metrics,
        meta={"event_id": chosen.event_id, "fires_source": fires_source or "provided_table"},
    )
    replay_meta = {
        "event_id": chosen.event_id,
        "fires_source": fires_source or "provided_table",
        "assimilation": True,
        "comparison": summary,
        "observations": block_observations,
        "observation_grid": {"n": BLOCK_N, "block_cells": BLOCK_CELLS,
                             "cell_m_approx": BLOCK_CELLS * CELL_M},
    }
    replay = replay_to_json(replay_meta, grid, result)
    metrics = {
        "event_id": chosen.event_id,
        "selection": {"overpasses": len(chosen.overpasses),
                      "detection_count": chosen.detection_count,
                      "positive_block_observations": chosen.block_count,
                      "linked_pair_components": chosen.pair_count},
        "grid": {"n": GRID_N, "cell_m": CELL_M, "block_n": BLOCK_N,
                 "block_cells": BLOCK_CELLS, "block_m_approx": BLOCK_CELLS * CELL_M},
        "seed": seed, "start_utc": start.isoformat(),
        "simulation_steps": last_step,
        "scoring": "active burning cells aggregated to 400 m blocks",
        "summary": summary, "overpasses": detail_rows,
        "application_replay_metrics": run_metrics,
    }
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (out / "replay.json").write_text(json.dumps(replay, indent=2), encoding="utf-8")
    return {"metrics": metrics, "replay": replay, "event_track": chosen}


def _synthetic_fires() -> pd.DataFrame:
    rows = []
    for date_index in range(3):
        for offset in range(3):
            row, col = 30 + offset // 2, 30 + offset
            minute_offset = (0, 10, 24 * 60 + 10)[date_index]
            timestamp = pd.Timestamp("2024-02-01T23:50:00Z") + pd.Timedelta(minutes=minute_offset)
            rows.append({"time_utc": timestamp.isoformat(),
                         "lat": 11.4 + row * 0.0009, "lon": 76.7 + col * 0.001,
                         "row": row, "col": col, "in_grid": True,
                         "confidence": 0.9, "frp": 1.0, "source": "smoke"})
    return pd.DataFrame(rows, columns=FIRE_COLUMNS)


def _smoke() -> int:
    from fireline import testworld

    def world_loader(raw_dir, schema_path=None, **kwargs):
        return testworld.make_grid(0, "flat")

    def weather_loader(raw_dir, schema_path=None, start_utc=None, n_steps=None, **kwargs):
        start = pd.Timestamp(start_utc)
        return [Weather(2.0, 270.0, 20.0, 45.0,
                        timestamp_utc=(start + pd.Timedelta(minutes=DT_MIN * i)).isoformat())
                for i in range(n_steps)]

    with tempfile.TemporaryDirectory(prefix="fireline-real-event-smoke-") as temp:
        result = run_real_event(_synthetic_fires(), output_dir=temp,
                                world_loader=world_loader, weather_loader=weather_loader)
        assert len(result["metrics"]["overpasses"]) >= 2
        assert result["replay"]["meta"]["observations"]
        assert (Path(temp) / "metrics.json").exists()
        assert (Path(temp) / "replay.json").exists()
    print("real-event smoke ok")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fires", type=Path, default=Path("data/processed/fires.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--schema", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        return _smoke()
    with tempfile.TemporaryDirectory(prefix="fireline-real-event-load-") as temp:
        fires, source = load_fires_table(args.fires, args.raw, args.schema,
                                         report_path=Path(temp) / "cleaning_report.json")
    output = run_real_event(fires, args.raw, args.schema, args.seed, args.out_dir,
                            fires_source=source)
    summary = output["metrics"]["summary"]
    print(f"real event {output['metrics']['event_id']}: "
          f"{output['metrics']['selection']['overpasses']} overpasses; "
          f"assimilation pooled IoU={summary['with_assimilation']['pooled_iou']:.3f}, "
          f"without={summary['without_assimilation']['pooled_iou']:.3f}; wrote {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
