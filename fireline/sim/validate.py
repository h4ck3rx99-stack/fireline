"""Validate fire spread against consecutive FIRMS detections at coarse resolution.

The scored unit is a 4x4 block of 100 m cells (~400 m).  Day-1 detected blocks
are treated as the known seed footprint. Results include cumulative footprint
scores and `new_only` scores after removing day-1 blocks from both prediction
and observation. The executable prefers the canonical processed FIRMS table and
can build it in memory from raw files when the one-command ingest has not yet run.
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from fireline.contracts import CELL_M, FIRE_COLUMNS, GRID_N, CellState, GridState, Weather
from fireline.sim.engine import load_params, run

BLOCK_CELLS = 4
BLOCK_N = GRID_N // BLOCK_CELLS
EARTH_RADIUS_M = 6_371_000.0
ASSOCIATION_RADIUS_M = 1_000.0
MAX_GAP_HOURS = 24.0
DEFAULT_SEED = 20261219
METHODS = ("physics", "wind_slope_off", "persistence")


@dataclass(frozen=True)
class EventPair:
    """A spatially associated day-1/day-2 cluster pair."""

    event_id: str
    day1: pd.DataFrame
    day2: pd.DataFrame
    start_utc: pd.Timestamp
    end_utc: pd.Timestamp

    @property
    def elapsed_minutes(self) -> float:
        return (self.end_utc - self.start_utc).total_seconds() / 60.0


def _bool_values(values: pd.Series) -> pd.Series:
    """Parse canonical bool values defensively, including CSV string values."""
    if pd.api.types.is_bool_dtype(values):
        return values.fillna(False)
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _distance_matrix_m(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
    """Pairwise great-circle distances for FIRMS latitude/longitude coordinates."""
    lat_a = np.radians(a["lat"].to_numpy(dtype=np.float64))[:, None]
    lon_a = np.radians(a["lon"].to_numpy(dtype=np.float64))[:, None]
    lat_b = np.radians(b["lat"].to_numpy(dtype=np.float64))[None, :]
    lon_b = np.radians(b["lon"].to_numpy(dtype=np.float64))[None, :]
    dlat, dlon = lat_b - lat_a, lon_b - lon_a
    hav = np.sin(dlat / 2.0) ** 2 + np.cos(lat_a) * np.cos(lat_b) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(hav, 0.0, 1.0)))


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, value: int) -> int:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def join(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def find_event_pairs(fires: pd.DataFrame, association_radius_m: float = ASSOCIATION_RADIUS_M,
                     max_gap_hours: float = MAX_GAP_HOURS) -> tuple[list[EventPair], int]:
    """Find consecutive-day in-grid clusters linked within the radius and time gap.

    Date-pair detections are joined through a bipartite proximity graph. Connected
    components with detections on both dates become events; their start is the
    last day-1 detection (all seed cells are then known), and their end is the
    last later day-2 detection in the component, capped at the requested gap.
    """
    missing = [name for name in FIRE_COLUMNS if name not in fires.columns]
    if missing:
        raise ValueError(f"FIRMS table is missing canonical columns: {missing}")
    frame = fires.copy()
    frame["_time"] = pd.to_datetime(frame["time_utc"], utc=True, errors="coerce")
    frame["_row"] = pd.to_numeric(frame["row"], errors="coerce")
    frame["_col"] = pd.to_numeric(frame["col"], errors="coerce")
    frame["_lat"] = pd.to_numeric(frame["lat"], errors="coerce")
    frame["_lon"] = pd.to_numeric(frame["lon"], errors="coerce")
    valid = _bool_values(frame["in_grid"])
    valid &= frame["_time"].notna() & frame[["_row", "_col", "_lat", "_lon"]].notna().all(axis=1)
    valid &= frame["_row"].between(0, GRID_N - 1) & frame["_col"].between(0, GRID_N - 1)
    valid &= np.isfinite(frame[["_lat", "_lon"]].to_numpy(dtype=np.float64)).all(axis=1)
    in_grid_count = int(valid.sum())
    frame = frame.loc[valid].copy().reset_index(drop=True)
    if frame.empty:
        return [], 0
    frame["_day"] = frame["_time"].dt.floor("D")
    dates = sorted(frame["_day"].drop_duplicates().tolist())
    max_gap = pd.Timedelta(hours=max_gap_hours)
    pairs: list[EventPair] = []

    for day1_date in dates:
        for day2_date in dates:
            date_gap = day2_date - day1_date
            if date_gap <= pd.Timedelta(0) or date_gap > pd.Timedelta(days=1):
                continue
            day1 = frame.loc[frame["_day"] == day1_date].reset_index(drop=True)
            day2 = frame.loc[frame["_day"] == day2_date].reset_index(drop=True)
            if day1.empty or day2.empty:
                continue
            elapsed = (day2["_time"].to_numpy(dtype="datetime64[ns]")[None, :] -
                       day1["_time"].to_numpy(dtype="datetime64[ns]")[:, None])
            spatial = _distance_matrix_m(day1, day2) <= association_radius_m
            temporal = (elapsed > np.timedelta64(0, "ns")) & (elapsed <= max_gap.to_timedelta64())
            edge_rows, edge_cols = np.nonzero(spatial & temporal)
            if edge_rows.size == 0:
                continue
            uf = _UnionFind(len(day1) + len(day2))
            for r, c in zip(edge_rows.tolist(), edge_cols.tolist()):
                uf.join(r, len(day1) + c)
            members: dict[int, tuple[set[int], set[int]]] = {}
            for r, c in zip(edge_rows.tolist(), edge_cols.tolist()):
                root = uf.find(r)
                d1_members, d2_members = members.setdefault(root, (set(), set()))
                d1_members.add(r)
                d2_members.add(c)
            for d1_members, d2_members in members.values():
                d1_part = day1.iloc[sorted(d1_members)].copy()
                d2_all = day2.iloc[sorted(d2_members)].copy()
                # Enforce that every retained seed has a spatial/temporal link
                # to an observation after the latest seed time.
                for _ in range(len(d1_part) + 1):
                    if d1_part.empty:
                        break
                    start = d1_part["_time"].max()
                    d2_part = d2_all.loc[(d2_all["_time"] > start) &
                                         (d2_all["_time"] - start <= max_gap)].copy()
                    if d2_part.empty:
                        d1_part = d1_part.iloc[0:0]
                        break
                    positive_gap = (
                        d2_part["_time"].to_numpy(dtype="datetime64[ns]")[None, :] -
                        d1_part["_time"].to_numpy(dtype="datetime64[ns]")[:, None]
                    ) > np.timedelta64(0, "ns")
                    linked = ((_distance_matrix_m(d1_part, d2_part) <= association_radius_m) &
                              positive_gap).any(axis=1)
                    if linked.all():
                        break
                    d1_part = d1_part.loc[linked].copy()
                if d1_part.empty or d2_part.empty:
                    continue
                start = d1_part["_time"].max()
                event_id = f"{day1_date.date()}_{day2_date.date()}_{len(pairs) + 1:03d}"
                pairs.append(EventPair(event_id, d1_part.reset_index(drop=True),
                                       d2_part.reset_index(drop=True), start,
                                       d2_part["_time"].max()))
    pairs.sort(key=lambda event: (event.start_utc, event.end_utc, event.event_id))
    return pairs, in_grid_count


def aggregate_blocks(cells: np.ndarray) -> np.ndarray:
    """Aggregate any 64x64 cell mask to the 16x16 ~400 m block grid."""
    mask = np.asarray(cells, dtype=bool)
    if mask.shape != (GRID_N, GRID_N):
        raise ValueError(f"expected {(GRID_N, GRID_N)} cell mask, got {mask.shape}")
    return mask.reshape(BLOCK_N, BLOCK_CELLS, BLOCK_N, BLOCK_CELLS).any(axis=(1, 3))


def binary_scores(predicted: np.ndarray, observed: np.ndarray) -> dict[str, float | int]:
    """Compute event IoU, precision, recall and confusion counts."""
    pred = np.asarray(predicted, dtype=bool)
    truth = np.asarray(observed, dtype=bool)
    if pred.shape != truth.shape:
        raise ValueError("prediction and observation masks must have equal shape")
    tp = int(np.count_nonzero(pred & truth))
    fp = int(np.count_nonzero(pred & ~truth))
    fn = int(np.count_nonzero(~pred & truth))
    union = tp + fp + fn
    return {"iou": tp / union if union else 1.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "tp": tp, "fp": fp, "fn": fn}


def _new_only_scores(predicted: np.ndarray, observed: np.ndarray) -> dict[str, float | int]:
    """Score growth beyond the seed; empty prediction and target score zero."""
    pred = np.asarray(predicted, dtype=bool)
    truth = np.asarray(observed, dtype=bool)
    score = binary_scores(pred, truth)
    if not pred.any() and not truth.any():
        score["iou"] = 0.0
    return score


def _event_masks(event: EventPair, grid: GridState) -> tuple[np.ndarray, np.ndarray]:
    seeds = event.day1.loc[event.day1["_row"].between(0, GRID_N - 1) &
                           event.day1["_col"].between(0, GRID_N - 1)]
    seeds = seeds.loc[grid.burnable[seeds["_row"].astype(int), seeds["_col"].astype(int)]]
    if seeds.empty:
        raise ValueError("event has no burnable day-1 seed cells")
    seed_cells = np.zeros((GRID_N, GRID_N), dtype=bool)
    seed_cells[seeds["_row"].astype(int), seeds["_col"].astype(int)] = True
    observed_cells = np.zeros((GRID_N, GRID_N), dtype=bool)
    obs = event.day2
    observed_cells[obs["_row"].astype(int), obs["_col"].astype(int)] = True
    return aggregate_blocks(seed_cells), aggregate_blocks(observed_cells)


def _score_summary(rows: list[dict], mode: str) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    for method in METHODS:
        event_scores = [row["scores"][mode][method] for row in rows]
        if not event_scores:
            summary[method] = {"mean_iou": 0.0, "mean_precision": 0.0, "mean_recall": 0.0,
                               "pooled_iou": 0.0, "pooled_precision": 0.0, "pooled_recall": 0.0,
                               "tp": 0, "fp": 0, "fn": 0}
            continue
        counts = {name: sum(int(score[name]) for score in event_scores) for name in ("tp", "fp", "fn")}
        pooled = binary_scores_from_counts(**counts)
        summary[method] = {
            "mean_iou": float(np.mean([score["iou"] for score in event_scores])),
            "mean_precision": float(np.mean([score["precision"] for score in event_scores])),
            "mean_recall": float(np.mean([score["recall"] for score in event_scores])),
            "pooled_iou": pooled["iou"], "pooled_precision": pooled["precision"],
            "pooled_recall": pooled["recall"], **counts,
        }
    return summary


def binary_scores_from_counts(tp: int, fp: int, fn: int) -> dict[str, float]:
    union = tp + fp + fn
    return {"iou": tp / union if union else 1.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0}


def validate(fires: pd.DataFrame, raw_dir: str | Path = "data/raw",
             schema_path: str | Path | None = None, seed: int = DEFAULT_SEED,
             association_radius_m: float = ASSOCIATION_RADIUS_M,
             max_gap_hours: float = MAX_GAP_HOURS,
             world_loader: Callable | None = None,
             weather_loader: Callable | None = None) -> dict:
    """Run all eligible event pairs using real grid/weather and common method seeds."""
    from fireline.data import ingest

    world_loader = world_loader or ingest.load_world
    weather_loader = weather_loader or ingest.load_weather
    events, in_grid_count = find_event_pairs(fires, association_radius_m, max_gap_hours)
    params = load_params()
    no_wind_slope = {**params, "c1": 0.0, "c2": 0.0, "a": 0.0}
    rows: list[dict] = []
    unusable: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="fireline-spread-validation-") as temp:
        report_path = Path(temp) / "cleaning_report.json"
        try:
            world = world_loader(raw_dir, schema_path, report_path=report_path)
        except (ValueError, OSError) as exc:
            world = None
            unusable.extend({"event_id": event.event_id, "reason": f"world load failed: {exc}"}
                            for event in events)
        for index, event in enumerate(events):
            if world is None:
                break
            step_count = max(1, int(math.ceil(event.elapsed_minutes / 10.0)))
            try:
                grid = world.copy()
                seed_blocks, day2_blocks = _event_masks(event, grid)
                target = seed_blocks | day2_blocks
                weather = weather_loader(raw_dir, schema_path,
                                         start_utc=event.start_utc.isoformat(),
                                         n_steps=step_count, report_path=report_path)
                if not weather or len(weather) < step_count:
                    raise ValueError("weather loader returned fewer than the requested sim steps")
                timestamps = [w.timestamp_utc for w in weather]
                if any(timestamp is None for timestamp in timestamps):
                    raise ValueError("weather rows are missing timestamp_utc")
                if any(pd.Timestamp(timestamps[i]) >= pd.Timestamp(timestamps[i + 1])
                       for i in range(len(timestamps) - 1)):
                    raise ValueError("weather timestamps are not strictly increasing")
                if abs((pd.Timestamp(timestamps[0]) - event.start_utc).total_seconds()) > 60:
                    raise ValueError("weather series does not start at the day-1 seed time")
                base = grid.copy()
                base.state[:] = int(CellState.UNBURNT)
                base.burn_steps_left[:] = 0
                seed_cells = np.zeros((GRID_N, GRID_N), dtype=bool)
                seed_rows = event.day1["_row"].astype(int).to_numpy()
                seed_cols = event.day1["_col"].astype(int).to_numpy()
                seed_cells[seed_rows, seed_cols] = True
                seed_cells &= grid.burnable
                base.state[seed_cells] = int(CellState.BURNING)
                event_seed = seed + (index * 1009)
                method_params = {"physics": params, "wind_slope_off": no_wind_slope}
                cumulative_scores: dict[str, dict[str, float | int]] = {}
                new_only_scores: dict[str, dict[str, float | int]] = {}
                for method, method_override in method_params.items():
                    sim_grid = base.copy()
                    states = run(sim_grid, weather, step_count, seed=event_seed,
                                 params=method_override)
                    burned = np.isin(states[-1], (CellState.BURNING, CellState.BURNT))
                    prediction = aggregate_blocks(burned) | seed_blocks
                    cumulative_scores[method] = binary_scores(prediction, target)
                    new_only_scores[method] = _new_only_scores(
                        prediction & ~seed_blocks, day2_blocks & ~seed_blocks)
                cumulative_scores["persistence"] = binary_scores(seed_blocks, target)
                # Persistence is precisely the day-1 seed. Once those blocks are
                # removed, it predicts nothing and receives zero new-only scores.
                new_only_scores["persistence"] = _new_only_scores(
                    np.zeros_like(seed_blocks), day2_blocks & ~seed_blocks)
                rows.append({
                    "event_id": event.event_id,
                    "day1_date_utc": event.day1["_time"].min().date().isoformat(),
                    "day2_date_utc": event.day2["_time"].min().date().isoformat(),
                    "day1_detections": int(len(event.day1)),
                    "day2_detections": int(len(event.day2)),
                    "seed_cells": int(seed_cells.sum()),
                    "elapsed_minutes": round(event.elapsed_minutes, 2),
                    "sim_steps": step_count,
                    "scores": {"cumulative": cumulative_scores,
                               "new_only": new_only_scores},
                })
            except (ValueError, OSError, IndexError) as exc:
                unusable.append({"event_id": event.event_id, "reason": str(exc)})
    return {
        "meta": {
            "grid_n": GRID_N, "cell_m": CELL_M, "block_cells": BLOCK_CELLS,
            "block_size_m_approx": CELL_M * BLOCK_CELLS,
            "association_radius_m": float(association_radius_m),
            "max_gap_hours": float(max_gap_hours), "seed": int(seed),
            "random_seeds_common_across_methods": True,
            "scoring_modes": {
                "cumulative": "day-2 FIRMS blocks plus day-1 seed blocks",
                "new_only": "day-2 blocks minus day-1 seed blocks; predicted seed blocks are also removed",
                "new_only_persistence": "all metrics are zero because persistence predicts only the removed day-1 seed",
            },
            "sim_step_min": 10,
        },
        "counts": {
            "in_grid_detections": int(in_grid_count),
            "spatial_temporal_event_pairs": int(len(events)),
            "usable_events": int(len(rows)),
            "unusable_event_pairs": int(len(unusable)),
        },
        "methods": {mode: _score_summary(rows, mode) for mode in ("cumulative", "new_only")},
        "events": rows,
        "unusable_events": unusable,
    }


def load_fires_table(fires_path: str | Path, raw_dir: str | Path,
                     schema_path: str | Path | None = None,
                     report_path: str | Path | None = None) -> tuple[pd.DataFrame, str]:
    """Read processed canonical FIRMS data, or normalize raw files in memory."""
    path = Path(fires_path)
    if path.exists():
        frame = pd.read_csv(path)
        missing = [name for name in FIRE_COLUMNS if name not in frame.columns]
        if missing:
            raise ValueError(f"processed FIRMS table is missing canonical columns: {missing}")
        return frame, str(path)
    from fireline.data import ingest
    from fireline.data.clean import clean_terrain

    report = Path(report_path) if report_path else Path(tempfile.gettempdir()) / "fireline-cleaning-report.json"
    terrain = clean_terrain(raw_dir, schema_path, report_path=report)
    frame = ingest.load_fires(raw_dir, schema_path, grid_frame=terrain, report_path=report)
    return frame, "raw_firms_in_memory_fallback"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true",
                        help="run a tiny synthetic interface check without reading local datasets")
    parser.add_argument("--fires", type=Path, default=Path("data/processed/fires.csv"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--schema", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("runs/spread_validation.json"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--radius-m", type=float, default=ASSOCIATION_RADIUS_M)
    parser.add_argument("--max-gap-hours", type=float, default=MAX_GAP_HOURS)
    args = parser.parse_args(argv)
    if args.smoke:
        from fireline import testworld

        fires = pd.DataFrame([
            {"time_utc": "2024-02-01T23:50:00Z", "lat": 11.4, "lon": 76.7,
             "row": 32, "col": 32, "in_grid": True, "confidence": 0.9,
             "frp": 1.0, "source": "smoke"},
            {"time_utc": "2024-02-02T00:00:00Z", "lat": 11.4, "lon": 76.701,
             "row": 32, "col": 33, "in_grid": True, "confidence": 0.9,
             "frp": 1.0, "source": "smoke"},
        ], columns=FIRE_COLUMNS)

        def weather_for_smoke(raw_dir, schema_path=None, start_utc=None, n_steps=None, **kwargs):
            start = pd.Timestamp(start_utc)
            return [Weather(1.0, 270.0, 20.0, 50.0,
                            timestamp_utc=(start + pd.Timedelta(minutes=10 * i)).isoformat())
                    for i in range(n_steps)]

        smoke = validate(fires, seed=args.seed,
                         world_loader=lambda *a, **k: testworld.make_grid(0, "flat"),
                         weather_loader=weather_for_smoke)
        print(f"spread validation smoke ok: {smoke['counts']['usable_events']} event, "
              f"{len(smoke['methods']['cumulative'])} methods, 2 scoring modes")
        return 0
    with tempfile.TemporaryDirectory(prefix="fireline-spread-validation-load-") as temp:
        fires, source = load_fires_table(args.fires, args.raw, args.schema,
                                         report_path=Path(temp) / "cleaning_report.json")
    result = validate(fires, args.raw, args.schema, args.seed,
                      args.radius_m, args.max_gap_hours)
    result["meta"]["fires_source"] = source
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"spread validation: {result['counts']['in_grid_detections']} in-grid detections, "
          f"{result['counts']['usable_events']} usable events; wrote {args.out}")
    for mode, method_results in result["methods"].items():
        print(f"  {mode}:")
        for method, values in method_results.items():
            print(f"    {method}: mean IoU={values['mean_iou']:.3f}, "
                  f"precision={values['mean_precision']:.3f}, recall={values['mean_recall']:.3f}; "
                  f"pooled IoU={values['pooled_iou']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
