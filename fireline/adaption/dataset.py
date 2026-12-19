"""Build and submit simulator-trace examples for Adaptive Data.

The current worktree has only the shared testworld toy replay, so its first
dataset is explicitly labelled as a proxy. Replace its input with production
optimiser runs once those modules are available.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np

from fireline.testworld import make_fake_replay, make_weather
from fireline.adaption.client import AdaptionGateway


ROOT = Path(__file__).resolve().parents[2]
DATASET_META = ROOT / "runs" / "adaption_dataset.json"
DEFAULT_CSV = ROOT / "runs" / "adaption_training.csv"
MAPPING = {"prompt": "situation_json", "completion": "plan_json",
           "context": ["provenance"]}


def _safe_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _build_rows(n_rows: int, seed: int) -> list[dict[str, str]]:
    if n_rows < 1:
        raise ValueError("n_rows must be positive")
    rows: list[dict[str, str]] = []
    rows_per_seed = 48
    n_seeds = math.ceil(n_rows / rows_per_seed)
    for run_seed in range(seed, seed + n_seeds):
        replay = make_fake_replay(seed=run_seed, n_steps=72, scenario="optimised")
        weather = make_weather(n_steps=72, seed=run_seed, shift_at_step=36)
        grid_risk = np.asarray(replay["grid_static"]["ignition_prob"], dtype=np.float32)
        frames = replay["frames"]
        selected = np.linspace(0, len(frames) - 1, rows_per_seed, dtype=int)
        for frame_index in selected:
            frame = frames[int(frame_index)]
            state = np.asarray(frame["state"], dtype=np.int8)
            burning = np.argwhere(state == 1)
            fire_center = (burning.mean(axis=0).tolist() if len(burning)
                           else [32.0, 32.0])
            if frame_index:
                previous = np.asarray(frames[int(frame_index) - 1]["state"], dtype=np.int8)
                previous_fire_area = int(np.isin(previous, (1, 2)).sum())
            else:
                previous_fire_area = int(np.isin(state, (1, 2)).sum())
            fire_area = int(np.isin(state, (1, 2)).sum())
            available = (state == 0)
            ranked = np.where(available, grid_risk, -1.0).ravel()
            top_idx = np.argsort(ranked)[-5:][::-1]
            top_zones = []
            for flat in top_idx:
                y, x = divmod(int(flat), state.shape[1])
                if ranked[flat] >= 0:
                    top_zones.append({"x": x, "y": y,
                                      "score": round(float(ranked[flat]), 4)})
            w = weather[int(frame_index)]
            assignments = []
            unit_summaries = []
            for unit in frame["units"]:
                x, y = int(unit["x"]), int(unit["y"])
                dist = math.hypot(x - fire_center[1], y - fire_center[0])
                action = str(unit["action"])
                score = round(1.0 / (1.0 + dist), 4)
                if action == "firebreak":
                    reason = (f"Place a firebreak near the current fire centre; "
                              f"the unit is {dist:.1f} cells away.")
                else:
                    reason = (f"Move toward the current fire centre; "
                              f"the unit is {dist:.1f} cells away.")
                assignments.append({"unit_id": unit["id"], "action": action,
                                    "target": {"x": x, "y": y}, "score": score,
                                    "reason": reason})
                unit_summaries.append({"id": unit["id"], "type": unit["type"],
                                       "x": x, "y": y, "status": "available",
                                       "cooldown_steps": 0, "action": action})
            situation = {
                "time_min": int(frame["t"]),
                "fire": {"burning_cells": int(len(burning)),
                         "burned_cells": fire_area,
                         "growth_cells_since_previous_step": fire_area - previous_fire_area,
                         "center_xy": [round(float(fire_center[1]), 1),
                                       round(float(fire_center[0]), 1)]},
                "weather": {"wind_speed_ms": round(w.wind_speed_ms, 2),
                            "wind_dir_from_deg": round(w.wind_dir_deg, 1),
                            "temp_c": round(w.temp_c, 1), "rh_pct": round(w.rh_pct, 1),
                            "rain_mm": w.rain_mm},
                "top_risk_zones": top_zones,
                "units": unit_summaries,
                "current_assignments": assignments,
                "provenance": "testworld synthetic replay proxy; not production physics",
            }
            plan = {"assignments": assignments,
                    "rationale": "Prototype labels captured from the testworld replay policy.",
                    "provenance": "testworld synthetic replay proxy; not production optimiser"}
            rows.append({"situation_json": _safe_json(situation),
                         "plan_json": _safe_json(plan),
                         "provenance": "testworld_proxy"})
            if len(rows) >= n_rows:
                return rows
    return rows


def build_dataset(path: Path = DEFAULT_CSV, n_rows: int = 1200,
                  seed: int = 0) -> int:
    """Build deterministic local examples; does not call Adaption or spend credits."""
    rows = _build_rows(n_rows, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("situation_json", "plan_json", "provenance"))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def upload_dataset(path: Path = DEFAULT_CSV) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Build the local dataset first: {path}")
    uploaded = AdaptionGateway(ROOT).upload_dataset_file(path)
    dataset_id = str(uploaded.dataset_id)
    DATASET_META.parent.mkdir(parents=True, exist_ok=True)
    DATASET_META.write_text(json.dumps({"dataset_id": dataset_id,
                                        "source_rows": sum(1 for _ in path.open(encoding="utf-8")) - 1,
                                        "source": "testworld_proxy",
                                        "csv_path": str(path)}, indent=2), encoding="utf-8")
    return dataset_id


def _dataset_id() -> str:
    if os.environ.get("ADAPTION_DATASET_ID"):
        return os.environ["ADAPTION_DATASET_ID"]
    if not DATASET_META.is_file():
        raise RuntimeError("No uploaded dataset; run the upload command first")
    return str(json.loads(DATASET_META.read_text(encoding="utf-8"))["dataset_id"])


def estimate_adaptation() -> tuple[str, float, Any]:
    dataset_id = _dataset_id()
    estimate, credits = AdaptionGateway(ROOT).estimate_dataset_adaptation(
        dataset_id, MAPPING, _job_specification(dataset_id)
    )
    return dataset_id, credits, estimate


def _job_specification(dataset_id: str) -> dict[str, Any]:
    return {"max_rows": 1200,
            "idempotency_key": f"fireline-adaptive-data-{dataset_id}"}


def start_adaptation(max_credits: float = 100.0) -> dict[str, Any]:
    dataset_id = _dataset_id()
    if DATASET_META.is_file():
        current = json.loads(DATASET_META.read_text(encoding="utf-8"))
        if current.get("started") and current.get("run_id"):
            print(f"Adaptive Data run already recorded: {current['run_id']}; use wait or collect.")
            return {"started": True, "already_started": True,
                    "dataset_id": current.get("dataset_id", dataset_id),
                    "run_id": current["run_id"],
                    "estimated_credits": current.get("estimated_credits")}
    gateway = AdaptionGateway(ROOT)
    estimate, run, credits = gateway.start_dataset_adaptation(
        dataset_id, MAPPING, _job_specification(dataset_id), max_credits=max_credits
    )
    print(f"Adaptive Data estimate: {credits:g} credits; "
          f"about {float(estimate.estimated_minutes or 0):g} minutes")
    if run is None:
        print("Launch withheld: estimate exceeds the 100-credit approval threshold.")
        return {"started": False, "credits": credits, "dataset_id": dataset_id}

    reserved = getattr(run, "credits_reserved", None)
    result = {"started": True, "dataset_id": str(run.dataset_id or dataset_id),
              "run_id": str(run.run_id), "estimated_credits": credits,
              "credits_reserved": reserved, "status": "running"}
    DATASET_META.write_text(json.dumps({**json.loads(DATASET_META.read_text(encoding="utf-8")),
                                        **result}, indent=2), encoding="utf-8")
    print(f"Adaptive Data started: run {result['run_id']}")
    if reserved is not None:
        reserved = float(reserved)
        AdaptionGateway(ROOT).record_credit_reserve("adaptive-data", reserved,
                                                    result["run_id"])
        with (ROOT / "log.txt").open("a", encoding="utf-8") as handle:
            handle.write(f"[ADAPTION] reserved adaptive-data: {reserved:g} credits\n")
    return result


def collect_results() -> dict[str, Any]:
    """Collect the finished adaptation's evaluation and record reported spend."""
    info = json.loads(DATASET_META.read_text(encoding="utf-8"))
    if not info.get("started"):
        raise RuntimeError("No adaptation run is recorded")
    gateway = AdaptionGateway(ROOT)
    dataset_id = info.get("dataset_id") or info["source_dataset_id"]
    status = gateway.get_dataset_status(dataset_id)
    progress = getattr(status, "progress", None)
    progress_value = None
    if progress is not None:
        progress_value = ({name: progress.get(name)
                           for name in ("percent", "processed_rows", "total_rows")}
                          if isinstance(progress, dict) else
                          {name: getattr(progress, name, None)
                           for name in ("percent", "processed_rows", "total_rows")})
    result: dict[str, Any] = {"dataset_id": dataset_id,
                              "status": getattr(status, "status", "unknown"),
                              "row_count": getattr(status, "row_count", None),
                              "progress": progress_value}
    if result["status"] in {"succeeded", "completed"}:
        evaluation = gateway.get_dataset_evaluation(dataset_id)
        quality = getattr(evaluation, "quality", None)
        result["evaluation_status"] = getattr(evaluation, "status", "unknown")
        if quality:
            result["quality"] = {
                "status": getattr(evaluation, "status", None),
                "score_before": getattr(quality, "score_before", None),
                "score_after": getattr(quality, "score_after", None),
                "grade_before": getattr(quality, "grade_before", None),
                "grade_after": getattr(quality, "grade_after", None),
                "improvement_percent": getattr(quality, "improvement_percent", None),
            }
    result["actual_credits_spent"] = gateway.record_reported_dataset_spend(
        status, "adaptive-data", info.get("run_id"))
    DATASET_META.write_text(json.dumps({**info, **result}, indent=2), encoding="utf-8")
    return result


def wait_for_adaptation(timeout_s: float = 1800.0) -> dict[str, Any]:
    info = json.loads(DATASET_META.read_text(encoding="utf-8"))
    dataset_id = info.get("dataset_id")
    if not dataset_id or not info.get("started"):
        raise RuntimeError("No adaptation run is recorded")
    status = AdaptionGateway(ROOT).wait_dataset_completion(dataset_id, timeout_s)
    status_name = getattr(status, "status", "unknown")
    if status_name in {"pending", "running", "queued", "in_progress"}:
        return {"dataset_id": dataset_id, "status": status_name}
    return collect_results()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("smoke", help="exercise local generation without network or credits")
    build = sub.add_parser("build", help="build local synthetic trace rows")
    build.add_argument("--rows", type=int, default=1200)
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--out", type=Path, default=DEFAULT_CSV)
    upload = sub.add_parser("upload", help="upload the local CSV; this does not adapt it")
    upload.add_argument("--file", type=Path, default=DEFAULT_CSV)
    sub.add_parser("estimate", help="estimate and log without launching")
    sub.add_parser("start", help="estimate, log, then start only at <=100 credits")
    sub.add_parser("collect", help="read completion status and evaluation")
    wait = sub.add_parser("wait", help="wait for the current adaptation, then collect results")
    wait.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args(sys.argv[1:] or ["smoke"])
    if args.command == "smoke":
        with tempfile.TemporaryDirectory(prefix="fireline-adaption-") as directory:
            count = build_dataset(Path(directory) / "smoke.csv", 4, 1)
        print(f"adaption dataset smoke ok: {count} rows; no API calls")
    elif args.command == "build":
        count = build_dataset(args.out, args.rows, args.seed)
        print(f"Built {count} synthetic rows at {args.out}")
    elif args.command == "upload":
        print(f"Uploaded dataset {upload_dataset(args.file)}")
    elif args.command == "estimate":
        dataset_id, credits, estimate = estimate_adaptation()
        print(f"dataset={dataset_id} estimate={credits:g} credits minutes="
              f"{float(estimate.estimated_minutes or 0):g}")
    elif args.command == "start":
        start_adaptation()
    elif args.command == "wait":
        print(json.dumps(wait_for_adaptation(args.timeout), indent=2))
    else:
        print(json.dumps(collect_results(), indent=2))


if __name__ == "__main__":
    main()
