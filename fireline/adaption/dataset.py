"""Build and submit instruction rows from real Fireline optimiser runs."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import numpy as np

from fireline.agents.summary import situation_summary
from fireline.adaption.client import AdaptionGateway
from fireline.eval import runner


ROOT = Path(__file__).resolve().parents[2]
DATASET_META = ROOT / "runs" / "adaption_dataset.json"
DEFAULT_CSV = ROOT / "runs" / "adaption_training.csv"
MAPPING = {"prompt": "prompt", "completion": "completion",
           "context": ["provenance", "seed", "weather_variant", "fleet_variant", "step"]}
SAMPLES_PER_RUN = 36
DEFAULT_SEEDS = 8


def _safe_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _fleet_variants(base: dict[str, int]) -> list[tuple[str, dict[str, int]]]:
    lean = {name: max(1, int(count) // 2) for name, count in base.items() if count > 0}
    full = {name: int(count) for name, count in base.items() if count > 0}
    return [("lean", lean), ("full", full)]


def _weather_variants(sc: dict[str, Any], series: list[Any] | None,
                      n_steps: int) -> list[tuple[str, dict[str, Any], list[Any] | None]]:
    """Use distinct recorded weather windows where possible, plus a shifted fallback."""
    variants: list[tuple[str, dict[str, Any], list[Any] | None]] = []
    if series and len(series) >= n_steps:
        starts = sorted(set(np.linspace(0, len(series) - n_steps, 3, dtype=int).tolist()))
        for index, start in enumerate(starts):
            window = series[start:start + n_steps]
            timestamp = next((item.timestamp_utc for item in window
                              if item.timestamp_utc), None)
            if len(window) == n_steps and timestamp:
                cfg = copy.deepcopy(sc)
                cfg.setdefault("weather", {})["source"] = "data"
                cfg["weather"]["start_utc"] = timestamp
                variants.append((f"raw_window_{index}", cfg, series))
    if len(variants) < 2:
        cfg = copy.deepcopy(sc)
        cfg.setdefault("weather", {})["source"] = "fixed"
        variants.append(("seeded_shift", cfg, None))
    return variants[:3]


def build_rows(n_rows: int | None = None, seed: int = 0, *, world: str = "raw",
               raw_dir: str | Path = "data/raw", seeds: int = DEFAULT_SEEDS,
               step_interval: int = 2) -> list[dict[str, str]]:
    """Run the real engine and optimiser, retaining the optimiser's Action.reason labels.

    Production defaults load only local raw data. ``world='test'`` exists for a quick
    module smoke and still uses the real simulator and optimiser.
    """
    if step_interval < 1 or seeds < 1:
        raise ValueError("step_interval and seeds must be positive")
    grid0, series = runner.load_world(world, str(raw_dir) if world == "raw" else None,
                                      seed=seed)
    scenario = runner.load_yaml("scenario.yaml")
    scenario["n_steps"] = int(scenario.get("n_steps", 72))
    unit_cfg = runner.load_yaml("units.yaml")
    types = runner.unit_types_from_cfg(unit_cfg)
    base_fleet = unit_cfg.get("fleet") or {"ground_crew": 2, "engine": 2,
                                             "dozer": 1, "air_tanker": 1}
    hr_score = grid0.ignition_prob * grid0.value * grid0.burnable
    high_risk = hr_score >= np.quantile(hr_score[grid0.burnable],
                                       scenario.get("high_risk_quantile", 0.8))
    high_risk &= grid0.burnable
    n_steps = scenario["n_steps"]
    weather_variants = _weather_variants(scenario, series, n_steps)
    fleets = _fleet_variants(base_fleet)
    rows: list[dict[str, str]] = []
    original_policy = runner.OptimisedPolicy

    for weather_name, weather_cfg, weather_series in weather_variants:
        for fleet_name, fleet in fleets:
            for run_seed in range(seed, seed + seeds):
                weather = runner.make_weather(
                    weather_cfg, n_steps, run_seed,
                    shift=("shift" in weather_name), series=weather_series)
                captured: list[dict[str, Any]] = []

                class CapturingOptimiser(original_policy):
                    def plan(self, t, grid, current_weather, units, unit_types):
                        actions = super().plan(t, grid, current_weather, units, unit_types)
                        burned_ha = float(np.isin(grid.state, (1, 2)).sum() * 0.01)
                        previous = getattr(self, "_previous_burned_ha", None)
                        if t % step_interval == 0:
                            full_summary = situation_summary(
                                t, grid, current_weather, units, unit_types, plan=actions,
                                prev_burned_ha=previous, p_arrive=self._p_arrive)
                            labels = full_summary.pop("assignments")
                            captured.append({"step": t, "prompt": _safe_json(full_summary),
                                             "completion": _safe_json({"assignments": labels})})
                        self._previous_burned_ha = burned_ha
                        return actions

                # run_one constructs its optimiser internally; the temporary class hook captures
                # the exact plans passed to UnitController without changing their contents.
                runner.OptimisedPolicy = CapturingOptimiser
                try:
                    runner.run_one("optimised", grid0, weather, run_seed, weather_cfg,
                                   types, fleet, high_risk,
                                   run_id=f"adaption_{weather_name}_{fleet_name}_{run_seed}")
                finally:
                    runner.OptimisedPolicy = original_policy

                for item in captured:
                    rows.append({"prompt": item["prompt"], "completion": item["completion"],
                                 "provenance": "raw_optimised_run", "seed": str(run_seed),
                                 "weather_variant": weather_name,
                                 "fleet_variant": fleet_name, "step": str(item["step"])})
                    if n_rows is not None and len(rows) >= n_rows:
                        return rows
    return rows


def build_dataset(path: Path = DEFAULT_CSV, n_rows: int | None = None,
                  seed: int = 0, *, world: str = "raw", raw_dir: str | Path = "data/raw",
                  seeds: int = DEFAULT_SEEDS, step_interval: int = 2) -> int:
    """Build deterministic local examples from real runs; no API call or credit spend."""
    rows = build_rows(n_rows, seed, world=world, raw_dir=raw_dir, seeds=seeds,
                      step_interval=step_interval)
    if not rows:
        raise RuntimeError("The optimiser produced no training rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ("prompt", "completion", "provenance", "seed", "weather_variant",
               "fleet_variant", "step")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _read_manifest() -> dict[str, Any]:
    if not DATASET_META.is_file():
        return {}
    try:
        value = json.loads(DATASET_META.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def upload_dataset(path: Path = DEFAULT_CSV) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Build the local dataset first: {path}")
    previous = _read_manifest()
    if previous.get("dataset_id"):
        history = list(previous.get("history") or [])
        if previous.get("started") and not any(
                item.get("dataset_id") == previous["dataset_id"] for item in history):
            history.append({key: value for key, value in previous.items()
                            if key != "history"})
    else:
        history = list(previous.get("history") or [])
    uploaded = AdaptionGateway(ROOT).upload_dataset_file(path)
    dataset_id = str(uploaded.dataset_id)
    with path.open(encoding="utf-8", newline="") as handle:
        source_rows = sum(1 for _ in csv.DictReader(handle))
    DATASET_META.parent.mkdir(parents=True, exist_ok=True)
    DATASET_META.write_text(json.dumps({"dataset_id": dataset_id,
                                        "source_rows": source_rows,
                                        "source": "raw_optimized_runs",
                                        "csv_path": str(path), "history": history},
                                       indent=2), encoding="utf-8")
    return dataset_id


def _dataset_id() -> str:
    if os.environ.get("ADAPTION_DATASET_ID"):
        return os.environ["ADAPTION_DATASET_ID"]
    info = _read_manifest()
    if not info.get("dataset_id"):
        raise RuntimeError("No uploaded dataset; run the upload command first")
    return str(info["dataset_id"])


def _source_rows(dataset_id: str) -> int:
    info = _read_manifest()
    if dataset_id == info.get("dataset_id"):
        return int(info.get("source_rows") or 1200)
    for previous in info.get("history") or []:
        if dataset_id == previous.get("dataset_id"):
            return int(previous.get("source_rows") or 1200)
    return 1200


def _job_specification(dataset_id: str) -> dict[str, Any]:
    return {"max_rows": _source_rows(dataset_id),
            "idempotency_key": f"fireline-adaptive-data-{dataset_id}"}


def estimate_adaptation() -> tuple[str, float, Any]:
    dataset_id = _dataset_id()
    estimate, credits = AdaptionGateway(ROOT).estimate_dataset_adaptation(
        dataset_id, MAPPING, _job_specification(dataset_id)
    )
    return dataset_id, credits, estimate


def start_adaptation(max_credits: float = 100.0) -> dict[str, Any]:
    dataset_id = _dataset_id()
    current = _read_manifest()
    if current.get("dataset_id") == dataset_id and current.get("started") and current.get("run_id"):
        print(f"Adaptive Data run already recorded: {current['run_id']}; use wait or collect.")
        return {"started": True, "already_started": True,
                "dataset_id": dataset_id, "run_id": current["run_id"],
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

    result = {"started": True, "dataset_id": str(run.dataset_id or dataset_id),
              "run_id": str(run.run_id), "estimated_credits": credits,
              "credits_reserved": getattr(run, "credits_reserved", None), "status": "running"}
    DATASET_META.write_text(json.dumps({**current, **result}, indent=2), encoding="utf-8")
    print(f"Adaptive Data started: run {result['run_id']}")
    reserved = result["credits_reserved"]
    if reserved is not None:
        reserved = float(reserved)
        gateway.record_credit_reserve("adaptive-data", reserved, result["run_id"])
        with (ROOT / "log.txt").open("a", encoding="utf-8") as handle:
            handle.write(f"[ADAPTION] reserved adaptive-data: {reserved:g} credits\n")
    return result


def _collect_record(info: dict[str, Any]) -> dict[str, Any]:
    if not info.get("started"):
        return info
    gateway = AdaptionGateway(ROOT)
    dataset_id = info.get("dataset_id") or info.get("source_dataset_id")
    status = gateway.get_dataset_status(dataset_id)
    progress = getattr(status, "progress", None)
    progress_value = None
    if progress is not None:
        progress_value = ({name: progress.get(name)
                           for name in ("percent", "processed_rows", "total_rows")}
                          if isinstance(progress, dict) else
                          {name: getattr(progress, name, None)
                           for name in ("percent", "processed_rows", "total_rows")})
    result: dict[str, Any] = {**info, "dataset_id": dataset_id,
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
    if result.get("actual_credits_spent") is None:
        result["actual_credits_spent"] = gateway.record_reported_dataset_spend(
            status, "adaptive-data", result.get("run_id"))
    return result


def collect_results() -> dict[str, Any]:
    """Refresh status/evaluation for the current dataset and previously launched runs."""
    info = _read_manifest()
    if not info:
        raise RuntimeError("No dataset manifest is recorded")
    latest = _collect_record(info)
    history = [_collect_record(item) for item in info.get("history", [])]
    latest["history"] = history
    DATASET_META.write_text(json.dumps(latest, indent=2), encoding="utf-8")
    return latest


def wait_for_adaptation(timeout_s: float = 1800.0) -> dict[str, Any]:
    info = _read_manifest()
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
    sub.add_parser("smoke", help="exercise a small real-optimiser run without network or credits")
    build = sub.add_parser("build", help="build rows from local real-engine optimiser runs")
    build.add_argument("--rows", type=int, default=None)
    build.add_argument("--seeds", type=int, default=DEFAULT_SEEDS)
    build.add_argument("--seed", type=int, default=0)
    build.add_argument("--world", choices=("raw", "test"), default="raw")
    build.add_argument("--raw", type=Path, default=ROOT / "data" / "raw")
    build.add_argument("--out", type=Path, default=DEFAULT_CSV)
    upload = sub.add_parser("upload", help="upload compact prompt/label rows, not raw data")
    upload.add_argument("--file", type=Path, default=DEFAULT_CSV)
    sub.add_parser("estimate", help="estimate and log without launching")
    sub.add_parser("start", help="estimate, log, then start only at <=100 credits")
    sub.add_parser("collect", help="read run status and before/after quality")
    wait = sub.add_parser("wait", help="wait for the current adaptation, then collect results")
    wait.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args(sys.argv[1:] or ["smoke"])
    if args.command == "smoke":
        original_load_yaml = runner.load_yaml
        def smoke_config(name: str, path: Path | None = None) -> dict[str, Any]:
            if name == "scenario.yaml":
                return {"n_steps": 6, "ignitions": 1, "burn_steps": 3,
                        "dispatch_delay_steps": 0,
                        "weather": {"source": "fixed", "wind_speed_ms": 4.0,
                                    "wind_dir_deg": 270.0},
                        "optimiser": {"replan_every": 3, "horizon": 2,
                                      "members": 1, "w_priority": 1.0}}
            return {"fleet": {"engine": 1}, "types": {
                "engine": {"speed_cells_per_step": 2.0, "capacity": 4,
                           "action_cost": 1.0, "cooldown_steps": 0,
                           "can_enter_slope_max": 30,
                           "actions": ["move", "wet_line", "direct_attack", "refill"]}}}
        runner.load_yaml = smoke_config
        try:
            with tempfile.TemporaryDirectory(prefix="fireline-adaption-") as directory:
                count = build_dataset(Path(directory) / "smoke.csv", 4, 1,
                                      world="test", seeds=1, step_interval=2)
        finally:
            runner.load_yaml = original_load_yaml
        print(f"adaption dataset smoke ok: {count} real-optimiser rows; no API calls")
    elif args.command == "build":
        count = build_dataset(args.out, args.rows, args.seed, world=args.world,
                              raw_dir=args.raw, seeds=args.seeds)
        print(f"Built {count} real-optimiser rows at {args.out}")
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
