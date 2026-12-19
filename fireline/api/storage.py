"""Safe filesystem storage for replay JSON, cleaning reports, and eval summaries."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
DEFAULT_RUNS_DIR = Path("runs")
EVAL_CANDIDATES = ("eval_summary.json", "monte_carlo.json", "results.json")


def validate_run_id(run_id: str) -> str:
    if not RUN_ID_RE.match(run_id) or ".." in run_id:
        raise ValueError(f"Invalid run_id: {run_id!r}")
    return run_id


def _replay_summary(run_id: str, path: Path, data: dict[str, Any], runs_dir: Path) -> dict[str, Any]:
    meta = data.get("meta") or {}
    frames = data.get("frames") or []
    try:
        rel = str(path.relative_to(runs_dir.parent)).replace("\\", "/")
    except ValueError:
        rel = str(path).replace("\\", "/")
    return {
        "run_id": run_id,
        "scenario": meta.get("scenario", "unknown"),
        "seed": meta.get("seed", 0),
        "dt_min": meta.get("dt_min", 10),
        "n_frames": len(frames),
        "fake": bool(meta.get("fake", False)),
        "source": meta.get("source", "unknown"),
        "wind_shift_step": meta.get("wind_shift_step"),
        "metrics": data.get("metrics") or {},
        "path": rel,
        "mtime": path.stat().st_mtime,
    }


def _candidate_replay_files(runs_dir: Path) -> list[tuple[str, Path]]:
    """Return (run_id, replay_path) pairs discovered under runs_dir."""
    if not runs_dir.exists():
        return []
    found: list[tuple[str, Path]] = []
    seen_ids: set[str] = set()

    for sub in sorted(runs_dir.iterdir()):
        if not sub.is_dir():
            continue
        main_replay = sub / "replay.json"
        if main_replay.is_file():
            rid = sub.name
            if rid not in seen_ids:
                seen_ids.add(rid)
                found.append((rid, main_replay))
        # Also expose scenario variants like runs/testworld/replay_optimised.json
        for variant in sorted(sub.glob("replay_*.json")):
            suffix = variant.stem.removeprefix("replay_")
            rid = f"{sub.name}__{suffix}"
            if rid not in seen_ids and RUN_ID_RE.match(rid):
                seen_ids.add(rid)
                found.append((rid, variant))
    return found


def list_runs(runs_dir: Path = DEFAULT_RUNS_DIR) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for run_id, path in _candidate_replay_files(runs_dir):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        items.append(_replay_summary(run_id, path, data, runs_dir))
    # Sort newest simulated runs first, keeping testworld visible
    items.sort(key=lambda r: (r["run_id"].startswith("testworld"), -r["mtime"], r["run_id"]))
    return items


def resolve_replay_path(run_id: str, runs_dir: Path = DEFAULT_RUNS_DIR) -> Path | None:
    safe_id = validate_run_id(run_id)
    base = runs_dir.resolve()

    # Variant syntax: "<dir>__<suffix>" -> runs/<dir>/replay_<suffix>.json
    if "__" in safe_id:
        folder, suffix = safe_id.split("__", 1)
        cand = (runs_dir / folder / f"replay_{suffix}.json").resolve()
        if str(cand).startswith(str(base)) and cand.is_file():
            return cand

    direct = (runs_dir / safe_id / "replay.json").resolve()
    if str(direct).startswith(str(base)) and direct.is_file():
        return direct

    # Also allow lookup by meta.run_id if someone passes "fake_optimised_0"
    for _, path in _candidate_replay_files(runs_dir):
        try:
            meta = json.loads(path.read_text(encoding="utf-8")).get("meta") or {}
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("run_id") == safe_id:
            return path
    return None


def load_replay(run_id: str, runs_dir: Path = DEFAULT_RUNS_DIR) -> dict[str, Any] | None:
    path = resolve_replay_path(run_id, runs_dir)
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_replay(run_id: str, replay: dict[str, Any], runs_dir: Path = DEFAULT_RUNS_DIR) -> Path:
    safe_id = validate_run_id(run_id)
    target_dir = runs_dir / safe_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / "replay.json"
    tmp = target_dir / "replay.json.tmp"
    tmp.write_text(json.dumps(replay), encoding="utf-8")
    tmp.replace(target)
    return target


def load_cleaning_report(runs_dir: Path = DEFAULT_RUNS_DIR) -> dict[str, Any]:
    path = runs_dir / "cleaning_report.json"
    if not path.is_file():
        return {
            "available": False,
            "path": str(path).replace("\\", "/"),
            "message": "runs/cleaning_report.json has not been generated yet by the data pipeline.",
        }
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "available": False,
            "path": str(path).replace("\\", "/"),
            "message": f"Failed to parse cleaning_report.json: {exc}",
        }
    return {
        "available": True,
        "path": str(path).replace("\\", "/"),
        "report": report,
    }


def load_eval_results(runs_dir: Path = DEFAULT_RUNS_DIR) -> dict[str, Any] | None:
    for name in EVAL_CANDIDATES:
        path = runs_dir / name
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            return {"fake": False, "path": str(path).replace("\\", "/"), **data}
    return None
