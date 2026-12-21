"""Safe filesystem storage for replay JSON, cleaning reports, and eval summaries."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

from fireline.contracts import METRIC_KEYS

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
        "folder": path.parent.name,
        "scenario": meta.get("scenario", "unknown"),
        "weather_mode": meta.get("weather") or meta.get("weather_mode") or ("wind_shift" if path.stem.endswith("_wind_shift") else "steady"),
        "seed": meta.get("seed", 0),
        "dt_min": meta.get("dt_min", 10),
        "n_frames": len(frames),
        "fake": bool(meta.get("fake", False)),
        "source": meta.get("source") or meta.get("world") or "unknown",
        "backend": meta.get("backend") or meta.get("sim") or "unknown",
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
        # Expose scenario variants like runs/real/replay_optimised.json & replay_optimised_wind_shift.json
        for variant in sorted(sub.glob("replay_*.json")):
            suffix = variant.stem.removeprefix("replay_")
            rid = f"{sub.name}__{suffix}"
            if rid not in seen_ids and RUN_ID_RE.match(rid):
                seen_ids.add(rid)
                found.append((rid, variant))
    return found


# path -> ((mtime_ns, size), summary): replays are ~2 MB each, so don't re-parse unchanged files
_SUMMARY_CACHE: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}


def list_runs(runs_dir: Path = DEFAULT_RUNS_DIR) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for run_id, path in _candidate_replay_files(runs_dir):
        key = f"{run_id}|{path.resolve()}"
        try:
            st = path.stat()
            stamp = (st.st_mtime_ns, st.st_size)
            hit = _SUMMARY_CACHE.get(key)
            if hit is None or hit[0] != stamp:
                data = json.loads(path.read_text(encoding="utf-8"))
                hit = (stamp, _replay_summary(run_id, path, data, runs_dir))
                _SUMMARY_CACHE[key] = hit
        except (OSError, json.JSONDecodeError):
            continue
        items.append(copy.deepcopy(hit[1]))
    # Prioritize real pipeline runs first, then simulated runs, then testworld
    def _sort_key(r: dict[str, Any]) -> tuple[int, float, str]:
        rid = r["run_id"]
        if rid == "real" or rid.startswith("real__"):
            group = 0
        elif rid == "testworld" or rid.startswith("testworld__"):
            group = 2
        else:
            group = 1
        return (group, -r["mtime"], rid)

    items.sort(key=_sort_key)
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

    # Also allow lookup by meta.run_id if someone passes "real_steady_optimised_0"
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


def list_eval_runs(runs_dir: Path = DEFAULT_RUNS_DIR) -> list[str]:
    if not runs_dir.exists():
        return []
    names: list[str] = []
    for sub in sorted(runs_dir.iterdir()):
        if not sub.is_dir():
            continue
        if (sub / "summary_steady.json").is_file() or (sub / "summary_wind_shift.json").is_file():
            names.append(sub.name)
    # Put 'real' first if present
    if "real" in names:
        names.remove("real")
        names.insert(0, "real")
    return names


def _discover_replays_in_run(run_dir: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not run_dir.is_dir():
        return out
    folder = run_dir.name
    for p in sorted(run_dir.glob("replay_*.json")):
        suffix = p.stem.removeprefix("replay_")
        out[suffix] = f"{folder}__{suffix}"
    return out


def load_eval_results(runs_dir: Path = DEFAULT_RUNS_DIR, run: str = "real") -> dict[str, Any] | None:
    available = list_eval_runs(runs_dir)
    chosen: str | None = None
    if run and RUN_ID_RE.match(run) and run in available:
        chosen = run
    elif "real" in available:
        chosen = "real"
    elif available:
        chosen = available[0]

    if chosen is not None:
        run_dir = runs_dir / chosen
        steady_path = run_dir / "summary_steady.json"
        shift_path = run_dir / "summary_wind_shift.json"
        steady = json.loads(steady_path.read_text(encoding="utf-8")) if steady_path.is_file() else None
        wind_shift = json.loads(shift_path.read_text(encoding="utf-8")) if shift_path.is_file() else None
        primary = steady or wind_shift
        if primary is not None:
            return {
                "fake": False,
                "run": chosen,
                "available_runs": available,
                "world": primary.get("world"),
                "n_seeds": primary.get("n_seeds"),
                "seconds": primary.get("seconds"),
                "metric_keys": list(METRIC_KEYS),
                "steady": steady,
                "wind_shift": wind_shift,
                "scenarios": (steady or {}).get("scenarios") or (wind_shift or {}).get("scenarios") or {},
                "paired_opt_minus_base": (steady or {}).get("paired_opt_minus_base") or (wind_shift or {}).get("paired_opt_minus_base") or {},
                "replays": _discover_replays_in_run(run_dir),
                "paths": {
                    "steady": str(steady_path).replace("\\", "/") if steady_path.is_file() else None,
                    "wind_shift": str(shift_path).replace("\\", "/") if shift_path.is_file() else None,
                },
            }

    # Legacy single-file summary fallback
    for name in EVAL_CANDIDATES:
        path = runs_dir / name
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            return {"fake": False, "run": path.stem, "available_runs": available, "path": str(path).replace("\\", "/"), **data}
    return None
