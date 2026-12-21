"""FastAPI server for FIRELINE offline operations console."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fireline.api.context import CopilotContextStore
from fireline.api.simulator import make_synthetic_results, run_batch, simulate_replay
from fireline.api.upload import ingest_upload
from fireline.api.validate import MAX_LIVE_SEEDS, ScenarioError, validate_overrides, validate_scenario, validate_seed
from fireline.api.storage import (
    DEFAULT_RUNS_DIR,
    list_runs,
    load_cleaning_report,
    load_eval_results,
    load_replay,
    save_replay,
    validate_run_id,
)
from fireline.contracts import DEFAULT_UNIT_TYPES, METRIC_KEYS, SCENARIOS

DEFAULT_WEB_DIST = Path("web/dist")


class SimulateRequest(BaseModel):
    scenario: str = "optimised"
    seed: int = 0
    overrides: dict[str, Any] = Field(default_factory=dict)
    save: bool = True


class SimulatePairRequest(BaseModel):
    seed: int = 0
    overrides: dict[str, Any] = Field(default_factory=dict)
    save: bool = True


class SimulateBatchRequest(BaseModel):
    scenarios: list[str] = Field(default_factory=lambda: ["optimised"])
    seeds: int = 5
    seed_start: int = 0
    overrides: dict[str, Any] = Field(default_factory=dict)
    save: bool = True


class UploadRequest(BaseModel):
    kind: str = "terrain"          # terrain | weather | firms
    filename: str = "upload.csv"
    content: str = ""              # CSV text
    mapping: dict[str, str] = Field(default_factory=dict)   # canonical column -> uploaded column


class CopilotContextRequest(BaseModel):
    run_id: str | None = None
    frame_idx: int = 0
    scenario: dict[str, Any] | None = None   # current scenario-builder overrides


def _detect_sim_backend() -> str:
    try:
        import fireline.eval.runner  # noqa: F401
        return "eval_runner"
    except ImportError:
        return "api_testworld_fallback"


def create_app(
    runs_dir: Path | str = DEFAULT_RUNS_DIR,
    web_dist_dir: Path | str = DEFAULT_WEB_DIST,
    repo_root: Path | str | None = None,
) -> FastAPI:
    runs_path = Path(runs_dir)
    dist_path = Path(web_dist_dir)
    root_path = Path(repo_root) if repo_root is not None else runs_path.resolve().parent
    ctx_store = CopilotContextStore(runs_dir=runs_path)

    app = FastAPI(title="FIRELINE API", version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _scenario_runner(overrides: dict[str, Any]) -> dict[str, Any]:
        """Run a fast local what-if simulation for the Incident Commander copilot."""
        ov = dict(overrides or {})
        ov.setdefault("n_steps", 36)
        rep = simulate_replay(scenario="optimised", seed=0, overrides=ov)
        return dict(rep["metrics"])

    # Mount copilot router (GET /copilot/sitrep, POST /copilot/ask)
    copilot_mounted = False
    try:
        from fireline.copilot.api import create_router as create_copilot_router
        from fireline.copilot.commander import IncidentCommander

        app.include_router(
            create_copilot_router(
                commander=IncidentCommander(),
                context_provider=ctx_store.get_summary,
                metrics_provider=ctx_store.get_metrics,
            )
        )
        copilot_mounted = True
    except Exception as e:  # noqa: BLE001
        copilot_mounted = False
        print(f"[api] copilot router not mounted: {type(e).__name__}: {e}")

    # Mount Adaptive Data quality router (GET /adaption/quality)
    adaption_mounted = False
    try:
        from fireline.adaption.api import create_router as create_adaption_router

        app.include_router(create_adaption_router(root=root_path))
        adaption_mounted = True
    except Exception:  # noqa: BLE001
        adaption_mounted = False

    # Blackout dashboard (read-only): GET /blackout/scenarios, GET /blackout/{id}
    try:
        from fireline.api.blackout_routes import create_router as create_blackout_router

        app.include_router(create_blackout_router(root=root_path))
    except Exception as e:  # noqa: BLE001
        print(f"[api] blackout router not mounted: {type(e).__name__}: {e}")

    @app.post("/copilot/context")
    def post_copilot_context(req: CopilotContextRequest) -> dict[str, Any]:
        ctx_store.update(req.run_id, req.frame_idx)
        ctx_store.set_scenario(req.scenario)
        return {"ok": True, "run_id": ctx_store.run_id, "frame_idx": ctx_store.frame_idx}

    @app.on_event("startup")
    def _prewarm_pool() -> None:  # live-preview workers load the world once, off the request path
        import os
        import threading

        if os.environ.get("FIRELINE_NO_PREWARM") or os.environ.get("PYTEST_CURRENT_TEST"):
            return

        def warm() -> None:
            try:
                from fireline.api.simulator import get_pool, simulate_job
                pool = get_pool()
                for f in [pool.submit(simulate_job, "no_intervention", 0, {"n_steps": 12}, False) for _ in range(pool._max_workers)]:
                    f.result()
            except Exception:  # noqa: BLE001
                pass
        threading.Thread(target=warm, daemon=True).start()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "runs_dir": str(runs_path).replace("\\", "/"),
            "has_web_dist": (dist_path / "index.html").is_file(),
            "has_cleaning_report": (runs_path / "cleaning_report.json").is_file(),
            "has_eval_results": load_eval_results(runs_path) is not None,
            "sim_backend": _detect_sim_backend(),
            "copilot_mounted": copilot_mounted,
            "adaption_mounted": adaption_mounted,
            "scenarios": list(SCENARIOS),
            "metric_keys": list(METRIC_KEYS),
            "unit_types": list(DEFAULT_UNIT_TYPES.keys()),
        }

    @app.get("/runs")
    def get_runs() -> dict[str, Any]:
        runs = list_runs(runs_path)
        return {"runs": runs, "count": len(runs)}

    @app.get("/runs/{run_id}/replay")
    def get_run_replay(run_id: str) -> dict[str, Any]:
        try:
            validate_run_id(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        replay = load_replay(run_id, runs_path)
        if replay is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
        return replay

    def _clean(scenario: str, seed: Any, overrides: Any) -> tuple[str, int, dict[str, Any]]:
        try:
            return validate_scenario(scenario), validate_seed(seed), validate_overrides(overrides)
        except ScenarioError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def _simulate(scenario: str, seed: int, overrides: dict[str, Any]) -> dict[str, Any]:
        try:
            return simulate_replay(scenario=scenario, seed=seed, overrides=overrides)
        except ScenarioError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/runs/{run_id}/metrics")
    def get_run_metrics(run_id: str) -> dict[str, Any]:
        """Read-only: runs/<run_id>/metrics.json (e.g. the real-event IoU with/without assimilation)."""
        try:
            safe = validate_run_id(run_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        path = (runs_path / safe / "metrics.json").resolve()
        if not str(path).startswith(str(runs_path.resolve())) or not path.is_file():
            raise HTTPException(status_code=404, detail=f"No metrics.json for run '{safe}'")
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=500, detail="metrics.json is unreadable") from exc

    @app.post("/simulate")
    def post_simulate(req: SimulateRequest) -> dict[str, Any]:
        scenario, seed, ov = _clean(req.scenario, req.seed, req.overrides)
        replay = _simulate(scenario, seed, ov)
        run_id = str(replay["meta"]["run_id"])
        saved_path: str | None = None
        if req.save:
            path = save_replay(run_id, replay, runs_path)
            saved_path = str(path).replace("\\", "/")
            ctx_store.update(run_id, 0)
        return {
            "run_id": run_id,
            "scenario": scenario,
            "seed": seed,
            "backend": replay["meta"].get("backend", "unknown"),
            "saved_path": saved_path,
            "metrics": replay["metrics"],
            "replay": replay,
        }

    @app.post("/simulate/batch")
    def post_simulate_batch(req: SimulateBatchRequest) -> dict[str, Any]:
        """Live preview: several strategies x up to 5 seeds. Replays returned for seed_start only."""
        if not 1 <= req.seeds <= MAX_LIVE_SEEDS:
            raise HTTPException(status_code=422, detail=f"seeds must be between 1 and {MAX_LIVE_SEEDS} for live preview")
        if not req.scenarios or len(set(req.scenarios)) != len(req.scenarios) or len(req.scenarios) > len(SCENARIOS):
            raise HTTPException(status_code=422, detail="scenarios must be a non-empty list of distinct strategies")
        first = None
        for sc in req.scenarios:
            first = _clean(sc, req.seed_start, req.overrides)
        _, _, ov = first
        out: dict[str, Any] = {"n_seeds": req.seeds, "seed_start": req.seed_start, "scenarios": {}, "run_ids": {}, "replays": {},
                               "label": f"live preview, {req.seeds} seeds; official results use 30"}
        jobs = [(sc, req.seed_start + k) for sc in req.scenarios for k in range(req.seeds)]
        for _, sd in jobs:
            validate_seed(sd)
        try:
            res = run_batch(jobs, ov, req.seed_start)
        except ScenarioError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        by_sc: dict[str, list[dict[str, Any]]] = {sc: [] for sc in req.scenarios}
        for (sc, sd), (rep, rid, metrics) in zip(jobs, res):
            by_sc[sc].append({"seed": sd, "metrics": metrics})
            if rep is not None:
                out["replays"][sc] = rep
                out["run_ids"][sc] = rid
                if req.save:
                    save_replay(rid, rep, runs_path)
        for sc, per_seed in by_sc.items():
            keys = [m for m in per_seed[0]["metrics"] if isinstance(per_seed[0]["metrics"][m], (int, float))]
            mean = {m: sum(p["metrics"][m] for p in per_seed) / len(per_seed) for m in keys}
            out["scenarios"][sc] = {"per_seed": per_seed, "mean": mean}
        if req.save and out["run_ids"]:
            ctx_store.update(next(iter(out["run_ids"].values())), 0)
        return out

    @app.post("/data/upload")
    def post_data_upload(req: UploadRequest) -> dict[str, Any]:
        """Run an uploaded CSV through the schema-driven cleaner in a temp dir. Never touches data/processed or schema.yaml."""
        try:
            return ingest_upload(req.kind, req.filename, req.content, req.mapping)
        except ScenarioError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/simulate/pair")
    def post_simulate_pair(req: SimulatePairRequest) -> dict[str, Any]:
        _, seed, ov = _clean("optimised", req.seed, req.overrides)
        base = _simulate("baseline_greedy", seed, ov)
        opt = _simulate("optimised", seed, ov)
        out: dict[str, Any] = {
            "seed": req.seed,
            "backend": opt["meta"].get("backend", "unknown"),
            "baseline_greedy": base,
            "optimised": opt,
        }
        if req.save:
            save_replay(str(base["meta"]["run_id"]), base, runs_path)
            save_replay(str(opt["meta"]["run_id"]), opt, runs_path)
            ctx_store.update(str(opt["meta"]["run_id"]), 0)
        out["run_ids"] = {
            "baseline_greedy": str(base["meta"]["run_id"]),
            "optimised": str(opt["meta"]["run_id"]),
        }
        return out

    @app.get("/results")
    def get_results(run: str = Query(default="real")) -> dict[str, Any]:
        real = load_eval_results(runs_path, run=run)
        if real is not None:
            return real
        return make_synthetic_results(n_seeds=30)

    @app.get("/cleaning-report")
    def get_cleaning_report() -> dict[str, Any]:
        return load_cleaning_report(runs_path)

    # Static UI serving (after all API routes so nothing shadows them)
    if (dist_path / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=dist_path / "assets"), name="assets")

    @app.get("/")
    def serve_index():
        index = dist_path / "index.html"
        if index.is_file():
            return FileResponse(index)
        return {
            "message": "FIRELINE API running. Build web/ with `npm run build` to serve the offline UI.",
            "endpoints": [
                "/health", "/runs", "/runs/{id}/replay", "/simulate", "/simulate/pair",
                "/results", "/cleaning-report", "/adaption/quality",
                "/copilot/sitrep", "/copilot/ask", "/copilot/context",
            ],
        }

    return app


app = create_app()
