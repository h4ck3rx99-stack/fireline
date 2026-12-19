"""FastAPI server for FIRELINE offline operations console."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fireline.api.context import CopilotContextStore
from fireline.api.simulator import make_synthetic_results, simulate_replay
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


class CopilotContextRequest(BaseModel):
    run_id: str | None = None
    frame_idx: int = 0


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

    @app.post("/copilot/context")
    def post_copilot_context(req: CopilotContextRequest) -> dict[str, Any]:
        ctx_store.update(req.run_id, req.frame_idx)
        return {"ok": True, "run_id": ctx_store.run_id, "frame_idx": ctx_store.frame_idx}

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

    @app.post("/simulate")
    def post_simulate(req: SimulateRequest) -> dict[str, Any]:
        if req.scenario not in SCENARIOS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid scenario '{req.scenario}'. Expected one of {list(SCENARIOS)}.",
            )
        replay = simulate_replay(scenario=req.scenario, seed=req.seed, overrides=req.overrides)
        run_id = str(replay["meta"]["run_id"])
        saved_path: str | None = None
        if req.save:
            path = save_replay(run_id, replay, runs_path)
            saved_path = str(path).replace("\\", "/")
            ctx_store.update(run_id, 0)
        return {
            "run_id": run_id,
            "scenario": req.scenario,
            "seed": req.seed,
            "backend": replay["meta"].get("backend", "unknown"),
            "saved_path": saved_path,
            "metrics": replay["metrics"],
            "replay": replay,
        }

    @app.post("/simulate/pair")
    def post_simulate_pair(req: SimulatePairRequest) -> dict[str, Any]:
        base = simulate_replay(scenario="baseline_greedy", seed=req.seed, overrides=req.overrides)
        opt = simulate_replay(scenario="optimised", seed=req.seed, overrides=req.overrides)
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
