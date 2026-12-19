"""FastAPI server for FIRELINE offline operations console."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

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


def create_app(
    runs_dir: Path | str = DEFAULT_RUNS_DIR,
    web_dist_dir: Path | str = DEFAULT_WEB_DIST,
) -> FastAPI:
    runs_path = Path(runs_dir)
    dist_path = Path(web_dist_dir)

    app = FastAPI(title="FIRELINE API", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "runs_dir": str(runs_path).replace("\\", "/"),
            "has_web_dist": (dist_path / "index.html").is_file(),
            "has_cleaning_report": (runs_path / "cleaning_report.json").is_file(),
            "has_eval_results": load_eval_results(runs_path) is not None,
            "sim_backend": "api_testworld_fallback",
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
        return {
            "run_id": run_id,
            "scenario": req.scenario,
            "seed": req.seed,
            "saved_path": saved_path,
            "metrics": replay["metrics"],
            "replay": replay,
        }

    @app.post("/simulate/pair")
    def post_simulate_pair(req: SimulatePairRequest) -> dict[str, Any]:
        base = simulate_replay(scenario="baseline_greedy", seed=req.seed, overrides=req.overrides)
        opt = simulate_replay(scenario="optimised", seed=req.seed, overrides=req.overrides)
        out: dict[str, Any] = {"seed": req.seed, "baseline_greedy": base, "optimised": opt}
        if req.save:
            save_replay(str(base["meta"]["run_id"]), base, runs_path)
            save_replay(str(opt["meta"]["run_id"]), opt, runs_path)
        out["run_ids"] = {
            "baseline_greedy": str(base["meta"]["run_id"]),
            "optimised": str(opt["meta"]["run_id"]),
        }
        return out

    @app.get("/results")
    def get_results() -> dict[str, Any]:
        real = load_eval_results(runs_path)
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
            "endpoints": ["/health", "/runs", "/runs/{id}/replay", "/simulate", "/results", "/cleaning-report"],
        }

    return app


app = create_app()
