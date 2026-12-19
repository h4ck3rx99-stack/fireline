"""FastAPI router for GET /copilot/sitrep and POST /copilot/ask."""
from __future__ import annotations

from typing import Any, Callable

from fireline.copilot.commander import IncidentCommander, RUN_SCENARIO


def create_router(commander: IncidentCommander,
                  context_provider: Callable[[], dict[str, Any]],
                  scenario_runner: RUN_SCENARIO | None = None,
                  metrics_provider: Callable[[], dict[str, Any] | None] | None = None):
    """Create the copilot endpoints; the app owner mounts the returned router."""
    from fastapi import APIRouter, HTTPException

    router = APIRouter()

    @router.get("/copilot/sitrep")
    def get_sitrep() -> dict[str, str]:
        try:
            return {"sitrep": commander.sitrep(context_provider())}
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Situation summary unavailable") from exc

    @router.post("/copilot/ask")
    def post_ask(body: dict[str, Any]) -> dict[str, Any]:
        question = body.get("question")
        if not isinstance(question, str):
            raise HTTPException(status_code=422, detail="question must be a string")
        try:
            return commander.ask(question, context_provider(), scenario_runner,
                                 metrics_provider() if metrics_provider else None)
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Copilot request unavailable") from exc

    return router


def main() -> None:
    router = create_router(IncidentCommander(), lambda: {
        "time_min": 0, "fire": {}, "weather": {}, "units": [],
        "top_risk_zones": [], "current_assignments": [],
    })
    paths = sorted(route.path for route in router.routes)
    print("copilot API smoke ok:", ", ".join(paths))


if __name__ == "__main__":
    main()
