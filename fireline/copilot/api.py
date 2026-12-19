"""FastAPI router for GET /copilot/sitrep and POST /copilot/ask."""
from __future__ import annotations

from typing import Any, Callable

from fireline.agents.summary import situation_summary
from fireline.copilot.commander import IncidentCommander, run_optimized_what_if


def _source_label(source: str) -> str:
    if source == "offline_commander":
        return "offline commander (Adaption-trained)"
    return source


def create_router(commander: IncidentCommander,
                  context_provider: Callable[[], dict[str, Any]],
                  simulation_context_provider: Callable[[], dict[str, Any]] | None = None,
                  metrics_provider: Callable[[], dict[str, Any] | None] | None = None):
    """Create endpoints around a canonical situation and optional real-run context.

    ``context_provider`` should return ``fireline.agents.summary.situation_summary`` output.
    What-if requests use ``simulation_context_provider`` to get the local starting grid,
    weather forecast, seed, fleet, and scenario; the route always calls runner.run_one.
    """
    from fastapi import APIRouter, HTTPException

    router = APIRouter()

    def current_situation() -> dict[str, Any]:
        snapshot = context_provider()
        if all(key in snapshot for key in ("t_min", "fire", "wind", "assignments")):
            return snapshot
        if all(key in snapshot for key in ("grid", "weather", "units", "unit_types")):
            weather = snapshot["weather"]
            return situation_summary(
                int(snapshot.get("t", weather.t_min // 10)), snapshot["grid"], weather,
                snapshot["units"], snapshot["unit_types"], plan=snapshot.get("plan"),
                prev_burned_ha=snapshot.get("prev_burned_ha"),
                p_arrive=snapshot.get("p_arrive"))
        return snapshot

    @router.get("/copilot/sitrep")
    def get_sitrep() -> dict[str, Any]:
        try:
            summary = current_situation()
            with_source = getattr(commander, "sitrep_with_source", None)
            if callable(with_source):
                result = with_source(summary)
            else:
                result = {"sitrep": commander.sitrep(summary), "source": "template"}
            result["source_label"] = _source_label(result.get("source", "template"))
            return result
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Situation summary unavailable") from exc

    @router.post("/copilot/ask")
    def post_ask(body: dict[str, Any]) -> dict[str, Any]:
        question = body.get("question")
        if not isinstance(question, str):
            raise HTTPException(status_code=422, detail="question must be a string")
        try:
            summary = current_situation()
            run_scenario = (lambda overrides: run_optimized_what_if(
                overrides, simulation_context_provider())) if simulation_context_provider else None
            result = commander.ask(question, summary, run_scenario,
                                   metrics_provider() if metrics_provider else None)
            result.setdefault("source", "template")
            result["source_label"] = _source_label(result["source"])
            return result
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Copilot request unavailable") from exc

    return router


def main() -> None:
    router = create_router(IncidentCommander(), lambda: {
        "t_min": 0, "fire": {}, "wind": {}, "units": [],
        "top_risk_zones": [], "assignments": [],
    })
    paths = sorted(route.path for route in router.routes)
    print("copilot API smoke ok:", ", ".join(paths))


if __name__ == "__main__":
    main()
