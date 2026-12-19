from __future__ import annotations

from fastapi import APIRouter

import fireline.copilot.api as copilot_api
from fireline.copilot.api import create_router as create_copilot_router
from fireline.copilot.commander import IncidentCommander


class OfflineGateway:
    def generate(self, prompt, instructions, fallback, max_output_tokens=700):
        return fallback


def test_copilot_router_exposes_ui_contract_paths():
    router = create_copilot_router(IncidentCommander(OfflineGateway()), lambda: {})
    assert isinstance(router, APIRouter)
    routes = {route.path: route.methods for route in router.routes}
    assert "/copilot/sitrep" in routes and "GET" in routes["/copilot/sitrep"]
    assert "/copilot/ask" in routes and "POST" in routes["/copilot/ask"]


def test_live_context_is_converted_with_shared_situation_summary(monkeypatch):
    class CapturingCommander:
        def sitrep(self, summary):
            self.summary = summary
            return "offline sitrep"

    commander = CapturingCommander()
    raw = {"t": 3, "grid": object(), "weather": type("W", (), {"t_min": 30})(),
           "units": [], "unit_types": {}, "plan": []}
    expected = {"t_min": 30, "fire": {}, "wind": {}, "assignments": []}
    monkeypatch.setattr(copilot_api, "situation_summary",
                        lambda *args, **kwargs: expected)
    router = create_copilot_router(commander, lambda: raw)
    route = next(route for route in router.routes if route.path == "/copilot/sitrep")
    assert route.endpoint() == {"sitrep": "offline sitrep", "source": "template",
                                "source_label": "template"}
    assert commander.summary is expected


def test_copilot_ask_always_exposes_source():
    class CapturingCommander:
        def ask(self, question, summary, scenario_runner, current_metrics):
            return {"answer": "local answer", "source": "offline_commander"}

    router = create_copilot_router(CapturingCommander(), lambda: {})
    route = next(route for route in router.routes if route.path == "/copilot/ask")
    assert route.endpoint({"question": "What is the situation?"}) == {
        "answer": "local answer", "source": "offline_commander",
        "source_label": "offline commander (Adaption-trained)"}
