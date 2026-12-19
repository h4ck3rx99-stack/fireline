from __future__ import annotations

from fastapi import APIRouter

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
