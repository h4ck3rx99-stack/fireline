"""Read-only Blackout dashboard routes: GET /blackout/scenarios, GET /blackout/{scenario_id}.

Serves outputs/blackout/dashboard_<id>.json (written by the lead's pipeline). If a scenario is absent there,
a synthetic fixture in runs/blackout_fixture/ (web/scripts/blackout_fixture.py) is served instead, flagged
"fixture": true. scenario_id is whitelisted by regex AND must match a file name found by listing the directories,
so no user text ever reaches a path.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

_ID = re.compile(r"^[A-Za-z0-9_]{1,32}$")
_PREFIX = "dashboard_"


def create_router(root: Path | str) -> APIRouter:
    root = Path(root)
    dirs = [root / "outputs" / "blackout", root / "runs" / "blackout_fixture"]   # real outputs win over fixtures
    router = APIRouter(prefix="/blackout", tags=["blackout"])

    def _index() -> dict[str, Path]:
        found: dict[str, Path] = {}
        for d in reversed(dirs):                       # later (higher priority) overwrites earlier
            if d.is_dir():
                for p in d.glob(_PREFIX + "*.json"):
                    sid = p.stem[len(_PREFIX):]
                    if _ID.match(sid):
                        found[sid] = p
        return found

    @router.get("/scenarios")
    def scenarios() -> dict[str, Any]:
        idx = _index()
        return {"scenarios": [{"scenario_id": s, "fixture": p.parent.name == "blackout_fixture"} for s, p in sorted(idx.items())]}

    @router.get("/{scenario_id}")
    def scenario(scenario_id: str) -> dict[str, Any]:
        if not _ID.match(scenario_id):
            raise HTTPException(status_code=400, detail="invalid scenario id")
        path = _index().get(scenario_id)
        if path is None:
            raise HTTPException(status_code=404, detail=f"no dashboard for scenario {scenario_id}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise HTTPException(status_code=500, detail=f"dashboard unreadable: {type(e).__name__}") from e
        data.setdefault("fixture", path.parent.name == "blackout_fixture")
        return data

    return router
