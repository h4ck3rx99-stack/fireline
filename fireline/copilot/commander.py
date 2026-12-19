"""Incident Commander copilot with local simulation truth and offline fallback."""
from __future__ import annotations

import json
import math
import re
from typing import Any, Callable

import numpy as np

from fireline.adaption.client import AdaptionGateway
from fireline.contracts import GridState, Unit, UnitType, Weather


RUN_SCENARIO = Callable[[dict[str, Any]], dict[str, Any]]


def _plain(value: Any) -> Any:
    if hasattr(value, "value"):
        return value.value
    return value


def build_situation_summary(grid: GridState, weather: Weather, units: list[Unit],
                            unit_types: dict[str, UnitType],
                            assignments: list[Any] | None = None,
                            risk: np.ndarray | None = None,
                            growth_cells: int | None = None,
                            warnings: list[str] | None = None) -> dict[str, Any]:
    """Convert shared contracts into a compact, JSON-safe commander context."""
    burning = np.argwhere(grid.state == 1)
    perimeter = int(len(burning))
    center = (burning.mean(axis=0) if perimeter else np.array([32.0, 32.0]))
    risk_layer = np.asarray(risk if risk is not None else grid.ignition_prob,
                            dtype=np.float32)
    candidates = grid.burnable & (grid.state == 0)
    scores = np.where(candidates, risk_layer, -1).ravel()
    top = np.argsort(scores)[-5:][::-1]
    zones = []
    for flat in top:
        if scores[flat] < 0:
            continue
        y, x = divmod(int(flat), grid.shape[1])
        zones.append({"x": x, "y": y, "score": round(float(scores[flat]), 4)})

    assignment_by_id: dict[str, Any] = {}
    for assignment in assignments or []:
        if isinstance(assignment, dict):
            assignment_by_id[str(assignment.get("unit_id", ""))] = assignment
        else:
            assignment_by_id[str(getattr(assignment, "unit_id", ""))] = assignment
    unit_rows = []
    assignment_rows = []
    for unit in units:
        unit_type = unit_types.get(unit.type)
        assigned = assignment_by_id.get(unit.id)
        if isinstance(assigned, dict):
            action = assigned.get("kind", assigned.get("action", "idle"))
            target = assigned.get("target", [unit.x, unit.y])
            score = float(assigned.get("score", assigned.get("priority", 0.0)))
            reason = str(assigned.get("reason", ""))
        elif assigned is not None:
            action = _plain(getattr(assigned, "kind", "idle"))
            target = getattr(assigned, "target", (unit.x, unit.y))
            score = float(getattr(assigned, "priority", 0.0))
            reason = str(getattr(assigned, "reason", ""))
        else:
            action, target, score, reason = _plain(unit.action), (unit.x, unit.y), 0.0, ""
        tx, ty = (int(target[0]), int(target[1])) if not isinstance(target, dict) else (
            int(target.get("x", unit.x)), int(target.get("y", unit.y)))
        assignment_rows.append({"unit_id": unit.id, "action": _plain(action),
                                "target": {"x": tx, "y": ty}, "score": round(score, 4),
                                "reason": reason})
        unit_rows.append({"id": unit.id, "type": unit.type, "x": int(unit.x),
                          "y": int(unit.y), "capacity_left": int(unit.capacity_left),
                          "cooldown_steps": int(unit.cooldown_left),
                          "speed_cells_per_step": (unit_type.speed_cells_per_step
                                                    if unit_type else None),
                          "status": "cooldown" if unit.cooldown_left else "available"})

    return {
        "time_min": int(weather.t_min),
        "fire": {"burning_cells": perimeter,
                 "burned_cells": int(np.isin(grid.state, (1, 2)).sum()),
                 "growth_cells_since_previous_step": growth_cells,
                 "center_xy": [round(float(center[1]), 1), round(float(center[0]), 1)]},
        "weather": {"wind_speed_ms": round(float(weather.wind_speed_ms), 2),
                    "wind_dir_from_deg": round(float(weather.wind_dir_deg), 1),
                    "temp_c": round(float(weather.temp_c), 1),
                    "rh_pct": round(float(weather.rh_pct), 1),
                    "rain_mm": round(float(weather.rain_mm), 2)},
        "top_risk_zones": zones,
        "units": unit_rows,
        "current_assignments": assignment_rows,
        "warnings": list(warnings or []),
    }


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def template_sitrep(summary: dict[str, Any]) -> str:
    fire = summary.get("fire", {})
    wind = summary.get("weather", {})
    growth = fire.get("growth_cells_since_previous_step")
    growth_text = "not supplied" if growth is None else f"{growth:+d} cells"
    zones = summary.get("top_risk_zones", [])
    zone_text = ", ".join(f"({z['x']},{z['y']}) {z['score']:.2f}" for z in zones[:3]) or "none ranked"
    lines = [
        f"SITREP 1/6 | T+{summary.get('time_min', 0)} min: {fire.get('burning_cells', 0)} cells burning.",
        f"SITREP 2/6 | Burned footprint: {fire.get('burned_cells', 0)} cells.",
        f"SITREP 3/6 | Growth since prior step: {growth_text}.",
        f"SITREP 4/6 | Wind from {wind.get('wind_dir_from_deg', '?')} deg at {wind.get('wind_speed_ms', '?')} m/s.",
        f"SITREP 5/6 | Highest-ranked exposed zones: {zone_text}.",
        f"SITREP 6/6 | Units reported: {len(summary.get('units', []))}; use assignments below.",
    ]
    for assignment in summary.get("current_assignments", []):
        reason = assignment.get("reason") or "Follow the current optimiser target and priority score."
        lines.append(f"{assignment.get('unit_id', 'Unit')}: {reason}")
    warnings = summary.get("warnings") or []
    lines.append("Warnings: " + ("; ".join(str(item) for item in warnings)
                                if warnings else "none evidenced."))
    return "\n".join(lines)


def _wind_from_text(question: str) -> tuple[float, float] | None:
    directions = {
        "north-east": 45.0, "northeast": 45.0, "north east": 45.0, "ne": 45.0,
        "north-west": 315.0, "northwest": 315.0, "north west": 315.0, "nw": 315.0,
        "south-east": 135.0, "southeast": 135.0, "south east": 135.0, "se": 135.0,
        "south-west": 225.0, "southwest": 225.0, "south west": 225.0, "sw": 225.0,
        "north": 0.0, "east": 90.0, "south": 180.0, "west": 270.0,
        "n": 0.0, "e": 90.0, "s": 180.0, "w": 270.0,
    }
    lower = question.lower()
    direction = next((degrees for name, degrees in sorted(directions.items(),
                       key=lambda item: -len(item[0]))
                      if re.search(rf"\b{re.escape(name)}\b", lower)), None)
    speed_match = re.search(r"\b(\d+(?:\.\d+)?)\s*(km/?h|kph|m/s|mps)\b", lower)
    if direction is None or speed_match is None:
        return None
    speed = float(speed_match.group(1))
    if speed_match.group(2) in {"km/h", "kmh", "kph"}:
        speed /= 3.6
    return direction, speed


class IncidentCommander:
    def __init__(self, gateway: AdaptionGateway | None = None):
        self.gateway = gateway or AdaptionGateway()

    def sitrep(self, summary: dict[str, Any]) -> str:
        fallback = template_sitrep(summary)
        instructions = (
            "You are Fireline's incident commander. Produce exactly six concise SITREP lines, "
            "then one sentence explaining each supplied unit assignment, then a Warnings line. "
            "Use only facts and numbers in the JSON. Keep coordinates as x,y. If no warning is "
            "supported by the JSON, say 'Warnings: none evidenced'. Never invent forecasts, "
            "metrics, or unit availability."
        )
        return self.gateway.generate(_json(summary), instructions, fallback,
                                     max_output_tokens=384)

    def ask(self, question: str, summary: dict[str, Any],
            scenario_runner: RUN_SCENARIO | None = None,
            current_metrics: dict[str, Any] | None = None) -> dict[str, Any]:
        if not question.strip():
            return {"answer": "Enter a question about the incident or a what-if scenario."}
        if re.search(r"\bwhat\s+if\b", question, re.I):
            parsed = _wind_from_text(question)
            if parsed is None:
                return {"answer": "For a wind what-if, include a compass direction and a speed, "
                                  "for example 'north-east at 40 km/h'."}
            if scenario_runner is None:
                return {"answer": "The local simulator is unavailable, so I cannot produce "
                                  "what-if metrics."}
            direction, speed = parsed
            overrides = {"wind_dir_deg": direction, "wind_speed_ms": speed}
            try:
                scenario_metrics = scenario_runner(overrides)
            except Exception:
                return {"answer": "The local simulator could not complete this scenario."}
            grounded = {"question": question, "overrides": overrides,
                        "scenario_metrics": scenario_metrics,
                        "current_metrics": current_metrics}
            fallback = (
                f"What-if run completed with wind from {direction:g} deg at {speed:.2f} m/s. "
                f"Scenario metrics: {_json(scenario_metrics)}. "
                + (f"Current-plan metrics: {_json(current_metrics)}."
                   if current_metrics is not None else
                   " Current-plan metrics were not supplied, so I cannot quantify the difference.")
            )
            instructions = (
                "Compare only the exact metrics in the provided JSON. Do not recalculate or "
                "invent values. State that this is a local simulator what-if. If current_metrics "
                "is null, say a numerical comparison is unavailable."
            )
            answer = self.gateway.generate(_json(grounded), instructions, fallback,
                                           max_output_tokens=384)
            return {"answer": answer, "overrides": overrides,
                    "scenario_metrics": scenario_metrics,
                    "current_metrics": current_metrics}

        prompt = _json({"question": question, "situation": summary})
        fallback = template_sitrep(summary) + "\nI can only answer from the supplied situation summary."
        instructions = (
            "Answer as a wildfire incident commander using only facts in the supplied situation. "
            "Do not invent forecasts, causes, actions, or metrics. State when the summary lacks "
            "enough information."
        )
        return {"answer": self.gateway.generate(prompt, instructions, fallback,
                                                max_output_tokens=384)}


def main() -> None:
    print(template_sitrep({"time_min": 0, "fire": {}, "weather": {},
                           "units": [], "top_risk_zones": [],
                           "current_assignments": []}))


if __name__ == "__main__":
    main()
