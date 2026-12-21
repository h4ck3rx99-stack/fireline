"""Incident Commander copilot with local simulation truth and offline fallback."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Callable

import numpy as np

from fireline.adaption.client import AdaptionGateway
from fireline.agents.summary import situation_summary
from fireline.contracts import Action, ActionKind, GridState, Unit, UnitType, Weather
from fireline.copilot.local_commander import LocalCommander


RUN_SCENARIO = Callable[[dict[str, Any]], dict[str, Any]]


def run_optimized_what_if(overrides: dict[str, Any],
                          simulation_context: dict[str, Any]) -> dict[str, Any]:
    """Run the what-if through the shared real engine and optimiser entry point."""
    from fireline.eval import runner

    grid = simulation_context["grid0"]
    scenario = dict(simulation_context.get("scenario_cfg") or
                    runner.load_yaml("scenario.yaml"))
    types = simulation_context.get("unit_types")
    if types is None:
        unit_cfg = runner.load_yaml("units.yaml")
        types = runner.unit_types_from_cfg(unit_cfg)
    else:
        unit_cfg = None
    fleet = simulation_context.get("fleet")
    if fleet is None:
        unit_cfg = unit_cfg or runner.load_yaml("units.yaml")
        fleet = unit_cfg.get("fleet") or {}
    seed = int(simulation_context["seed"])
    forecast = simulation_context["weather"]
    if not isinstance(forecast, (list, tuple)):
        forecast = [forecast] * int(scenario.get("n_steps", 72))
    weather = [item.with_overrides(**overrides) for item in forecast]
    if "high_risk" in simulation_context:
        high_risk = simulation_context["high_risk"]
    else:
        score = grid.ignition_prob * grid.value * grid.burnable
        high_risk = score >= np.quantile(
            score[grid.burnable], scenario.get("high_risk_quantile", 0.8))
        high_risk &= grid.burnable
    result, _ = runner.run_one("optimised", grid, weather, seed, scenario, types,
                               fleet, high_risk,
                               ref_unburnt_hr=simulation_context.get("ref_unburnt_hr"),
                               run_id=f"copilot_what_if_{seed}")
    return dict(result.metrics)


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
    """Adapt the legacy helper signature to the shared situation summary contract."""
    plan: list[Action] = []
    for item in assignments or []:
        if isinstance(item, Action):
            plan.append(item)
            continue
        if isinstance(item, dict):
            unit_id = str(item.get("unit_id", item.get("unit", "")))
            kind = item.get("kind", item.get("action", "idle"))
            target = item.get("target", item.get("target_xy", (0, 0)))
            if isinstance(target, dict):
                target = (target.get("x", 0), target.get("y", 0))
            plan.append(Action(unit_id, ActionKind(_plain(kind)),
                               (int(target[0]), int(target[1])),
                               priority=float(item.get("score", item.get("priority", 0))),
                               reason=str(item.get("reason", ""))))
    summary = situation_summary(
        int(weather.t_min // 10), grid, weather, units, unit_types, plan=plan,
        prev_burned_ha=(None if growth_cells is None else
                        float(np.isin(grid.state, (1, 2)).sum() * 0.01 - growth_cells * 0.01)),
        p_arrive=risk)
    if warnings:
        summary["warnings"] = list(warnings)
    return summary


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def template_sitrep(summary: dict[str, Any]) -> str:
    fire = summary.get("fire", {})
    wind = summary.get("weather", {})
    growth = fire.get("growth_ha_per_10min")
    growth_text = "not supplied" if growth is None else f"{growth:+g} ha"
    zones = summary.get("top_risk_zones", [])
    zone_text = ", ".join(f"{z['zone']} {z['score']:.2f}" for z in zones[:3]) or "none ranked"
    wind = summary.get("wind", {})
    lines = [
        f"SITREP 1/6 | T+{summary.get('t_min', 0)} min: {fire.get('burning_cells', 0)} cells burning.",
        f"SITREP 2/6 | Burned footprint: {fire.get('burned_ha', 0)} ha.",
        f"SITREP 3/6 | Growth since prior step: {growth_text}.",
        f"SITREP 4/6 | Wind from {wind.get('from_deg', '?')} deg at {wind.get('speed_ms', '?')} m/s.",
        f"SITREP 5/6 | Highest-ranked exposed zones: {zone_text}.",
        f"SITREP 6/6 | Units reported: {len(summary.get('units', []))}; use assignments below.",
    ]
    for assignment in summary.get("assignments", []):
        reason = assignment.get("reason") or "Follow the current optimiser target and priority score."
        lines.append(f"{assignment.get('unit', 'Unit')}: {reason}")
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


def commander_enabled() -> bool:
    """Opt-in switch for the local Adaption-trained model (default off)."""
    return os.environ.get("FIRELINE_COMMANDER", "").strip().lower() in {"1", "true", "yes", "on"}


class IncidentCommander:
    def __init__(self, gateway: AdaptionGateway | None = None,
                 local_commander: LocalCommander | None = None):
        self.gateway = gateway or AdaptionGateway()
        # The 2B offline commander is OFF unless FIRELINE_COMMANDER=1: it takes ~20-50 s to load
        # and its JSON plans are never shown in the SITREP, so the template answers directly.
        if local_commander is None and commander_enabled():
            local_commander = LocalCommander()
        self.local_commander = local_commander

    def _generate(self, prompt: str, instructions: str, fallback: str,
                  max_output_tokens: int) -> tuple[str, str]:
        generate_with_source = getattr(self.gateway, "generate_with_source", None)
        if callable(generate_with_source):
            return generate_with_source(
                prompt, instructions, fallback, max_output_tokens=max_output_tokens,
                offline_fallback=self._prose_only)
        return self.gateway.generate(prompt, instructions, fallback,
                                     max_output_tokens=max_output_tokens), "template"

    def _prose_only(self, prompt: str, instructions: str, *args, **kwargs) -> str | None:
        """Offline commander (Adaption-trained r2) output is a JSON assignment plan, not prose.
        Decision: it never reaches SITREP / answer text; JSON output -> None so the gateway falls
        through to cache, then the template. Unit moves always come from the optimiser."""
        if self.local_commander is None:
            return None
        text = self.local_commander.generate(prompt, instructions, *args, **kwargs)
        if text is None or text.lstrip().startswith(("{", "[")):
            return None
        return text

    def sitrep(self, summary: dict[str, Any]) -> str:
        return self.sitrep_with_source(summary)["sitrep"]

    def sitrep_with_source(self, summary: dict[str, Any]) -> dict[str, str]:
        fallback = template_sitrep(summary)
        instructions = (
            "You are Fireline's incident commander. Produce exactly six concise SITREP lines, "
            "then one sentence explaining each supplied unit assignment, then a Warnings line. "
            "Use only facts and numbers in the JSON. Keep coordinates as x,y. If no warning is "
            "supported by the JSON, say 'Warnings: none evidenced'. Never invent forecasts, "
            "metrics, or unit availability."
        )
        text, source = self._generate(_json(summary), instructions, fallback, 384)
        return {"sitrep": text, "source": source}

    def ask(self, question: str, summary: dict[str, Any],
            scenario_runner: RUN_SCENARIO | None = None,
            current_metrics: dict[str, Any] | None = None) -> dict[str, Any]:
        if not question.strip():
            return {"answer": "Enter a question about the incident or a what-if scenario.",
                    "source": "template"}
        if re.search(r"\bwhat\s+if\b", question, re.I):
            parsed = _wind_from_text(question)
            if parsed is None:
                return {"answer": "For a wind what-if, include a compass direction and a speed, "
                                  "for example 'north-east at 40 km/h'.", "source": "template"}
            if scenario_runner is None:
                return {"answer": "The local simulator is unavailable, so I cannot produce "
                                  "what-if metrics.", "source": "template"}
            direction, speed = parsed
            overrides = {"wind_dir_deg": direction, "wind_speed_ms": speed}
            try:
                scenario_metrics = scenario_runner(overrides)
            except Exception:
                return {"answer": "The local simulator could not complete this scenario.",
                        "source": "template"}
            grounded = {"question": question, "situation": summary,
                        "overrides": overrides,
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
            answer, source = self._generate(_json(grounded), instructions, fallback, 384)
            return {"answer": answer, "overrides": overrides,
                    "scenario_metrics": scenario_metrics,
                    "current_metrics": current_metrics, "source": source}

        prompt = _json({"question": question, "situation": summary})
        fallback = template_sitrep(summary) + "\nI can only answer from the supplied situation summary."
        instructions = (
            "Answer as a wildfire incident commander using only facts in the supplied situation. "
            "Do not invent forecasts, causes, actions, or metrics. State when the summary lacks "
            "enough information."
        )
        answer, source = self._generate(prompt, instructions, fallback, 384)
        return {"answer": answer, "source": source}


def main() -> None:
    print(template_sitrep({"time_min": 0, "fire": {}, "weather": {},
                           "units": [], "top_risk_zones": [],
                           "current_assignments": []}))


if __name__ == "__main__":
    main()
