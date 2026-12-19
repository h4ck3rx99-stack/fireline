from __future__ import annotations

import numpy as np

from fireline.contracts import DEFAULT_UNIT_TYPES, GridState, Unit, Weather
from fireline.copilot.commander import (
    IncidentCommander, _wind_from_text, build_situation_summary, template_sitrep,
)


class OfflineGateway:
    def generate(self, prompt, instructions, fallback, max_output_tokens=700):
        return fallback


def tiny_grid() -> GridState:
    shape = (64, 64)
    fuel = np.ones(shape, dtype=np.float32)
    state = np.zeros(shape, dtype=np.int8)
    state[20, 21] = 1
    return GridState(
        elevation_m=np.zeros(shape, np.float32), slope_deg=np.zeros(shape, np.float32),
        aspect_deg=np.zeros(shape, np.float32), fuel_density=fuel,
        fuel_moisture=np.zeros(shape, np.float32), burnable=np.ones(shape, bool),
        state=state, ignition_prob=np.full(shape, 0.2, np.float32),
    )


def test_summary_and_template_use_shared_contracts():
    grid = tiny_grid()
    unit = Unit("engine_0", "engine", 18, 20, 4, cooldown_left=1)
    weather = Weather(5, 270, 22, 35, t_min=30)
    summary = build_situation_summary(grid, weather, [unit], DEFAULT_UNIT_TYPES,
                                      assignments=[{"unit_id": unit.id, "kind": "move",
                                                    "target": [20, 20], "priority": 0.8,
                                                    "reason": "Reach the north flank."}])
    assert summary["fire"]["burning_cells"] == 1
    assert summary["units"][0]["cooldown_steps"] == 1
    assert "SITREP 6/6" in template_sitrep(summary)
    assert "Reach the north flank" in template_sitrep(summary)
    assert "Warnings: none evidenced." in template_sitrep(summary)


def test_what_if_runs_local_simulator_and_reports_exact_metrics():
    calls = []

    def simulate(overrides):
        calls.append(overrides)
        return {"burned_area_ha": 12.5, "containment_time_min": 80}

    commander = IncidentCommander(OfflineGateway())
    result = commander.ask("What if wind turns north-east at 40 km/h?", {}, simulate,
                           {"burned_area_ha": 15.0})
    assert calls == [{"wind_dir_deg": 45.0, "wind_speed_ms": 40 / 3.6}]
    assert result["scenario_metrics"]["burned_area_ha"] == 12.5
    assert "12.5" in result["answer"]


def test_wind_parser_requires_speed_and_direction():
    assert _wind_from_text("NE 40 km/h") == (45.0, 40 / 3.6)
    assert _wind_from_text("north-east") is None
