from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import numpy as np

import fireline.adaption.dataset as dataset_module
from fireline.adaption.dataset import build_dataset
from fireline.contracts import Action, ActionKind, GridState, Weather


def _grid() -> GridState:
    shape = (64, 64)
    state = np.zeros(shape, dtype=np.int8)
    state[30, 30] = 1
    return GridState(
        elevation_m=np.zeros(shape, np.float32), slope_deg=np.zeros(shape, np.float32),
        aspect_deg=np.zeros(shape, np.float32), fuel_density=np.ones(shape, np.float32),
        fuel_moisture=np.zeros(shape, np.float32), burnable=np.ones(shape, bool),
        state=state, ignition_prob=np.full(shape, 0.2, np.float32),
    )


def test_build_dataset_uses_canonical_situation_and_optimizer_reasons(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset_module.runner, "load_world", lambda *args, **kwargs: (_grid(), None))
    monkeypatch.setattr(dataset_module.runner, "load_yaml", lambda name: {
        "n_steps": 4, "weather": {"source": "fixed", "wind_speed_ms": 5,
                                    "wind_dir_deg": 270},
        "optimiser": {"members": 1, "horizon": 1, "replan_every": 1},
    } if name == "scenario.yaml" else {
        "fleet": {"engine": 1}, "types": {
            "engine": {"speed_cells_per_step": 2, "capacity": 4,
                       "action_cost": 1, "cooldown_steps": 0,
                       "can_enter_slope_max": 30,
                       "actions": ["move", "wet_line", "direct_attack"]}}})
    monkeypatch.setattr(dataset_module.runner, "make_weather", lambda *args, **kwargs: [
        Weather(5, 270, 22, 30, t_min=i * 10) for i in range(4)])
    original_run_one = dataset_module.runner.run_one

    def run_one(*args, **kwargs):
        # Execute the temporarily wrapped real optimizer directly to exercise captured Actions.
        _, grid, weather, seed, scenario, types, fleet, _ = args[:8]
        policy = dataset_module.runner.OptimisedPolicy(seed=seed, **scenario["optimiser"])
        units = dataset_module.runner.make_fleet(grid.copy(), types, fleet)
        actions = policy.plan(0, grid.copy(), weather[0], units, types)
        assert all(isinstance(action, Action) for action in actions)
        return SimpleNamespace(metrics={}), grid.copy()

    monkeypatch.setattr(dataset_module.runner, "run_one", run_one)
    path = tmp_path / "real.csv"
    assert build_dataset(path, n_rows=1, seed=4, world="raw", seeds=1) == 1
    with path.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    prompt = json.loads(row["prompt"])
    completion = json.loads(row["completion"])
    assert row["provenance"] == "raw_optimised_run"
    assert "t_min" in prompt and "assignments" not in prompt
    assert "assignments" in completion
    assert all("reason" in action for action in completion["assignments"])
    monkeypatch.setattr(dataset_module.runner, "run_one", original_run_one)


def test_start_command_does_not_duplicate_a_recorded_run(tmp_path, monkeypatch):
    manifest = tmp_path / "adaption_dataset.json"
    manifest.write_text(json.dumps({"dataset_id": "dataset-1", "started": True,
                                    "run_id": "run-1", "estimated_credits": 12}),
                        encoding="utf-8")
    monkeypatch.setattr(dataset_module, "DATASET_META", manifest)
    monkeypatch.delenv("ADAPTION_DATASET_ID", raising=False)
    result = dataset_module.start_adaptation()
    assert result["already_started"] is True
    assert result["run_id"] == "run-1"
