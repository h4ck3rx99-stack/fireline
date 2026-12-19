"""Synthetic tests for overpass-track replay and its JSON contract."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from fireline import testworld
from fireline.contracts import DT_MIN
from fireline.sim.real_event import _synthetic_fires, run_real_event


def test_real_event_replay_scores_both_modes_and_writes_contract_files(tmp_path):
    def world_loader(raw_dir, schema_path=None, **kwargs):
        return testworld.make_grid(0, "flat")

    def weather_loader(raw_dir, schema_path=None, start_utc=None, n_steps=None, **kwargs):
        start = pd.Timestamp(start_utc)
        from fireline.contracts import Weather
        return [Weather(2.0, 270.0, 20.0, 45.0,
                        timestamp_utc=(start + pd.Timedelta(minutes=DT_MIN * i)).isoformat())
                for i in range(n_steps)]

    result = run_real_event(_synthetic_fires(), output_dir=tmp_path,
                            world_loader=world_loader, weather_loader=weather_loader)
    metrics, replay = result["metrics"], result["replay"]
    assert metrics["selection"]["overpasses"] == 3
    assert set(metrics["summary"]) == {"without_assimilation", "with_assimilation"}
    assert len(metrics["overpasses"]) == 3
    assert len(replay["frames"]) == metrics["simulation_steps"] + 1
    assert replay["meta"]["observations"]
    assert replay["meta"]["observation_grid"]["n"] == 16
    assert Path(tmp_path, "metrics.json").exists()
    assert Path(tmp_path, "replay.json").exists()
