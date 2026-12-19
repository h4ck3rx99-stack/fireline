from __future__ import annotations

import csv
import json

import fireline.adaption.dataset as dataset_module
from fireline.adaption.dataset import build_dataset


def test_build_dataset_is_repeatable_and_uses_only_synthetic_replay(tmp_path):
    first, second = tmp_path / "one.csv", tmp_path / "two.csv"
    assert build_dataset(first, n_rows=6, seed=5) == 6
    assert build_dataset(second, n_rows=6, seed=5) == 6
    assert first.read_bytes() == second.read_bytes()
    with first.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert all(row["provenance"] == "testworld_proxy" for row in rows)
    assert '"current_assignments"' in rows[0]["situation_json"]
    assert "not production optimiser" in rows[0]["plan_json"]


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
