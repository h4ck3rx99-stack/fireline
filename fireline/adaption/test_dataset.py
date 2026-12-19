from __future__ import annotations

import csv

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
