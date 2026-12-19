"""Tests for fireline.api endpoints, contract compliance, overrides, and safety."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fireline.api.app import create_app
from fireline.api.simulator import simulate_replay
from fireline.contracts import GRID_N, METRIC_KEYS, SCENARIOS
from fireline.testworld import make_fake_replay


def _make_client(tmp_path: Path) -> TestClient:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir(parents=True)
    tw_dir = runs_dir / "testworld"
    tw_dir.mkdir()
    for sc in ("baseline_greedy", "optimised"):
        (tw_dir / f"replay_{sc}.json").write_text(
            json.dumps(make_fake_replay(0, n_steps=12, scenario=sc)),
            encoding="utf-8",
        )
    (tw_dir / "replay.json").write_text(
        (tw_dir / "replay_optimised.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    app = create_app(runs_dir=runs_dir, web_dist_dir=tmp_path / "web_dist")
    return TestClient(app)


def test_health_and_runs_listing(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"
    assert h.json()["has_cleaning_report"] is False

    r = client.get("/runs")
    assert r.status_code == 200
    runs = r.json()["runs"]
    ids = {x["run_id"] for x in runs}
    assert "testworld" in ids
    assert "testworld__baseline_greedy" in ids
    assert "testworld__optimised" in ids


def test_get_replay_contract_and_traversal_guard(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    r = client.get("/runs/testworld/replay")
    assert r.status_code == 200
    data = r.json()
    assert set(data.keys()) == {"meta", "grid_static", "frames", "metrics"}
    assert set(METRIC_KEYS) <= set(data["metrics"])
    assert data["grid_static"]["n"] == GRID_N
    assert set(data["frames"][0].keys()) == {"t", "state", "units", "risk"}

    assert client.get("/runs/does_not_exist/replay").status_code == 404
    assert client.get("/runs/..bad/replay").status_code == 400


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_simulate_all_scenarios_and_contract(tmp_path: Path, scenario: str) -> None:
    client = _make_client(tmp_path)
    resp = client.post("/simulate", json={
        "scenario": scenario,
        "seed": 7,
        "overrides": {
            "n_steps": 20,
            "wind_speed_ms": 8.0,
            "wind_dir_deg": 220.0,
            "shift_at_step": 10,
            "shift_dir_deg": 40.0,
            "ignitions": [[30, 30]],
            "unit_counts": {"ground_crew": 1, "engine": 2, "dozer": 1, "air_tanker": 0},
        },
    })
    assert resp.status_code == 200
    body = resp.json()
    replay = body["replay"]
    assert set(replay.keys()) == {"meta", "grid_static", "frames", "metrics"}
    assert set(METRIC_KEYS) <= set(replay["metrics"])
    assert len(replay["frames"]) == 20
    assert replay["meta"]["scenario"] == scenario
    assert replay["meta"]["seed"] == 7
    assert replay["meta"]["wind_shift_step"] == 10
    expected_units = 0 if scenario == "no_intervention" else 4
    assert len(replay["frames"][0]["units"]) == expected_units
    for u in replay["frames"][0]["units"]:
        assert set(u.keys()) == {"id", "type", "x", "y", "action"}

    # Saved replay is retrievable via GET /runs/{id}/replay
    run_id = body["run_id"]
    fetched = client.get(f"/runs/{run_id}/replay")
    assert fetched.status_code == 200
    assert fetched.json()["meta"]["run_id"] == run_id


def test_simulate_determinism_and_invalid_scenario(tmp_path: Path) -> None:
    ov = {"n_steps": 16, "wind_speed_ms": 6.0, "ignitions": [[28, 32]]}
    a = simulate_replay("optimised", seed=42, overrides=ov)
    b = simulate_replay("optimised", seed=42, overrides=ov)
    assert a["metrics"] == b["metrics"]
    assert a["frames"][-1]["state"] == b["frames"][-1]["state"]

    client = _make_client(tmp_path)
    bad = client.post("/simulate", json={"scenario": "magic_mode", "seed": 0})
    assert bad.status_code == 400


def test_simulate_pair_matches_seed_and_grid(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.post("/simulate/pair", json={
        "seed": 3,
        "overrides": {"n_steps": 24, "ignitions": [[31, 31]]},
    })
    assert resp.status_code == 200
    data = resp.json()
    base = data["baseline_greedy"]
    opt = data["optimised"]
    assert base["meta"]["seed"] == opt["meta"]["seed"] == 3
    assert base["grid_static"]["elevation_m"] == opt["grid_static"]["elevation_m"]
    assert base["frames"][0]["state"] == opt["frames"][0]["state"]


def test_results_and_cleaning_report_endpoints(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    # Preview fallback before eval_summary.json exists
    res = client.get("/results")
    assert res.status_code == 200
    rj = res.json()
    assert rj["fake"] is True
    assert set(SCENARIOS) <= set(rj["scenarios"])
    assert "wind_shift" in rj

    # Real eval_summary.json overrides fallback
    eval_path = tmp_path / "runs" / "eval_summary.json"
    eval_path.write_text(json.dumps({"n_seeds": 30, "scenarios": {"optimised": {}}}), encoding="utf-8")
    res2 = client.get("/results")
    assert res2.status_code == 200
    assert res2.json()["fake"] is False
    assert res2.json()["n_seeds"] == 30

    # Missing cleaning_report.json returns structured pending response
    cr = client.get("/cleaning-report")
    assert cr.status_code == 200
    assert cr.json()["available"] is False

    # Present cleaning_report.json is returned verbatim
    report_payload = {"quality_score": 0.94, "rows_total": 4096, "issues": []}
    (tmp_path / "runs" / "cleaning_report.json").write_text(
        json.dumps(report_payload), encoding="utf-8"
    )
    cr2 = client.get("/cleaning-report")
    assert cr2.status_code == 200
    assert cr2.json()["available"] is True
    assert cr2.json()["report"]["quality_score"] == 0.94


def test_static_ui_serving(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()
    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>FIRELINE</body></html>", encoding="utf-8")
    (dist_dir / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")

    client = TestClient(create_app(runs_dir=runs_dir, web_dist_dir=dist_dir))
    r_index = client.get("/")
    assert r_index.status_code == 200 and "FIRELINE" in r_index.text
    r_js = client.get("/assets/app.js")
    assert r_js.status_code == 200 and "console.log" in r_js.text

