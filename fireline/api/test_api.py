"""Tests for fireline.api endpoints, real runner integration, copilot, adaption, and safety."""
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
    app = create_app(runs_dir=runs_dir, web_dist_dir=tmp_path / "web_dist", repo_root=tmp_path)
    return TestClient(app)


def test_health_and_runs_listing(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    h = client.get("/health")
    assert h.status_code == 200
    hj = h.json()
    assert hj["status"] == "ok"
    assert hj["sim_backend"] == "eval_runner"
    assert hj["copilot_mounted"] is True
    assert hj["adaption_mounted"] is True

    r = client.get("/runs")
    assert r.status_code == 200
    ids = {x["run_id"] for x in r.json()["runs"]}
    assert {"testworld", "testworld__baseline_greedy", "testworld__optimised"} <= ids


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
def test_simulate_real_runner_contract_and_overrides(tmp_path: Path, scenario: str) -> None:
    client = _make_client(tmp_path)
    resp = client.post("/simulate", json={
        "scenario": scenario,
        "seed": 3,
        "overrides": {
            "n_steps": 14,
            "wind_speed_ms": 8.0,
            "wind_dir_deg": 220.0,
            "shift_at_step": 7,
            "shift_dir_deg": 40.0,
            "ignitions": [[30, 30]],
            "unit_counts": {"ground_crew": 1, "engine": 1, "dozer": 1, "air_tanker": 0},
        },
    })
    assert resp.status_code == 200
    body = resp.json()
    replay = body["replay"]
    assert body["backend"] == "eval_runner"
    assert replay["meta"]["fake"] is False
    assert set(replay.keys()) == {"meta", "grid_static", "frames", "metrics"}
    assert set(METRIC_KEYS) <= set(replay["metrics"])
    assert len(replay["frames"]) == 14  # one frame per sim step from UnitController
    assert replay["meta"]["scenario"] == scenario
    assert replay["meta"]["seed"] == 3
    assert replay["meta"]["wind_shift_step"] == 7
    expected_units = 0 if scenario == "no_intervention" else 3
    assert len(replay["frames"][0]["units"]) == expected_units
    for u in replay["frames"][0]["units"]:
        assert set(u.keys()) == {"id", "type", "x", "y", "action"}

    fetched = client.get(f"/runs/{body['run_id']}/replay")
    assert fetched.status_code == 200
    assert fetched.json()["meta"]["run_id"] == body["run_id"]


def test_simulate_determinism_and_invalid_scenario(tmp_path: Path) -> None:
    ov = {"n_steps": 12, "wind_speed_ms": 6.0, "ignitions": [[28, 32]]}
    a = simulate_replay("optimised", seed=5, overrides=ov)
    b = simulate_replay("optimised", seed=5, overrides=ov)
    assert a["metrics"] == b["metrics"]
    assert a["frames"][-1]["state"] == b["frames"][-1]["state"]

    client = _make_client(tmp_path)
    assert client.post("/simulate", json={"scenario": "magic_mode", "seed": 0}).status_code == 422


def test_results_reads_real_steady_and_wind_shift_summaries(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    # Fallback preview when no real files exist
    prev = client.get("/results")
    assert prev.status_code == 200
    assert prev.json()["fake"] is True

    # Real runs/real/summary_steady.json + summary_wind_shift.json
    real_dir = tmp_path / "runs" / "real"
    real_dir.mkdir()
    sample_metric = {"mean": 120.0, "lo": 100.0, "hi": 140.0}
    steady = {
        "weather": "steady",
        "n_seeds": 30,
        "world": "raw",
        "seconds": 12.3,
        "scenarios": {sc: {k: sample_metric for k in (*METRIC_KEYS, "contained")} for sc in SCENARIOS},
        "paired_opt_minus_base": {k: {"mean": -25.0, "lo": -40.0, "hi": -10.0} for k in METRIC_KEYS},
    }
    wshift = {**steady, "weather": "wind_shift"}
    (real_dir / "summary_steady.json").write_text(json.dumps(steady), encoding="utf-8")
    (real_dir / "summary_wind_shift.json").write_text(json.dumps(wshift), encoding="utf-8")
    for fname in ("replay_optimised.json", "replay_baseline_greedy.json", "replay_optimised_wind_shift.json"):
        (real_dir / fname).write_text(json.dumps(make_fake_replay(0, n_steps=12)), encoding="utf-8")

    r = client.get("/results?run=real")
    assert r.status_code == 200
    body = r.json()
    assert body["fake"] is False
    assert body["run"] == "real"
    assert body["steady"]["weather"] == "steady"
    assert body["wind_shift"]["weather"] == "wind_shift"
    assert body["paired_opt_minus_base"]["burned_area_ha"]["mean"] == -25.0
    assert body["replays"]["optimised"] == "real__optimised"
    assert body["replays"]["optimised_wind_shift"] == "real__optimised_wind_shift"


def test_copilot_and_adaption_endpoints_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ADAPTION_API_KEY", raising=False)
    client = _make_client(tmp_path)

    ctx = client.post("/copilot/context", json={"run_id": "testworld__optimised", "frame_idx": 3})
    assert ctx.status_code == 200 and ctx.json()["frame_idx"] == 3

    sitrep = client.get("/copilot/sitrep")
    assert sitrep.status_code == 200
    assert "SITREP" in sitrep.json()["sitrep"]  # template or cached replay, both offline

    ask = client.post("/copilot/ask", json={"question": "Why are units positioned here?"})
    assert ask.status_code == 200
    assert isinstance(ask.json()["answer"], str) and len(ask.json()["answer"]) > 10

    # Adaptive Data quality endpoint: pending -> real manifest
    q1 = client.get("/adaption/quality")
    assert q1.status_code == 200
    assert q1.json()["status"] == "not_started"

    manifest = {
        "status": "completed",
        "source": "ooty_weather_2018_2026",
        "source_rows": 72000,
        "quality": {"score_before": 0.62, "score_after": 0.91, "grade_before": "C", "grade_after": "A", "improvement_percent": 46.8},
    }
    (tmp_path / "runs" / "adaption_dataset.json").write_text(json.dumps(manifest), encoding="utf-8")
    q2 = client.get("/adaption/quality")
    assert q2.status_code == 200
    assert q2.json()["score_after"] == 0.91
    assert q2.json()["grade_after"] == "A"


def test_cleaning_report_and_static_ui_serving(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    assert client.get("/cleaning-report").json()["available"] is False
    (tmp_path / "runs" / "cleaning_report.json").write_text(json.dumps({"quality_score": 0.94}), encoding="utf-8")
    cr = client.get("/cleaning-report").json()
    assert cr["available"] is True and cr["report"]["quality_score"] == 0.94

    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>FIRELINE</body></html>", encoding="utf-8")
    (dist_dir / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")
    c2 = TestClient(create_app(runs_dir=tmp_path / "runs", web_dist_dir=dist_dir, repo_root=tmp_path))
    assert c2.get("/").status_code == 200 and "FIRELINE" in c2.get("/").text
    assert c2.get("/assets/app.js").status_code == 200


def test_summary_wind_follows_labelled_wind_shift():
    """Evaluation replays store only a weather label; the SITREP wind must still follow the shift."""
    from fireline.api.context import _replay_frame_to_summary
    from fireline.eval.runner import load_yaml
    sc = load_yaml("scenario.yaml")
    base, ws = sc["weather"], sc["wind_shift"]
    frames = [{"t": i * 10, "state": [[0] * 64 for _ in range(64)], "units": []}
              for i in range(ws["at_step"] + 2)]

    def wind(label, i):
        return _replay_frame_to_summary({"meta": {"weather": label}, "frames": frames}, i)["wind"]
    early, late = wind("wind_shift", 0), wind("wind_shift", ws["at_step"] + 1)
    assert wind("steady", ws["at_step"] + 1) == early
    assert base["wind_dir_deg"] in early.values() and base["wind_speed_ms"] in early.values()
    assert ws["wind_dir_deg"] in late.values() and ws["wind_speed_ms"] in late.values()


def test_list_runs_cache_sees_changed_replay(tmp_path):
    """The summary cache must notice a rewritten replay and must not leak caller mutations."""
    import json
    import os
    from fireline.api.storage import list_runs
    p = tmp_path / "r1" / "replay.json"
    p.parent.mkdir()
    p.write_text(json.dumps({"meta": {"seed": 1}, "frames": [], "metrics": {"burned_area_ha": 1.0}}))
    first = list_runs(tmp_path)
    first[0]["run_id"] = "mutated"
    assert list_runs(tmp_path)[0]["run_id"] == "r1"
    before = json.dumps(list_runs(tmp_path)[0], sort_keys=True, default=str)
    p.write_text(json.dumps({"meta": {"seed": 1}, "frames": [], "metrics": {"burned_area_ha": 22.0}}))
    os.utime(p, ns=(p.stat().st_mtime_ns + 10**9, p.stat().st_mtime_ns + 10**9))
    assert json.dumps(list_runs(tmp_path)[0], sort_keys=True, default=str) != before
