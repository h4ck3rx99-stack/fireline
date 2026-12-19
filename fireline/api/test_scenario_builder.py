"""Scenario-builder API: server-side validation (422, never a crash), overrides, batch, upload."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fireline.api.app import create_app
from fireline.api.validate import ScenarioError, raster_line, raster_polygon, validate_overrides

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    (tmp_path / "runs").mkdir()
    return TestClient(create_app(runs_dir=tmp_path / "runs", web_dist_dir=tmp_path / "d", repo_root=tmp_path))


BAD = [
    {"wind_speed_ms": -1}, {"wind_speed_ms": 99}, {"wind_speed_ms": "fast"}, {"wind_speed_ms": True},
    {"wind_speed_ms": float("inf")} if False else {"wind_dir_deg": 400}, {"rh_pct": 1}, {"temp_c": 120},
    {"n_steps": 5}, {"n_steps": 1000}, {"n_steps": 12.5}, {"shift_at_step": 500},
    {"ignitions": [[64, 0]]}, {"ignitions": [[-1, 3]]}, {"ignitions": [[1]]}, {"ignitions": "x"},
    {"ignitions": [[1, 1]] * 21 if False else [[i, 1] for i in range(21)]},
    {"unit_counts": {"ground_crew": 13}}, {"unit_counts": {"tank": 1}}, {"unit_counts": [1]},
    {"unit_counts": {"ground_crew": 12, "engine": 12, "dozer": 12}},
    {"cooldown_mult": 0}, {"cooldown_mult": 9},
    {"no_go_polygons": [[[1, 1], [2, 2]]]}, {"no_go_polygons": [[[1, 1], [2, 2], [99, 3]]]},
    {"no_go_polygons": [[[1, 1], [5, 5], [1, 5]]] * 6},
    {"no_go_polygons": [[[i % 60, i % 7] for i in range(51)]]},
    {"precut_lines": [[[1, 1]]]}, {"unit_starts": {"bulldozer_0": [1, 1]}}, {"unit_starts": {"engine_0": [70, 1]}},
    {"unit_counts": {"engine": 1}, "unit_starts": {"engine_3": [1, 1]}},
    {"surprise": 1}, {"world": "mars"}, "not-an-object",
]


@pytest.mark.parametrize("ov", BAD)
def test_bad_overrides_return_422(client: TestClient, ov) -> None:
    r = client.post("/simulate", json={"scenario": "optimised", "seed": 0, "overrides": ov})
    assert r.status_code == 422, r.text


@pytest.mark.parametrize("body", [
    {"scenario": "nope", "seed": 0}, {"scenario": "optimised", "seed": -1}, {"scenario": "optimised", "seed": 10**7},
    {"scenario": "optimised", "seed": "a"}, {"scenario": "optimised", "seed": 1.5},
])
def test_bad_scenario_or_seed_422(client: TestClient, body) -> None:
    assert client.post("/simulate", json=body).status_code == 422


def test_batch_seed_cap_and_strategy_validation(client: TestClient) -> None:
    for body in ({"seeds": 6}, {"seeds": 0}, {"scenarios": []}, {"scenarios": ["optimised", "optimised"]}, {"scenarios": ["x"]}):
        assert client.post("/simulate/batch", json=body).status_code == 422
    assert client.post("/simulate/pair", json={"overrides": {"wind_speed_ms": 999}}).status_code == 422


def test_polygon_and_line_raster() -> None:
    cells = raster_polygon([(10, 10), (14, 10), (14, 14), (10, 14)], 64)
    assert (12, 12) in cells and (10, 10) in cells and (20, 20) not in cells
    assert raster_line([(0, 0), (4, 4)]) == [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)]
    ov = validate_overrides({"no_go_polygons": [[[10, 10], [14, 10], [14, 14]]], "precut_lines": [[[0, 0], [3, 0]]]})
    assert ov["no_go_cells"] and ov["firebreak_cells"] == [[0, 0], [1, 0], [2, 0], [3, 0]]
    with pytest.raises(ScenarioError):
        validate_overrides({"rh_pct": 500})


def _find_burnable(client: TestClient) -> tuple[int, int, dict]:
    rep = client.post("/simulate", json={"scenario": "no_intervention", "seed": 0, "overrides": {"n_steps": 12}}).json()["replay"]
    gs = rep["grid_static"]
    for y in range(20, 44):
        for x in range(20, 44):
            if gs["burnable"][y][x]:
                return x, y, gs
    raise AssertionError("no burnable cell")


def test_builder_overrides_applied(client: TestClient) -> None:
    x, y, gs = _find_burnable(client)
    ov = {
        "n_steps": 12, "wind_speed_ms": 5, "rh_pct": 20, "temp_c": 33, "cooldown_mult": 2.0,
        "ignitions": [[x, y]], "unit_counts": {"ground_crew": 1, "engine": 1, "dozer": 0, "air_tanker": 0},
        "unit_starts": {"engine_0": [5, 6]},
        "precut_lines": [[[x + 3, y], [x + 3, y + 3]]], "no_go_polygons": [[[1, 1], [4, 1], [4, 4]]],
    }
    r = client.post("/simulate", json={"scenario": "baseline_greedy", "seed": 1, "overrides": ov})
    assert r.status_code == 200, r.text
    rep = r.json()["replay"]
    f0 = rep["frames"][0]
    assert f0["state"][y][x] == 1                       # user ignition replaces random one
    assert sum(v == 1 for row in f0["state"] for v in row) == 1
    assert f0["state"][y][x + 3] == 3 and f0["state"][y + 3][x + 3] == 3   # pre-cut firebreak = SUPPRESSED
    eng = next(u for u in f0["units"] if u["id"] == "engine_0")
    assert (eng["x"], eng["y"]) == (5, 6)
    o = rep["meta"]["overrides"]
    assert o["rh_pct"] == 20 and o["temp_c"] == 33 and o["cooldown_mult"] == 2.0 and o["no_go_cells"]
    # same inputs -> same run id and metrics; different builder input -> different run id
    r2 = client.post("/simulate", json={"scenario": "baseline_greedy", "seed": 1, "overrides": ov}).json()
    assert r2["run_id"] == r.json()["run_id"] and r2["metrics"] == r.json()["metrics"]
    ov["cooldown_mult"] = 1.0
    assert client.post("/simulate", json={"scenario": "baseline_greedy", "seed": 1, "overrides": ov}).json()["run_id"] != r2["run_id"]


def test_non_burnable_ignition_422(client: TestClient) -> None:
    rep = client.post("/simulate", json={"scenario": "no_intervention", "seed": 0, "overrides": {"n_steps": 12}}).json()["replay"]
    b = rep["grid_static"]["burnable"]
    cells = [[x, y] for y in range(64) for x in range(64) if not b[y][x]][:1]
    if cells:
        r = client.post("/simulate", json={"scenario": "optimised", "overrides": {"n_steps": 12, "ignitions": cells}})
        assert r.status_code == 422


def test_batch_live_preview(client: TestClient) -> None:
    r = client.post("/simulate/batch", json={"scenarios": ["no_intervention", "baseline_greedy"], "seeds": 2,
                                             "overrides": {"n_steps": 12}})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["n_seeds"] == 2 and "official results use 30" in j["label"]
    assert set(j["replays"]) == {"no_intervention", "baseline_greedy"}
    assert len(j["scenarios"]["baseline_greedy"]["per_seed"]) == 2
    assert "burned_area_ha" in j["scenarios"]["baseline_greedy"]["mean"]


def test_copilot_context_carries_scenario(client: TestClient) -> None:
    r = client.post("/copilot/context", json={"run_id": None, "frame_idx": 0, "scenario": {"wind_speed_ms": 9}})
    assert r.status_code == 200


def _hash(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest() if p.exists() else ""


def test_upload_errors_and_isolation(client: TestClient) -> None:
    schema = ROOT / "fireline" / "config" / "schema.yaml"
    before = _hash(schema)
    proc = sorted((ROOT / "data" / "processed").glob("*")) if (ROOT / "data" / "processed").exists() else []
    stamp = [(p.name, p.stat().st_mtime_ns) for p in proc]
    assert client.post("/data/upload", json={"kind": "firms", "content": "a,b\n1,2"}).status_code == 422
    assert client.post("/data/upload", json={"kind": "terrain", "content": ""}).status_code == 422
    r = client.post("/data/upload", json={"kind": "terrain", "filename": "x.csv", "content": "foo,bar\n1,2\n3,4\n"})
    assert r.status_code == 422 and "columns missing" in r.json()["detail"] and "foo" in r.json()["detail"]
    r = client.post("/data/upload", json={"kind": "weather", "content": "foo,bar\n1,2\n", "mapping": {"zzz": "foo"}})
    assert r.status_code == 422 and "unknown canonical" in r.json()["detail"]
    r = client.post("/data/upload", json={"kind": "weather", "content": "foo,bar\n1,2\n", "mapping": {"temp_c": "nope"}})
    assert r.status_code == 422 and "not in file" in r.json()["detail"]
    assert _hash(schema) == before
    assert [(p.name, p.stat().st_mtime_ns) for p in proc] == stamp


def test_upload_weather_with_mapping(client: TestClient) -> None:
    src = ROOT / "data" / "raw" / "weather_hourly_ooty.csv"
    if not src.exists():
        pytest.skip("raw weather not present")
    lines = src.read_text(encoding="utf-8").splitlines()[:300]
    head = lines[0].split(",")
    renamed = ",".join(("temp_celsius" if h == "temperature_2m" else h) for h in head)
    body = "\n".join([renamed] + lines[1:])
    bad = client.post("/data/upload", json={"kind": "weather", "filename": "w.csv", "content": body})
    assert bad.status_code == 422 and "temperature_2m" in bad.json()["detail"]
    ok = client.post("/data/upload", json={"kind": "weather", "filename": "w.csv", "content": body,
                                           "mapping": {"temp_c": "temp_celsius"}})
    assert ok.status_code == 200, ok.text
    assert ok.json()["rows_out"] > 0 and ok.json()["mapping_used"]["temp_c"] == "temp_celsius"


def test_batch_matches_single_run(client: TestClient) -> None:
    ov = {"n_steps": 12, "wind_speed_ms": 6}
    one = client.post("/simulate", json={"scenario": "no_intervention", "seed": 0, "overrides": ov, "save": False}).json()["metrics"]
    b = client.post("/simulate/batch", json={"scenarios": ["no_intervention"], "seeds": 2, "overrides": ov, "save": False}).json()
    assert b["scenarios"]["no_intervention"]["per_seed"][0]["metrics"] == one


def test_run_metrics_endpoint(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    (runs / "real_event").mkdir(parents=True)
    (runs / "real_event" / "metrics.json").write_text(json.dumps({"summary": {"with_assimilation": {"mean_iou": 0.7}}}), encoding="utf-8")
    c = TestClient(create_app(runs_dir=runs, web_dist_dir=tmp_path / "d", repo_root=tmp_path))
    assert c.get("/runs/real_event/metrics").json()["summary"]["with_assimilation"]["mean_iou"] == 0.7
    assert c.get("/runs/nope/metrics").status_code == 404
    assert c.get("/runs/..bad/metrics").status_code in (400, 404)
