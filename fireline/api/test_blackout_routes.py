"""Blackout dashboard routes: listing, serving, whitelist, 404, fixture schema."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fireline.api.app import create_app

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("blackout_fixture", ROOT / "web" / "scripts" / "blackout_fixture.py")
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)


@pytest.fixture()
def env(tmp_path: Path):
    (tmp_path / "runs").mkdir()
    fx.write_all(tmp_path / "runs" / "blackout_fixture")
    return tmp_path, TestClient(create_app(runs_dir=tmp_path / "runs", web_dist_dir=tmp_path / "d", repo_root=tmp_path))


def test_list_and_serve(env):
    _, c = env
    r = c.get("/blackout/scenarios"); assert r.status_code == 200
    assert [s["scenario_id"] for s in r.json()["scenarios"]] == ["BLIND01", "BLIND02", "CAL01"]
    d = c.get("/blackout/CAL01").json()
    assert d["scenario_id"] == "CAL01" and d["fixture"] is True
    assert [cp["cutoff_step"] for cp in d["checkpoints"]] == [18, 30, 42, 54, 66]
    assert set(d["scores"]) == set(fx.TARGETS)


def test_schema_shapes_and_ranges():
    d = fx.build("BLIND01")
    assert d["scores"] is None and len(d["terrain"]["burnable"]) == 64 and len(d["terrain"]["burnable"][0]) == 64
    for cp in d["checkpoints"]:
        for k in (*fx.TARGETS, "uncertainty"):
            g = cp[k]; assert len(g) == 64 and all(len(r) == 64 for r in g)
            assert all(0.0 <= v <= 1.0 for r in g for v in r)
        assert all(0 <= p["weight"] <= 1 and p["source_id"] in fx.SOURCES for p in cp["packets"])
        assert set(cp["plan"]) == {"optimised", "greedy"}


def test_deterministic():
    assert json.dumps(fx.build("BLIND02")) == json.dumps(fx.build("BLIND02"))


def test_404_and_traversal(env):
    _, c = env
    assert c.get("/blackout/NOPE").status_code == 404
    assert c.get("/blackout/..%2F..%2Fsecret").status_code in (400, 404)
    assert c.get("/blackout/a.b").status_code == 400
    assert c.get("/blackout/%2e%2e").status_code in (400, 404)


def test_real_output_wins_over_fixture(env):
    root, c = env
    out = root / "outputs" / "blackout"; out.mkdir(parents=True)
    (out / "dashboard_CAL01.json").write_text(json.dumps({"scenario_id": "CAL01", "marker": 1}), encoding="utf-8")
    d = c.get("/blackout/CAL01").json()
    assert d["marker"] == 1 and d["fixture"] is False
    (out / "dashboard_BAD.json").write_text("{not json", encoding="utf-8")
    assert c.get("/blackout/BAD").status_code == 500


def test_map_is_north_up():
    """x east, y NORTH: y=60 must render in the top half, y=0 at the bottom; latest packet per cell."""
    import shutil
    import subprocess
    node = shutil.which("node")
    if not node:
        pytest.skip("node not available")
    out = json.loads(subprocess.run([node, str(ROOT / "web" / "scripts" / "blackout_orient_check.mjs")], capture_output=True, text=True, check=True).stdout)
    size = 64 * 10
    assert out["top"][1] < size / 2 and out["top"][0] == 105          # (x=10, y=60) -> top half
    assert out["bottom"][1] > size / 2                                 # (0, 0) -> bottom
    assert out["ign"][1] == (63 - 31 + 0.5) * 10
    latest = {(p["x"], p["y"]): p for p in out["latest"]}
    assert len(latest) == 2 and latest[(1, 1)]["weight"] == 0.7        # newest wins, tie -> higher weight
