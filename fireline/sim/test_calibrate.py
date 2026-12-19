"""Tests for fireline.sim.calibrate (OWNER: physics)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fireline import testworld as tw
from fireline.contracts import FIRE_COLUMNS, CellState, Weather
from fireline.sim import calibrate as cal
from fireline.sim import engine


def _fires(rows: list[tuple[str, int, int, float, float]]) -> pd.DataFrame:
    """rows: (time_utc, row, col, confidence, frp) -> canonical FIRE_COLUMNS table."""
    data = []
    for t, r, c, conf, frp in rows:
        data.append({
            "time_utc": pd.Timestamp(t), "lat": 11.44, "lon": 76.6,
            "row": r, "col": c, "in_grid": (0 <= r < 64) and (0 <= c < 64),
            "confidence": conf, "frp": frp, "source": "test",
        })
    return pd.DataFrame(data, columns=list(FIRE_COLUMNS))


# ------------------------------------------------------------------ geometry helpers
def test_iou_dilate_erode():
    a = np.zeros((9, 9), dtype=bool)
    a[4, 4] = True
    b = a.copy()
    assert cal.iou(a, b) == 1.0
    assert cal.iou(a, ~a) == 0.0
    assert cal.iou(np.zeros((9, 9), bool), np.zeros((9, 9), bool)) == 0.0
    d1 = cal.dilate(a, 1)
    assert d1.sum() == 9 and d1[3:6, 3:6].all()
    d2 = cal.dilate(a, 2)
    assert d2.sum() == 25
    assert (cal.erode(d2, 2) == a).all()
    # border handling: a cell in the corner dilates without wrapping or error
    corner = np.zeros((9, 9), bool)
    corner[0, 0] = True
    assert cal.dilate(corner, 1).sum() == 4
    assert cal.iou(d1, a) == pytest.approx(1 / 9)
    # dilation uses the same shift convention as the sim
    m = np.zeros((5, 5), bool)
    m[2, 2] = True
    assert cal._shift(m, -1, 0, False)[3, 2]       # out[3,2] = m[2,2] (source north)


# ------------------------------------------------------------------ FIRMS events
def test_events_from_fires_clusters_seed_and_footprint():
    grid = tw.make_grid(0, "flat")
    rows = [
        # event A, 2024-03-05: earliest detection at (30, 30)
        ("2024-03-05T04:00:00Z", 30, 30, 0.9, 12.0),
        ("2024-03-05T05:10:00Z", 30, 31, 0.6, 8.0),
        ("2024-03-05T05:20:00Z", 30, 32, 0.6, 7.0),
        ("2024-03-05T06:00:00Z", 31, 33, 0.3, 3.0),
        ("2024-03-05T06:30:00Z", 31, 34, 0.6, 5.0),
        # event B, 2024-03-06 (far away -> different cluster)
        ("2024-03-06T03:00:00Z", 10, 10, 0.6, 4.0),
        ("2024-03-06T03:10:00Z", 11, 11, 0.6, 4.0),
        ("2024-03-06T03:20:00Z", 12, 12, 0.9, 9.0),   # earlier time wins over confidence
        ("2024-03-06T03:30:00Z", 13, 13, 0.6, 4.0),
        # too small a cluster -> dropped (min_detections = 3)
        ("2024-03-07T03:00:00Z", 50, 50, 0.6, 4.0),
        ("2024-03-07T03:10:00Z", 51, 51, 0.6, 4.0),
        # out of grid -> ignored
        ("2024-03-05T04:00:00Z", -1, 5, 0.9, 20.0),
    ]
    fires = _fires(rows)
    events, notes = cal.events_from_fires(fires, grid, steps=12, min_detections=3, max_events=5)

    assert [e.name for e in events] == ["2024-03-05_0", "2024-03-06_0"]
    a, b = events
    assert a.n_detections == 5 and b.n_detections == 4
    assert a.seed_xy == (30, 30) and a.date == "2024-03-05"
    # earliest detection in B is 03:00 at (row 10, col 10) -> seed (col, row) = (10, 10)
    assert b.seed_xy == (10, 10)
    # footprint = detection cells dilated by 1, clipped to burnable ground (all burnable here)
    foot_b = np.zeros((64, 64), bool)
    for r, c in [(10, 10), (11, 11), (12, 12), (13, 13)]:
        foot_b[r, c] = True
    assert (b.observed == cal.dilate(foot_b, 1)).all()
    assert b.observed.sum() == cal.dilate(foot_b, 1).sum()
    # default weather repeated for the event's steps; timestamps UTC
    assert len(a.weather) == 12 and a.weather[0] == cal.DEFAULT_WEATHER
    assert a.steps == 12
    # max_events keeps the largest
    ev1, _ = cal.events_from_fires(fires, grid, steps=6, min_detections=3, max_events=1)
    assert len(ev1) == 1 and ev1[0].n_detections == 5


def test_events_from_fires_weather_for_and_bad_table():
    grid = tw.make_grid(0, "flat")
    fires = _fires([
        ("2024-03-05T04:00:00Z", 30, 30, 0.9, 12.0),
        ("2024-03-05T05:10:00Z", 30, 31, 0.6, 8.0),
        ("2024-03-05T05:20:00Z", 30, 32, 0.6, 7.0),
    ])
    w = [Weather(wind_speed_ms=9.0, wind_dir_deg=180.0, temp_c=30.0, rh_pct=20.0)] * 5
    events, notes = cal.events_from_fires(
        fires, grid, steps=5, min_detections=3, weather_for=lambda d: w
    )
    assert events[0].weather == w
    # weather_for failing is recorded, falls back to default
    def boom(d):
        raise RuntimeError("no weather")
    events2, notes2 = cal.events_from_fires(
        fires, grid, steps=4, min_detections=3, weather_for=boom
    )
    assert events2[0].weather[0] == cal.DEFAULT_WEATHER
    assert any("weather_for" in n for n in notes2)
    with pytest.raises(ValueError):
        cal.events_from_fires(fires.drop(columns=["row"]), grid)
    empty, notes3 = cal.events_from_fires(
        _fires([("2024-03-05T04:00:00Z", -1, 5, 0.9, 1.0)]), grid
    )
    assert empty == [] and notes3


# ------------------------------------------------------------------ synthetic events & search
def test_synthetic_events_are_sparse_but_cover_truth():
    events, truth = cal.synthetic_events(steps=20, n_events=2, truth={"p_h": 0.3, "c1": 0.05,
                                                                      "c2": 0.12, "a": 0.05})
    assert len(events) == 2
    for ev in events:
        assert ev.observed.dtype == bool and ev.observed.shape == (64, 64)
        assert ev.n_detections >= 3
        assert ev.observed.sum() > ev.n_detections          # dilated footprint
        assert len(ev.weather) == 20
        assert ev.steps == 20
    # burnable seed on the hills grid
    grid = tw.make_grid(0, "hills")
    for ev in events:
        x, y = ev.seed_xy
        assert grid.burnable[y, x]
        assert not ev.observed[~grid.burnable].any()


def test_search_recovers_params_and_is_deterministic():
    truth = {"p_h": 0.30, "c1": 0.05, "c2": 0.12, "a": 0.05}
    events, _ = cal.synthetic_events(steps=24, n_events=1, truth=truth)
    spec = {"p_h": (0.10, 0.30, 0.45), "c1": (0.02, 0.05, 0.09),
            "c2": (0.05, 0.12, 0.22), "a": (0.01, 0.05, 0.09)}
    start = {"p_h": 0.10, "c1": 0.02, "c2": 0.05, "a": 0.01}
    grid = tw.make_grid(0, "hills")
    best, ev, hist = cal.search(events, grid, start, seed=77, passes=1, grid_spec=spec)
    assert set(best) == {"p_h", "c1", "c2", "a"}
    assert ev["mean_iou"] >= hist[0]["mean_iou"]
    assert ev["mean_iou"] > 0.7
    assert hist[0]["key"] == "start"
    assert len(hist) > 1 and all({"key", "value", "mean_iou"} <= set(h) for h in hist)
    # truth params score at least as well as anything the search found on this seed
    truth_eval = cal.evaluate(events, grid, truth, seed=77)
    assert ev["mean_iou"] >= truth_eval["mean_iou"] - 0.05
    # recovered spread rate is in the right neighbourhood
    assert 0.15 <= best["p_h"] <= 0.55
    best2, ev2, _ = cal.search(events, grid, start, seed=77, passes=1, grid_spec=spec)
    assert best2 == best and ev2 == ev


def test_evaluate_events_detail_and_empty_events():
    grid = tw.make_grid(0, "flat")
    events, _ = cal.synthetic_events(grid=grid, steps=12, n_events=1)
    res = cal.evaluate(events, grid, {"p_h": 0.3}, seed=1)
    assert 0.0 <= res["mean_iou"] <= 1.0
    assert len(res["events"]) == 1
    e = res["events"][0]
    assert set(e) >= {"name", "seed_xy", "n_detections", "observed_cells", "sim_cells", "iou"}
    assert cal.evaluate([], grid, {})["mean_iou"] == 0.0
    with pytest.raises(ValueError):
        cal.search([], grid)


def test_simulate_edge_cases():
    grid = tw.make_grid(0, "flat")
    w = [cal.DEFAULT_WEATHER] * 5
    assert not cal.simulate(grid, (-1, 10), w, 5, None, seed=0).any()
    assert not cal.simulate(grid, (65, 10), w, 5, None, seed=0).any()
    # non-burnable seed (hills stream cell) -> nothing burns
    hills = tw.make_grid(0, "hills")
    ys, xs = np.nonzero(~hills.burnable)
    assert not cal.simulate(hills, (int(xs[0]), int(ys[0])), w, 5, None, seed=0).any()
    # deterministic for a fixed seed
    a = cal.simulate(grid, (32, 32), w, 8, {"p_h": 0.4}, seed=3)
    b = cal.simulate(grid, (32, 32), w, 8, {"p_h": 0.4}, seed=3)
    assert (a == b).all() and a.sum() > 1
    # zero p_h: only the ignition cell burns
    z = cal.simulate(grid, (32, 32), w, 8, {"p_h": 0.0}, seed=3)
    assert z.sum() == 1 and z[32, 32]


# ------------------------------------------------------------------ yaml write-back
def test_write_param_yaml_preserves_comments_and_round_trips(tmp_path):
    src = engine.PARAMS_PATH
    dst = tmp_path / "physics.yaml"
    shutil.copyfile(src, dst)
    before = dst.read_text(encoding="utf-8")
    cal.write_param_yaml(dst, {"p_h": 0.27, "c1": 0.07, "c2": 0.11, "a": 0.06})
    after = dst.read_text(encoding="utf-8")
    # comments and unrelated keys survive
    for needle in ("# FIRELINE physics parameters", "# base ignition probability", "moist_exp: 1.5",
                   "burn_steps:", "spotting:"):
        assert needle in after
    got = engine.load_params(dst)
    assert got["p_h"] == pytest.approx(0.27) and got["c1"] == pytest.approx(0.07)
    assert got["c2"] == pytest.approx(0.11) and got["a"] == pytest.approx(0.06)
    assert got["moist_exp"] == 1.5 and got["burn_steps_TREE"] == 10
    assert before != after
    # the module-level config is untouched by writing to tmp_path
    assert engine.load_params()["p_h"] == 0.028


def test_write_param_yaml_inserts_missing_keys(tmp_path):
    dst = tmp_path / "physics.yaml"
    dst.write_text("# tiny\nparams:\n  p_h: 0.1  # base\n  c1: 0.05\n", encoding="utf-8")
    cal.write_param_yaml(dst, {"p_h": 0.2, "c2": 0.15, "a": 0.04})
    got = engine.load_params(dst)
    assert got["p_h"] == pytest.approx(0.2) and got["c1"] == pytest.approx(0.05)
    assert got["c2"] == pytest.approx(0.15) and got["a"] == pytest.approx(0.04)
    assert "# tiny" in dst.read_text(encoding="utf-8")
    assert "  p_h: 0.2  # base" in dst.read_text(encoding="utf-8")


def test_minimal_yaml_parser_inside_load_params(tmp_path, monkeypatch):
    # force the fallback parser by making yaml.safe_load raise
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "yaml":
            raise ImportError("no yaml here")
        return real_import(name, *a, **k)

    p = tmp_path / "physics.yaml"
    p.write_text(
        "# c\nparams:\n  p_h: 0.25  # base\n  a: 0.04\n  spotting:\n    enabled: true\n"
        "    min_wind_ms: 9\n  burn_steps:\n    TREE: 6\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(builtins, "__import__", fake_import)
    got = engine.load_params(p)
    assert got["p_h"] == 0.25 and got["a"] == 0.04
    assert got["spotting_enabled"] == 1.0 and got["spotting_min_wind_ms"] == 9.0
    assert got["burn_steps_TREE"] == 6.0 and got["c1"] == engine.DEFAULT_PARAMS["c1"]


# ------------------------------------------------------------------ end to end
def test_calibrate_synthetic_end_to_end(tmp_path):
    physics = tmp_path / "physics.yaml"
    shutil.copyfile(engine.PARAMS_PATH, physics)
    before = physics.read_text(encoding="utf-8")
    out = tmp_path / "runs" / "calibration.json"
    report = cal.calibrate(
        mode="synthetic", physics_path=physics, out_path=out, steps=16, passes=1,
        seed=5, verbose=False,
    )
    assert out.exists()
    on_disk = json.loads(out.read_text(encoding="utf-8"))
    assert on_disk["source"] == "synthetic_selfcheck"
    assert report["source"] == "synthetic_selfcheck" and report["n_events"] == 2
    assert report["yaml_updated"] is False
    assert physics.read_text(encoding="utf-8") == before        # synthetic never edits yaml
    assert report["score"] >= report["start_score"]
    assert set(report["best_params"]) == {"p_h", "c1", "c2", "a"}
    assert len(report["events"]) == 2 and "iou" in report["events"][0]
    assert "synthetic_truth" in report and report["grid"]["shape"] == [64, 64]
    # explicit write=True on a synthetic run still writes (for testing the write path)
    report2 = cal.calibrate(
        mode="synthetic", physics_path=physics, out_path=out, steps=12, passes=1,
        seed=5, write=True, verbose=False,
    )
    assert report2["yaml_updated"] is True
    for k, v in report2["best_params"].items():
        assert engine.load_params(physics)[k] == pytest.approx(v)
    engine.reload_params()


def test_calibrate_real_path_with_stubbed_loader(tmp_path, monkeypatch):
    grid = tw.make_grid(0, "flat")
    truth = {"p_h": 0.3, "c1": 0.05, "c2": 0.1, "a": 0.03}
    mask = cal.simulate(grid, (32, 32), [cal.DEFAULT_WEATHER] * 14, 14, truth, seed=1)
    cells = np.argwhere(mask)
    rng = np.random.default_rng(0)
    pick = cells[rng.choice(len(cells), size=min(30, len(cells)), replace=False)]
    rows = [(f"2024-04-02T04:{i:02d}:00Z", int(r), int(c), 0.6, 5.0)
            for i, (r, c) in enumerate(pick)]
    fires = _fires(rows)
    monkeypatch.setattr(cal, "_load_real_inputs",
                        lambda raw, fp, steps: (grid, fires, None, ["stub loader"]))
    physics = tmp_path / "physics.yaml"
    shutil.copyfile(engine.PARAMS_PATH, physics)
    out = tmp_path / "runs" / "calibration.json"
    report = cal.calibrate(mode="auto", physics_path=physics, out_path=out, steps=14,
                           passes=1, seed=3, verbose=False)
    assert report["source"] == "firms_detections"
    assert report["yaml_updated"] is True
    assert report["events"][0]["date"] == "2024-04-02"
    assert 0.05 < report["score"] <= 1.0
    assert report["score"] >= report["start_score"]
    assert any("stub loader" in n for n in report["notes"])
    updated = engine.load_params(physics)
    for k, v in report["best_params"].items():
        assert updated[k] == pytest.approx(v)
    engine.reload_params()          # drop the cache after the tmp write
    assert engine.load_params()["p_h"] == 0.028


def test_main_cli_synthetic(tmp_path, capsys):
    physics = tmp_path / "physics.yaml"
    shutil.copyfile(engine.PARAMS_PATH, physics)
    out = tmp_path / "cal.json"
    rc = cal.main(["--synthetic", "--quiet", "--steps", "10", "--passes", "1",
                   "--physics", str(physics), "--out", str(out)])
    assert rc == 0 and out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["source"] == "synthetic_selfcheck" and data["steps"] == 10
    assert physics.read_text(encoding="utf-8") == engine.PARAMS_PATH.read_text(encoding="utf-8")
    engine.reload_params()
