"""Rate-of-spread / burned-area sanity targets for the DEFAULT physics params (OWNER: physics).

Locks the physically plausible Nilgiris regime requested after integration feedback:
  (1) flat grass tailing fire (no wind): radial ~0.1-0.2 km/h (about 1 cell per 3-6 steps)
  (2) flat grass with 5 m/s wind: head fire ~0.6-1.2 km/h (1-2 cells/step), backing < 0.1 km/h
  (3) tree fuel spreads slower than grass
  (4) testworld hills, seeds 0..4, single ignition, 5 m/s wind, 72 steps: median 150-800 ha

Rates of spread are measured from the burned extent along the wind axis (and the mean of the
four cardinal extents for the no-wind case), fitted by least squares over time in steps.
1 cell = 100 m, 1 step = 10 min  ->  1 cell/step = 0.6 km/h, 1 cell = 1 ha.
"""
from __future__ import annotations

import numpy as np

from fireline import testworld as tw
from fireline.contracts import CellState, FuelClass
from fireline.sim import calibrate as cal
from fireline.sim.engine import run

BURN = (int(CellState.BURNING), int(CellState.BURNT))
CELL_KMH = cal.CELL_KMH          # 0.6 km/h per cell/step
CENTER = 32
NO_WIND_SEEDS = (0, 1, 2, 3, 4)
HILLS_SEEDS = (0, 1, 2, 3, 4)


def _lit(kind: str = "flat", fuel: FuelClass | None = None,
         x: int = CENTER, y: int = CENTER):
    g = tw.make_grid(0, kind)
    if fuel is not None:
        g.fuel_class[:] = int(fuel)
    g.state[y, x] = CellState.BURNING
    g.burn_steps_left[y, x] = 0          # engine gives it the fuel class's full duration
    return g


def _slope(ts, rs) -> float:
    return float(np.polyfit(np.asarray(ts, float), np.asarray(rs, float), 1)[0])


def _radial_slope(fuel: FuelClass | None, seed: int, steps: int = 80) -> float:
    """Radial ROS (cells/step) from the mean of the four cardinal burned extents."""
    g = _lit("flat", fuel)
    w = tw.make_weather(steps, seed=0, wind_speed_ms=0.0, wind_dir_deg=270.0)
    states = run(g, w, steps, seed=seed)
    ts = list(range(10, 51))
    rs = []
    for t in ts:
        ys, xs = np.nonzero(np.isin(states[t], BURN))
        if xs.size == 0:
            rs.append(0.0)
            continue
        rs.append(float(np.mean([
            xs.max() - CENTER, CENTER - xs.min(), ys.max() - CENTER, CENTER - ys.min(),
        ])))
    return _slope(ts, rs)


def _wind_ros(fuel: FuelClass | None, seed: int, steps: int = 60) -> tuple[float, float]:
    """(head, backing) ROS in cells/step with wind FROM the west (blowing east)."""
    g = _lit("flat", fuel)
    w = tw.make_weather(steps, seed=0, wind_speed_ms=5.0, wind_dir_deg=270.0)
    states = run(g, w, steps, seed=seed)
    head, back = [], []
    for t in range(steps + 1):
        ys, xs = np.nonzero(np.isin(states[t], BURN))
        head.append(float(xs.max() - CENTER) if xs.size else 0.0)
        back.append(float(CENTER - xs.min()) if xs.size else 0.0)
    return _slope(range(3, 31), head[3:31]), _slope(range(10, 61), back[10:61])


def test_flat_grass_no_wind_radial_ros():
    slopes = [_radial_slope(None, s) for s in NO_WIND_SEEDS]
    mean_speed = float(np.mean(slopes))
    kmh = mean_speed * CELL_KMH
    assert 0.1 <= kmh <= 0.2, f"no-wind radial {kmh:.3f} km/h not in [0.1, 0.2] ({slopes})"
    # ~1 cell per 3-6 steps
    steps_per_cell = 1.0 / mean_speed
    assert 3.0 <= steps_per_cell <= 6.0, f"{steps_per_cell:.2f} steps/cell not in [3, 6]"


def test_flat_grass_5ms_head_and_backing_ros():
    heads, backs = zip(*(_wind_ros(None, s) for s in NO_WIND_SEEDS))
    head = float(np.mean(heads))
    back = float(np.mean(backs))
    head_kmh, back_kmh = head * CELL_KMH, back * CELL_KMH
    assert 0.6 - 1e-6 <= head_kmh <= 1.2, f"head {head_kmh:.3f} km/h ({heads}) not in [0.6, 1.2]"
    assert 1.0 - 1e-6 <= head <= 2.0, f"head {head:.3f} cells/step not in [1, 2]"
    assert back_kmh < 0.1, f"backing {back_kmh:.3f} km/h >= 0.1 ({backs})"


def test_tree_spreads_slower_than_grass():
    grass = float(np.mean([_radial_slope(None, s) for s in NO_WIND_SEEDS]))
    tree = float(np.mean([_radial_slope(FuelClass.TREE, s) for s in NO_WIND_SEEDS]))
    assert tree < grass, f"tree {tree:.3f} vs grass {grass:.3f} cells/step"
    g_head = float(np.mean([_wind_ros(None, s)[0] for s in NO_WIND_SEEDS]))
    t_head = float(np.mean([_wind_ros(FuelClass.TREE, s)[0] for s in NO_WIND_SEEDS]))
    assert t_head <= g_head, f"tree head {t_head:.3f} vs grass head {g_head:.3f} cells/step"


def test_hills_72_steps_median_burned_area():
    ha = []
    for s in HILLS_SEEDS:
        g = tw.ignite(tw.make_grid(0, "hills"), seed=s)
        w = tw.make_weather(72, seed=s, wind_speed_ms=5.0)
        states = run(g, w, 72, seed=s)
        ha.append(int(np.isin(states[-1], BURN).sum()))     # 1 cell = 1 ha
    median = float(np.median(ha))
    assert 150 <= median <= 800, f"median {median} ha not in [150, 800] ({ha})"


def test_ros_report_records_chosen_params_and_measurements(tmp_path):
    out = tmp_path / "calibration.json"
    report = cal.ros_report(out_path=out, verbose=False)
    assert out.exists() and report["source"] == "ros_targets"
    assert report["passed"] is True
    assert report["targets"] == cal.ROS_TARGETS
    p = report["params"]
    assert {"p_h", "c1", "c2", "a", "p_veg_TREE", "burn_steps_GRASS", "burn_steps_TREE"} <= set(p)
    m = report["measured"]
    assert 0.1 <= m["flat_grass_no_wind_radial_kmh"] <= 0.2
    assert 0.6 - 1e-6 <= m["flat_grass_5ms_head_kmh"] <= 1.2
    assert m["flat_grass_5ms_backing_kmh"] < 0.1
    assert m["flat_tree_no_wind_radial_kmh"] < m["flat_grass_no_wind_radial_kmh"]
    assert 150 <= m["hills_median_ha"] <= 800
