"""Synthetic checks for observation-driven fire-state correction."""
from __future__ import annotations

import numpy as np

from fireline import testworld
from fireline.contracts import CellState
from fireline.sim.assimilate import assimilation_hook
from fireline.sim.engine import run


def test_assimilation_reconciles_drift_and_preserves_firebreaks():
    grid = testworld.make_grid(0, "flat")
    grid.state[6, 6] = CellState.BURNING           # within one block of observed fire
    grid.state[60, 60] = CellState.BURNING         # well outside observed perimeter
    grid.state[8, 8] = CellState.SUPPRESSED        # firebreak must remain
    observed = np.zeros((64, 64), dtype=bool)
    observed[9, 9] = True

    hook = assimilation_hook([(4, observed)])
    hook(4, grid, testworld.make_weather(1, seed=0)[0])

    assert grid.state[9, 9] == CellState.BURNING
    assert grid.state[6, 6] == CellState.BURNING
    assert grid.state[60, 60] == CellState.BURNT
    assert grid.state[8, 8] == CellState.SUPPRESSED
    assert grid.meta["assimilated_at"] == 4
    grid.validate()


def test_block_observation_uses_deterministic_burnable_representative():
    grid = testworld.make_grid(0, "flat")
    observed = {(4, 4)}
    hook = assimilation_hook([(2, observed)])
    hook(2, grid, testworld.make_weather(1, seed=0)[0])
    burning = np.argwhere(grid.state == CellState.BURNING)
    assert burning.shape == (1, 2)
    assert 16 <= burning[0, 0] < 20 and 16 <= burning[0, 1] < 20


def test_assimilation_run_is_deterministic():
    grid = testworld.make_grid(0, "flat")
    grid.state[32, 32] = CellState.BURNING
    observed = np.zeros((64, 64), dtype=bool)
    observed[30, 30] = True
    weather = testworld.make_weather(6, seed=0, wind_speed_ms=3.0)
    first = run(grid.copy(), weather, 6, seed=17,
                hooks=assimilation_hook([(2, observed)]))
    second = run(grid.copy(), weather, 6, seed=17,
                 hooks=assimilation_hook([(2, observed)]))
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
