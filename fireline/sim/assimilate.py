"""FIRMS perimeter assimilation for the fire-spread step hook.

Observations may be 64x64 cell masks or sets of 4x4-cell block coordinates
``(block_row, block_col)``. A block observation is represented in the fine grid
by its center cell, moved to the nearest burnable cell in that block if needed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable

import numpy as np

from fireline.contracts import GRID_N, CellState, GridState, StepHook, Weather

BLOCK_CELLS = 4
BLOCK_N = GRID_N // BLOCK_CELLS


def _block_cells(blocks: Iterable[tuple[int, int]], burnable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return representative cells and the original positive 400 m blocks."""
    block_mask = np.zeros((BLOCK_N, BLOCK_N), dtype=bool)
    cell_mask = np.zeros((GRID_N, GRID_N), dtype=bool)
    for pair in blocks:
        if len(pair) != 2:
            raise ValueError(f"block coordinate must be (row, col), got {pair!r}")
        br, bc = pair
        if isinstance(br, bool) or isinstance(bc, bool) or int(br) != br or int(bc) != bc:
            raise ValueError(f"block coordinate must contain integers, got {pair!r}")
        br, bc = int(br), int(bc)
        if not (0 <= br < BLOCK_N and 0 <= bc < BLOCK_N):
            raise ValueError(f"400 m block {(br, bc)} outside {BLOCK_N}x{BLOCK_N} grid")
        block_mask[br, bc] = True
        r0, c0 = br * BLOCK_CELLS, bc * BLOCK_CELLS
        candidates = np.argwhere(burnable[r0:r0 + BLOCK_CELLS, c0:c0 + BLOCK_CELLS])
        if candidates.size:
            # Pick the burnable cell nearest the block center; argwhere order
            # gives deterministic row/column tie-breaking.
            dist2 = np.square(candidates[:, 0] - 1.5) + np.square(candidates[:, 1] - 1.5)
            rr, cc = candidates[int(np.argmin(dist2))]
            cell_mask[r0 + int(rr), c0 + int(cc)] = True
    return cell_mask, block_mask


def normalize_observation(observation: object, burnable: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return fine-cell representatives and the 16x16 observed-block mask."""
    if isinstance(observation, (set, frozenset)):
        return _block_cells(observation, burnable)
    mask = np.asarray(observation)
    if mask.shape != (GRID_N, GRID_N):
        raise ValueError(f"cell observation must have shape {(GRID_N, GRID_N)}, got {mask.shape}")
    cells = mask.astype(bool, copy=True)
    blocks = cells.reshape(BLOCK_N, BLOCK_CELLS, BLOCK_N, BLOCK_CELLS).any(axis=(1, 3))
    return cells, blocks


def _expand_blocks(block_mask: np.ndarray) -> np.ndarray:
    return np.repeat(np.repeat(block_mask, BLOCK_CELLS, axis=0), BLOCK_CELLS, axis=1)


def _nearby_blocks(block_mask: np.ndarray, radius: int = 1) -> np.ndarray:
    padded = np.pad(block_mask, radius, mode="constant", constant_values=False)
    out = np.zeros_like(block_mask)
    for dr in range(2 * radius + 1):
        for dc in range(2 * radius + 1):
            out |= padded[dr:dr + BLOCK_N, dc:dc + BLOCK_N]
    return out


def assimilation_hook(observations: list[tuple[int, np.ndarray | set[tuple[int, int]]]]) -> StepHook:
    """Build a deterministic hook that reconciles sim fire state at observations.

    At a matching step, observed blocks/cells add burning state where the grid
    is burnable and still unburnt. Sim burning more than one 400 m block from all
    observations is marked burnt. Firebreak/suppressed cells are left intact.
    The hook sets ``grid.meta['assimilated_at']`` to the last applied step.
    """
    raw_by_step: dict[int, list[object]] = defaultdict(list)
    for item in observations:
        if not isinstance(item, tuple) or len(item) != 2:
            raise TypeError("each observation must be a (step, cell-mask-or-block-set) tuple")
        step_index, observation = item
        if isinstance(step_index, bool) or int(step_index) != step_index or step_index < 0:
            raise ValueError(f"observation step must be a nonnegative integer, got {step_index!r}")
        raw_by_step[int(step_index)].append(observation)

    def hook(t: int, grid: GridState, weather: Weather) -> GridState:
        del weather  # assimilation is observation-driven, not weather-dependent
        if t not in raw_by_step:
            return grid
        observed_cells = np.zeros(grid.shape, dtype=bool)
        observed_blocks = np.zeros((BLOCK_N, BLOCK_N), dtype=bool)
        for observation in raw_by_step[t]:
            cells, blocks = normalize_observation(observation, grid.burnable)
            observed_cells |= cells
            observed_blocks |= blocks
        near = _expand_blocks(_nearby_blocks(observed_blocks, radius=1))
        burning = grid.state == CellState.BURNING
        grid.state[burning & ~near] = int(CellState.BURNT)
        newly_observed = ((grid.state == CellState.UNBURNT) & observed_cells & grid.burnable)
        grid.state[newly_observed] = int(CellState.BURNING)
        grid.burn_steps_left[newly_observed] = 0
        if grid.meta is None:
            grid.meta = {}
        grid.meta["assimilated_at"] = int(t)
        return grid

    return hook


def _smoke() -> int:
    from fireline import testworld

    grid = testworld.make_grid(0, "flat")
    grid.state[32, 32] = CellState.BURNING
    observation = np.zeros((GRID_N, GRID_N), dtype=bool)
    observation[32, 33] = True
    hook = assimilation_hook([(0, observation)])
    weather = testworld.make_weather(1, seed=0)[0]
    hook(0, grid, weather)
    assert grid.state[32, 33] == CellState.BURNING
    assert grid.meta["assimilated_at"] == 0
    print("assimilation smoke ok")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    return _smoke() if args.smoke else _smoke()


if __name__ == "__main__":
    raise SystemExit(main())
