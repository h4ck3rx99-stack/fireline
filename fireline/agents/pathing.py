"""A* on terrain cost. Burning cells are impassable; cells next to fire cost more; slope above the
unit's limit is impassable; water is impassable for ground units (air ignores terrain)."""
from __future__ import annotations

import heapq

import numpy as np

from fireline.contracts import NEIGHBOURS, CellState, GridState, UnitType

SQRT2 = 2 ** 0.5


def fire_proximity(state: np.ndarray, radius: int = 2) -> np.ndarray:
    """1 at burning cells, decaying to 0 at `radius` cells (Chebyshev)."""
    burning = state == CellState.BURNING
    out = burning.astype(np.float32)
    cur = burning.copy()
    for k in range(1, radius + 1):
        grown = cur.copy()
        grown[1:, :] |= cur[:-1, :]; grown[:-1, :] |= cur[1:, :]
        grown[:, 1:] |= cur[:, :-1]; grown[:, :-1] |= cur[:, 1:]
        grown[1:, 1:] |= cur[:-1, :-1]; grown[:-1, :-1] |= cur[1:, 1:]
        grown[1:, :-1] |= cur[:-1, 1:]; grown[:-1, 1:] |= cur[1:, :-1]
        out = np.maximum(out, np.where(grown & ~cur, 1 - k / (radius + 1), 0)).astype(np.float32)
        cur = grown
    return out


def cost_grid(grid: GridState, ut: UnitType, fire_penalty: float = 4.0) -> np.ndarray:
    """Per-cell entry cost (>=1) or inf for impassable."""
    if ut.name == "air_tanker" or ut.can_enter_slope_max >= 90:
        c = np.ones(grid.shape, dtype=np.float64)
        c[grid.state == CellState.BURNING] = np.inf  # never enters a burning cell
        return c
    c = grid.travel_cost.astype(np.float64) * (1 + grid.slope_deg / 15.0)
    c = c * (1 + fire_penalty * fire_proximity(grid.state))
    c[grid.slope_deg > ut.can_enter_slope_max] = np.inf
    # non-burnable ground (water, mostly) blocks ground units unless the data marks it as cheap
    # to cross (travel_cost < 1, e.g. a road/bridge layer added at the twist)
    c[(~grid.burnable) & (grid.travel_cost >= 1.0)] = np.inf
    c[grid.state == CellState.BURNING] = np.inf
    return c


def astar(cost: np.ndarray, start: tuple[int, int], goal: tuple[int, int],
          max_expand: int = 20000) -> list[tuple[int, int]] | None:
    """Path of (x, y) cells from start to goal inclusive, or None. Start cell is always allowed."""
    sx, sy = start; gx, gy = goal
    n0, n1 = cost.shape
    if not (0 <= gx < n1 and 0 <= gy < n0) or not np.isfinite(cost[gy, gx]):
        return None
    if start == goal:
        return [start]
    h = lambda x, y: max(abs(x - gx), abs(y - gy)) + (SQRT2 - 1) * min(abs(x - gx), abs(y - gy))  # noqa: E731
    g = {start: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    pq = [(h(sx, sy), 0.0, start)]
    closed = set()
    while pq and len(closed) < max_expand:
        _, gc, cur = heapq.heappop(pq)
        if cur in closed:
            continue
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]; path.append(cur)
            return path[::-1]
        closed.add(cur)
        cx, cy = cur
        for dr, dc in NEIGHBOURS:
            nx, ny = cx + dc, cy + dr
            if not (0 <= nx < n1 and 0 <= ny < n0) or (nx, ny) in closed:
                continue
            cc = cost[ny, nx]
            if not np.isfinite(cc):
                continue
            ng = gc + cc * (SQRT2 if dr and dc else 1.0)
            if ng < g.get((nx, ny), np.inf):
                g[(nx, ny)] = ng; parent[(nx, ny)] = cur
                heapq.heappush(pq, (ng + h(nx, ny), ng, (nx, ny)))
    return None


def path_length_m(path: list[tuple[int, int]], cell_m: float = 100.0) -> float:
    return float(sum(cell_m * (SQRT2 if (a[0] != b[0] and a[1] != b[1]) else 1.0)
                     for a, b in zip(path, path[1:])))


def travel_steps(path: list[tuple[int, int]] | None, ut: UnitType) -> float:
    if path is None:
        return np.inf
    return (len(path) - 1) / max(ut.speed_cells_per_step, 1e-6)
