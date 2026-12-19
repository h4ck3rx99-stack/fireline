"""Unit controller: turns policy Actions into movement + grid effects, every sim step.

Used as a sim hook: `UnitController.hook(policy)` returns a StepHook that, each step, asks the
policy for actions, moves units along A* paths, applies effects, and records a frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fireline.contracts import (
    CELL_M, DT_MIN, ActionKind, Action, CellState, Frame, GridState, Policy, StepHook, Unit,
    UnitType, Weather,
)
from fireline.agents.pathing import astar, cost_grid, path_length_m

WET_DECAY = 0.97      # wetness multiplier per step (~ half-life 3.8 h)
WET_MOISTURE = 0.95   # fuel moisture of a freshly wetted cell


def cheb(a: tuple[int, int], b: tuple[int, int]) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


@dataclass
class _Order:
    action: Action
    path: list[tuple[int, int]] = field(default_factory=list)  # remaining cells, excluding current


class UnitController:
    def __init__(self, units: list[Unit], unit_types: dict[str, UnitType], record_risk_every: int = 6):
        self.units = units
        self.types = unit_types
        self.orders: dict[str, _Order] = {}
        self.progress: dict[str, float] = {u.id: 0.0 for u in units}
        self.frames: list[Frame] = []
        self.events: list[dict] = []
        self.base_moisture: np.ndarray | None = None
        self.record_risk_every = record_risk_every
        self.last_plan: list[Action] = []

    # ------------------------------------------------------------------ effects
    def _cells(self, ut: UnitType, target: tuple[int, int], shape) -> list[tuple[int, int]]:
        """Cells affected by one action: a 3x3 drop for air tankers, else the single cell."""
        x, y = target
        if ut.name == "air_tanker":
            return [(x + dx, y + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                    if 0 <= x + dx < shape[1] and 0 <= y + dy < shape[0]]
        return [target]

    def _apply_effect(self, grid: GridState, u: Unit, ut: UnitType, a: Action) -> bool:
        cells = self._cells(ut, a.target, grid.shape)
        done = False
        for x, y in cells:
            s = grid.state[y, x]
            if a.kind == ActionKind.FIREBREAK and s == CellState.UNBURNT and grid.burnable[y, x]:
                grid.state[y, x] = CellState.SUPPRESSED; done = True
            elif a.kind == ActionKind.WET_LINE and s == CellState.UNBURNT and grid.burnable[y, x]:
                grid.wetness[y, x] = 1.0
                grid.fuel_moisture[y, x] = max(grid.fuel_moisture[y, x], WET_MOISTURE); done = True
            elif a.kind == ActionKind.DIRECT_ATTACK and s == CellState.BURNING:
                grid.state[y, x] = CellState.BURNT
                grid.burn_steps_left[y, x] = 0; done = True
        return done

    def _decay_wetness(self, grid: GridState) -> None:
        if self.base_moisture is None:
            self.base_moisture = grid.fuel_moisture.copy()
        grid.wetness *= np.float32(WET_DECAY)
        grid.wetness[grid.wetness < 0.02] = 0
        grid.fuel_moisture[:] = np.maximum(self.base_moisture,
                                           np.minimum(1.0, grid.wetness * WET_MOISTURE)).astype(np.float32)

    # ------------------------------------------------------------------ step
    def step(self, t: int, grid: GridState, weather: Weather, actions: list[Action]) -> None:
        self._decay_wetness(grid)
        for a in actions:
            cur = self.orders.get(a.unit_id)
            if cur is None or cur.action.kind != a.kind or cur.action.target != a.target:
                self.orders[a.unit_id] = _Order(a)
        costs: dict[str, np.ndarray] = {}
        frame_units = []
        for u in self.units:
            ut = self.types[u.type]
            u.cooldown_left = max(0, u.cooldown_left - 1)
            label = ActionKind.IDLE
            if u.capacity_left <= 0 and (u.id not in self.orders or self.orders[u.id].action.kind != ActionKind.REFILL):
                tgt, why = self.refill_point(u, ut, grid)
                self.orders[u.id] = _Order(Action(u.id, ActionKind.REFILL, tgt, reason=why))
            o = self.orders.get(u.id)
            if o is not None:
                a = o.action
                goal = a.target
                reach = 0 if a.kind == ActionKind.MOVE else (
                    1 if a.kind == ActionKind.REFILL and a.reason == "water" else
                    0 if a.kind == ActionKind.REFILL else ut.reach_cells)
                if cheb((u.x, u.y), goal) <= reach:
                    if a.kind == ActionKind.REFILL:
                        u.capacity_left = ut.capacity; label = ActionKind.REFILL
                        del self.orders[u.id]
                    elif a.kind == ActionKind.MOVE:
                        del self.orders[u.id]
                    elif u.cooldown_left == 0:
                        if self._apply_effect(grid, u, ut, a):
                            u.capacity_left -= 1
                            u.cooldown_left = ut.cooldown_steps
                            u.resources_used += ut.action_cost
                            label = a.kind
                            self.events.append({"t": t, "unit": u.id, "kind": a.kind.value,
                                                "x": a.target[0], "y": a.target[1]})
                        del self.orders[u.id]
                else:
                    label = self._move(u, ut, o, grid, costs)
            u.action = label
            frame_units.append({"id": u.id, "type": u.type, "x": int(u.x), "y": int(u.y),
                                "action": label.value})
        risk = None
        if t % self.record_risk_every == 0:
            ip = grid.ignition_prob.astype(np.float32)
            mx = float(ip.max())
            # relative risk index 0..1 for display (calibrated cell-month probabilities are ~1e-4)
            risk = (ip / mx).astype(np.float32) if mx > 0 else ip
        self.frames.append(Frame(t=t * DT_MIN, state=grid.state.copy(), units=frame_units, risk=risk))

    def _move(self, u: Unit, ut: UnitType, o: _Order, grid: GridState,
              costs: dict[str, np.ndarray]) -> ActionKind:
        if ut.name not in costs:
            costs[ut.name] = cost_grid(grid, ut)
        cost = costs[ut.name]
        need = not o.path or any(not np.isfinite(cost[y, x]) for x, y in o.path[:3])
        if need:
            k = o.action.kind
            r = 0 if k == ActionKind.MOVE else (1 if k == ActionKind.REFILL and o.action.reason == "water"
                                                 else 0 if k == ActionKind.REFILL else ut.reach_cells)
            goal = self._approach_cell(o.action.target, cost, (u.x, u.y), r)
            p = None if goal is None else astar(cost, (u.x, u.y), goal)
            if not p:
                self.orders.pop(u.id, None)  # unreachable: drop, policy will re-plan
                return ActionKind.IDLE
            o.path = p[1:]
        self.progress[u.id] += ut.speed_cells_per_step
        moved = [(u.x, u.y)]
        while self.progress[u.id] >= 1.0 and o.path:
            nx, ny = o.path[0]
            if not np.isfinite(cost[ny, nx]):
                o.path = []
                break
            o.path.pop(0); u.x, u.y = nx, ny; moved.append((nx, ny))
            self.progress[u.id] -= 1.0
        if not o.path:
            self.progress[u.id] = 0.0
        u.travel_m += path_length_m(moved, CELL_M)
        return ActionKind.MOVE

    @staticmethod
    def _approach_cell(target, cost, start, reach):
        """Nearest passable cell within `reach` of target (prefer closest to start)."""
        tx, ty = target
        best, bd = None, np.inf
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                x, y = tx + dx, ty + dy
                if 0 <= x < cost.shape[1] and 0 <= y < cost.shape[0] and np.isfinite(cost[y, x]):
                    d = cheb((x, y), start)
                    if d < bd:
                        best, bd = (x, y), d
        return best

    WATER_REFILL = ("engine", "air_tanker")

    def refill_point(self, u: Unit, ut: UnitType, grid: GridState) -> tuple[tuple[int, int], str]:
        """Engines/air tankers draft from the nearest water body (water = non-burnable, no fuel,
        not a firebreak); everyone else returns to base."""
        if ut.name in self.WATER_REFILL:
            water = (~grid.burnable) & (grid.fuel_class == 0)
            ys, xs = np.nonzero(water)
            if len(xs):
                d = np.maximum(abs(xs - u.x), abs(ys - u.y))
                i = int(np.argmin(d))
                return (int(xs[i]), int(ys[i])), "water"
        return (u.base or (u.x, u.y)), "base"

    # ------------------------------------------------------------------ hook
    def hook(self, policy: Policy | None) -> StepHook:
        def _h(t: int, grid: GridState, weather: Weather) -> GridState:
            if policy is not None and hasattr(policy, "busy"):
                policy.busy = {k for k, o in self.orders.items()
                               if o.action.kind == ActionKind.REFILL}
            acts = [] if policy is None else policy.plan(t, grid, weather, self.units, self.types)
            self.last_plan = acts or self.last_plan
            self.step(t, grid, weather, acts)
            return grid
        return _h

    def totals(self) -> dict[str, float]:
        return {"resources_used": float(sum(u.resources_used for u in self.units)),
                "total_travel_km": float(sum(u.travel_m for u in self.units) / 1000.0)}
