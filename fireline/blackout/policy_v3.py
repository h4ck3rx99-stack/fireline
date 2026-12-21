"""Optimised-v3 dispatch policy for the Blackout (lead). Tuned on CAL01 only.

1. Commitment / hysteresis: a unit keeps its task unless the target became invalid (direct
   attack target no longer burning; firebreak target no longer unburnt) or a new option beats
   it by more than `hysteresis` (relative utility). No re-issuing orders mid-route otherwise.
2. Plans against the posterior: grid.ignition_prob holds P(newly affected within the horizon)
   from the forecast. A burning cell's value = sum over its unburnt burnable 8-neighbours of
   (p_floor + P) x (1 + downwind alignment); neighbours below `p_thr` count only p_floor.
   Firebreak candidates: unburnt cells with P >= p_thr adjacent to fire, value x fb_mult.
3. Travel penalty: utility = value - travel_w x steps-to-arrive (Chebyshev cells / speed).
4. Capacity-aware: direct attack on burning flank/head cells is the default; firebreaks only
   enter through fb_mult (0 = never), so small sorties aren't spent on long lines.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from fireline.contracts import Action, ActionKind, CellState, GridState, Unit, UnitType, Weather

NB = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]


@dataclass
class OptimisedV3:
    hysteresis: float = 0.3
    p_thr: float = 0.05
    p_floor: float = 0.05
    travel_w: float = 0.5
    fb_mult: float = 0.0
    excl_radius: int = 0          # 0: units may share a cell's area; 1: keep targets apart
    name: str = "optimised_v3"
    busy: set = field(default_factory=set)
    _task: dict = field(default_factory=dict)      # unit_id -> (kind, (x, y), utility)

    # ------------------------------------------------------------------ values
    def _values(self, grid: GridState, weather: Weather):
        n = grid.shape[0]
        risk = np.asarray(grid.ignition_prob, float)
        unb = (grid.state == CellState.UNBURNT) & grid.burnable
        burning = grid.state == CellState.BURNING
        to = np.radians((weather.wind_dir_deg + 180.0) % 360.0)
        wx, wy = np.sin(to), np.cos(to)           # x east, y north (y index increases north)
        contrib = np.where(risk >= self.p_thr, self.p_floor + risk, self.p_floor) * unb
        da = np.zeros((n, n))
        for dx, dy in NB:
            align = 1.0 + max(0.0, (dx * wx + dy * wy) / np.hypot(dx, dy))
            sh = np.zeros((n, n))
            ys = slice(max(0, -dy), n - max(0, dy)); yd = slice(max(0, dy), n - max(0, -dy))
            xs = slice(max(0, -dx), n - max(0, dx)); xd = slice(max(0, dx), n - max(0, -dx))
            sh[ys, xs] = contrib[yd, xd]             # value of neighbour (x+dx, y+dy)
            da += align * sh
        da *= burning
        fb = np.zeros((n, n))
        if self.fb_mult > 0:
            near_fire = np.zeros((n, n), bool)
            for dx, dy in NB:
                ys = slice(max(0, -dy), n - max(0, dy)); yd = slice(max(0, dy), n - max(0, -dy))
                xs = slice(max(0, -dx), n - max(0, dx)); xd = slice(max(0, dx), n - max(0, -dx))
                near_fire[ys, xs] |= burning[yd, xd]
            fb = self.fb_mult * (self.p_floor + risk) * unb * near_fire * (risk >= self.p_thr)
        return da, fb

    def _valid(self, grid: GridState, kind: ActionKind, xy) -> bool:
        s = grid.state[xy[1], xy[0]]
        return s == CellState.BURNING if kind == ActionKind.DIRECT_ATTACK else s == CellState.UNBURNT

    # ------------------------------------------------------------------ plan
    def plan(self, t: int, grid: GridState, weather: Weather, units: list[Unit],
             unit_types: dict[str, UnitType]) -> list[Action]:
        da, fb = self._values(grid, weather)
        cand = [(ActionKind.DIRECT_ATTACK, np.argwhere(da > 0), da)]
        if self.fb_mult > 0:
            cand.append((ActionKind.FIREBREAK, np.argwhere(fb > 0), fb))
        taken: set = set()
        acts: list[Action] = []
        # units with valid committed tasks first, so they keep their targets
        order = sorted(units, key=lambda u: 0 if u.id in self._task else 1)
        for u in order:
            if u.id in self.busy or u.capacity_left <= 0:
                continue
            ut = unit_types[u.type]
            speed = max(ut.speed_cells_per_step, 1e-6)
            best = None
            for kind, rc, val in cand:
                if kind not in ut.actions or not len(rc):
                    continue
                ys, xs = rc[:, 0], rc[:, 1]
                eta = np.maximum(abs(xs - u.x), abs(ys - u.y)) / speed
                util = val[ys, xs] - self.travel_w * eta
                for i in np.argsort(-util)[:20]:
                    xy = (int(xs[i]), int(ys[i]))
                    if self.excl_radius > 0 and any(
                            max(abs(xy[0] - a), abs(xy[1] - b)) <= self.excl_radius
                            for a, b in taken):
                        continue
                    if best is None or util[i] > best[2]:
                        best = (kind, xy, float(util[i]))
                    break
            cur = self._task.get(u.id)
            if cur is not None and self._valid(grid, cur[0], cur[1]):
                cur_u = float((da if cur[0] == ActionKind.DIRECT_ATTACK else fb)[cur[1][1], cur[1][0]]
                              - self.travel_w * max(abs(cur[1][0] - u.x), abs(cur[1][1] - u.y)) / speed)
                if best is None or best[2] <= cur_u + self.hysteresis * max(abs(cur_u), 1e-6):
                    taken.add(cur[1])
                    # keep the task: re-issue the SAME order (the controller ignores identical
                    # orders, so no mid-route change; restores it after a refill)
                    acts.append(Action(u.id, cur[0], cur[1], priority=cur[2], reason="v3 committed"))
                    continue
            if best is None:
                self._task.pop(u.id, None)
                continue
            self._task[u.id] = best
            taken.add(best[1])
            acts.append(Action(u.id, best[0], best[1], priority=best[2], reason="v3 posterior value"))
        return acts
