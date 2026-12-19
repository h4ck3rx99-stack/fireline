"""Dispatch policies.

GreedyPolicy (baseline): every unit goes to the burning cell nearest to it, first come first
served, no coordination; attacks it directly if it can, otherwise cuts a firebreak next to it.

OptimisedPolicy: every K steps (or on a wind change) runs a short look-ahead ensemble of the fire
sim to get per-cell arrival probability/time, builds candidate containment cells AHEAD of the front
(arrival window the unit can beat), scores them by risk x value, and assigns units with the
Hungarian algorithm on cost = travel time + cooldown wait - priority.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from fireline.contracts import (
    Action, ActionKind, CellState, GridState, Unit, UnitType, Weather,
)
from fireline.eval.simfallback import get_sim


def _burning_xy(grid: GridState) -> np.ndarray:
    rc = np.argwhere(grid.state == CellState.BURNING)
    return rc[:, ::-1] if len(rc) else np.zeros((0, 2), int)  # (x, y)


def _work_kind(ut: UnitType, burning_target: bool) -> ActionKind | None:
    if burning_target and ActionKind.DIRECT_ATTACK in ut.actions:
        return ActionKind.DIRECT_ATTACK
    for k in (ActionKind.FIREBREAK, ActionKind.WET_LINE):
        if k in ut.actions:
            return k
    return None


@dataclass
class GreedyPolicy:
    name: str = "baseline_greedy"
    busy: set = field(default_factory=set)

    def plan(self, t: int, grid: GridState, weather: Weather, units: list[Unit],
             unit_types: dict[str, UnitType]) -> list[Action]:
        fire = _burning_xy(grid)
        if not len(fire):
            return []
        acts = []
        for u in units:
            if u.id in self.busy:
                continue
            ut = unit_types[u.type]
            d = np.maximum(abs(fire[:, 0] - u.x), abs(fire[:, 1] - u.y))
            fx, fy = (int(v) for v in fire[int(np.argmin(d))])
            kind = _work_kind(ut, True)
            if kind is None:
                continue
            if kind == ActionKind.DIRECT_ATTACK:
                acts.append(Action(u.id, kind, (fx, fy), reason="nearest fire"))
                continue
            # firebreak/wet line on the unburnt neighbour of that fire cell closest to the unit
            best, bd = None, 1e9
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    x, y = fx + dx, fy + dy
                    if 0 <= x < grid.shape[1] and 0 <= y < grid.shape[0] \
                            and grid.state[y, x] == CellState.UNBURNT and grid.burnable[y, x]:
                        dd = max(abs(x - u.x), abs(y - u.y))
                        if dd < bd:
                            best, bd = (x, y), dd
            if best is not None:
                acts.append(Action(u.id, kind, best, reason="next to nearest fire"))
        return acts


@dataclass
class OptimisedPolicy:
    name: str = "optimised"
    seed: int = 0
    replan_every: int = 3        # K steps between look-ahead ensembles
    horizon: int = 18            # look-ahead steps (3 h)
    members: int = 6             # ensemble size
    min_p: float = 0.3           # min arrival probability for a candidate cell
    slack_steps: float = 1.0     # unit must arrive this many steps before the fire
    w_priority: float = 6.0
    attack_weight: float = 1.0   # scale of direct-attack priority (spread potential of a burning cell)
    stickiness: float = 1.5      # cost bonus for keeping the previous target (avoids thrashing)
    lines: bool = True           # build lines ahead when the fire exceeds attack capacity
    fresh_weight: float = 0.0    # extra attack priority for cells with many burn steps left
    ring: bool = True            # plan a closed containment ring on a feasible isochrone
    ring_margin: float = 1.0     # required build-capacity / ring-length ratio
    ring_p: float = 0.5          # ensemble agreement needed to put a cell inside the ring
    wind_dir_change: float = 30.0
    wind_speed_change: float = 3.0
    params: dict | None = None
    busy: set = field(default_factory=set)
    _arrival: np.ndarray | None = None
    _p_arrive: np.ndarray | None = None
    _planned_at: int = -10**9
    _wind: tuple[float, float] | None = None
    replans: list = field(default_factory=list)
    _last: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- look-ahead
    def _lookahead(self, t: int, grid: GridState, weather: Weather) -> None:
        _, run, _ = get_sim()
        n = self.members
        hit = np.zeros(grid.shape, np.float32)
        first = np.full((n,) + grid.shape, np.inf, np.float32)
        for m in range(n):
            # perturb wind a little per member (forecast uncertainty)
            r = np.random.default_rng(self.seed * 100_003 + t * 101 + m)
            wm = weather.with_overrides(
                wind_dir_deg=float((weather.wind_dir_deg + r.normal(0, 10)) % 360),
                wind_speed_ms=float(max(0.0, weather.wind_speed_ms * r.uniform(0.85, 1.15))))
            states = run(grid.copy(), [wm] * self.horizon, self.horizon,
                         seed=self.seed * 7919 + t * 31 + m, params=self.params)
            for k, s in enumerate(states):
                newly = (s == CellState.BURNING) & ~np.isfinite(first[m])
                first[m][newly] = k
        hit = np.isfinite(first).mean(0)
        arr = np.where(np.isfinite(first), first, np.nan)
        cnt = np.isfinite(arr).sum(0)
        mean_arr = np.where(cnt > 0, np.nansum(np.nan_to_num(arr, nan=0.0), 0) / np.maximum(cnt, 1), np.inf)
        self._arrival = np.where(hit > 0, mean_arr, np.inf).astype(np.float32)
        self._p_arrive = hit.astype(np.float32)
        self._planned_at = t
        self._wind = (weather.wind_dir_deg, weather.wind_speed_ms)
        self.replans.append({"t": t, "cells_at_risk": int((hit >= self.min_p).sum()),
                             "wind": [round(weather.wind_dir_deg), round(weather.wind_speed_ms, 1)]})

    def _wind_changed(self, w: Weather) -> bool:
        if self._wind is None:
            return True
        dd = abs((w.wind_dir_deg - self._wind[0] + 180) % 360 - 180)
        return dd > self.wind_dir_change or abs(w.wind_speed_ms - self._wind[1]) > self.wind_speed_change

    # ---------------------------------------------------------------- ring
    def _ring(self, grid: GridState, arrival: np.ndarray, units: list[Unit],
              unit_types: dict[str, UnitType]) -> tuple[np.ndarray, float] | None:
        """Smallest isochrone T whose outer boundary (burnable, unburnt cells) the line-building
        units can finish before the fire gets there. Non-burnable cells and existing firebreaks are
        free barriers. Returns (ring mask, T) or None if no isochrone is feasible."""
        builders = [u for u in units if ActionKind.FIREBREAK in unit_types[u.type].actions]
        if not builders:
            return None
        cur = np.isin(grid.state, [CellState.BURNING, CellState.BURNT])
        fy, fx = np.argwhere(grid.state == CellState.BURNING).mean(0)
        open_ = (grid.state == CellState.UNBURNT) & grid.burnable
        finite = np.isfinite(arrival) & (self._p_arrive >= self.ring_p)
        levels = sorted({float(v) for v in np.unique(arrival[finite]) if v >= 2})
        for T in levels:
            region = cur | (finite & (arrival <= T))
            grown = region.copy()
            grown[1:, :] |= region[:-1, :]; grown[:-1, :] |= region[1:, :]
            grown[:, 1:] |= region[:, :-1]; grown[:, :-1] |= region[:, 1:]
            grown[1:, 1:] |= region[:-1, :-1]; grown[:-1, :-1] |= region[1:, 1:]
            grown[1:, :-1] |= region[:-1, 1:]; grown[:-1, 1:] |= region[1:, :-1]
            ring = grown & ~region & open_
            L = int(ring.sum())
            if L == 0:
                continue
            cap = 0.0
            for u in builders:
                ut = unit_types[u.type]
                travel = max(abs(u.x - fx), abs(u.y - fy)) / max(ut.speed_cells_per_step, 1e-6)
                steps = max(0.0, T - travel)
                cap += min(u.capacity_left, steps / (1 + ut.cooldown_steps))
            if cap >= self.ring_margin * L:
                return ring, T
        return None

    # ---------------------------------------------------------------- plan
    def plan(self, t: int, grid: GridState, weather: Weather, units: list[Unit],
             unit_types: dict[str, UnitType]) -> list[Action]:
        fire = _burning_xy(grid)
        if not len(fire):
            return []
        if t - self._planned_at >= self.replan_every or self._wind_changed(weather):
            self._lookahead(t, grid, weather)
        free = [u for u in units if u.id not in self.busy and u.capacity_left > 0]
        if not free:
            return []
        elapsed = t - self._planned_at
        arrival = self._arrival - elapsed
        p = self._p_arrive
        unburnt = (grid.state == CellState.UNBURNT) & grid.burnable
        value = np.clip(0.3 + 0.7 * grid.value * (0.5 + grid.ignition_prob), 0, 2)

        cand_xy, cand_pri, cand_arr, cand_burning = [], [], [], []
        line = unburnt & (p >= self.min_p) & (arrival >= 1)
        ring = self._ring(grid, arrival, units, unit_types) if self.ring else None
        self._ring_T = None if ring is None else ring[1]
        if ring is not None:
            # every ring cell is a line candidate; earlier arrival = higher priority
            line = ring[0]
        ys, xs = np.nonzero(line)
        if len(xs):
            # priority: likely to burn, soon-ish, valuable; prefer the leading edge (arrival small)
            pri = p[ys, xs] * value[ys, xs] / (1 + 0.15 * arrival[ys, xs])
            if ring is not None:
                pri = 1.0 + value[ys, xs] / (1 + 0.15 * np.clip(arrival[ys, xs], 0, 1e3))
            order = np.argsort(-pri)[: 6 * len(free) + 20]
            for i in order:
                cand_xy.append((int(xs[i]), int(ys[i]))); cand_pri.append(float(pri[i]))
                cand_arr.append(float(arrival[ys[i], xs[i]])); cand_burning.append(False)
        # direct-attack candidates: burning cells ranked by spread potential = summed arrival
        # probability of their unburnt neighbours (the head of the fire scores highest)
        pot = np.zeros(grid.shape, np.float32)
        pu = np.where(unburnt, p * value, 0).astype(np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx or dy:
                    pot += np.roll(np.roll(pu, -dy, 0), -dx, 1)
        fpot = pot[fire[:, 1], fire[:, 0]]
        if self.fresh_weight:
            left = grid.burn_steps_left[fire[:, 1], fire[:, 0]].astype(np.float32)
            fpot = fpot * (1 + self.fresh_weight * left / max(float(left.max()), 1.0))
        for i in np.argsort(-fpot)[: 3 * len(free) + 5]:
            x, y = fire[i]
            cand_xy.append((int(x), int(y))); cand_pri.append(float(self.attack_weight * fpot[i] / 3.0))
            cand_arr.append(np.inf); cand_burning.append(True)
        if not cand_xy:
            return []

        attack_cap = sum(u.capacity_left for u in units
                         if ActionKind.DIRECT_ATTACK in unit_types[u.type].actions)
        big_fire = (self.lines and len(fire) > attack_cap) or ring is not None  # cannot be put out directly: build lines ahead too
        cand = np.array(cand_xy)
        big = 1e6
        cost = np.full((len(free), len(cand)), big)
        kinds: dict[tuple[int, int], ActionKind] = {}
        for i, u in enumerate(free):
            ut = unit_types[u.type]
            d = np.maximum(abs(cand[:, 0] - u.x), abs(cand[:, 1] - u.y))
            travel = np.maximum(d - ut.reach_cells, 0) / max(ut.speed_cells_per_step, 1e-6)
            ready = np.maximum(travel, u.cooldown_left)
            for j in range(len(cand)):
                k = _work_kind(ut, cand_burning[j])
                if k is None or (cand_burning[j] and k != ActionKind.DIRECT_ATTACK):
                    continue
                if not cand_burning[j] and not big_fire and ActionKind.DIRECT_ATTACK in ut.actions:
                    continue  # attackers attack while the fire is still attackable
                if not cand_burning[j] and ready[j] + self.slack_steps > cand_arr[j]:
                    continue  # would arrive after the fire: useless
                cost[i, j] = ready[j] - self.w_priority * cand_pri[j]
                if self._last.get(u.id) == cand_xy[j]:
                    cost[i, j] -= self.stickiness
                kinds[(i, j)] = k
        rows, cols = linear_sum_assignment(cost)
        acts = []
        assigned = {int(i) for i, j in zip(rows, cols) if cost[i, j] < big / 2}
        for i, j in zip(rows, cols):
            if cost[i, j] >= big / 2:
                continue
            u = free[i]
            self._last[u.id] = cand_xy[j]
            acts.append(Action(u.id, kinds[(i, j)], cand_xy[j], priority=cand_pri[j],
                               reason=(f"p_burn={self._p_arrive[cand_xy[j][1], cand_xy[j][0]]:.2f}, "
                                       f"fire ETA {cand_arr[j] * 10:.0f} min, cost {cost[i, j]:.1f}")
                               if not cand_burning[j] else f"direct attack, spread potential {cand_pri[j]:.2f}"))
        # no feasible containment task: fall back to the greedy rule instead of idling
        rest = [u for i, u in enumerate(free) if i not in assigned]
        if rest:
            g = GreedyPolicy()
            acts += [a.__class__(a.unit_id, a.kind, a.target, a.path, 0.0, "fallback: nearest fire")
                     for a in g.plan(t, grid, weather, rest, unit_types)]
        return acts
