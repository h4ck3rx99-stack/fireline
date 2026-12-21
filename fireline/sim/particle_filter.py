"""THE BLACKOUT — particle filter for hidden fire state reconstruction and forecast.

Implements ``fireline.blackout.contract.ParticleFilterAPI``.

Spatial convention
------------------
Arrays are indexed ``[y, x]``; ``x`` increases east (east_m = x * 100) and
``y`` increases north (north_m = y * 100).  This orientation matches the CAL01
truth drift: wind FROM ~190 deg (blowing toward ~10 deg, i.e. north-northeast)
moves the affected centroid toward increasing y, and a west wind (FROM 270)
pushes a target cell east.  Meteorological ``from_deg`` is converted to the
blowing-TO vector ``(-sin(from), -cos(from))`` in (east, north) components.

Model summary
-------------
* P particles, each a 64x64 state grid + burn_age.  All start with the
  ignition cell BURNING at step 0.
* Per particle static diversity: wind-direction offset, lognormal kernel
  multiplier, and a random burn duration (lognormal around ``burn_mean_steps``).
* Spread t -> t+1: for each burning source and each of its 8 neighbours, the
  target ignition probability is ``kernel.p_ignite(...)`` with the historical
  feature definitions.  Multiple burning neighbours combine as
  ``p_any = 1 - prod(1 - p_k)`` with one uniform draw per cell/particle/step.
* Assimilation: thermal packets (already filtered by ``available()``) are
  grouped by ``event_step`` and applied at that step against the particle state
  at the packet cell, using ``sensor.loglik(packets, now_step=cutoff)``.
  Tepered log-likelihoods are accumulated, normalised, and followed by
  systematic resampling when ESS < P/2 and parameter rejuvenation when ESS
  collapses.
"""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from fireline.blackout.contract import (
    BURNING,
    BURNT,
    CELL_M,
    N,
    TARGETS,
    UNBURNT,
    Posterior,
    Terrain,
    WindField,
)
from fireline.contracts import CellState, GridState, Weather

# (dy, dx) with y increasing north and x increasing east.
NEIGHBOURS: tuple[tuple[int, int], ...] = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


def _normalise_log(logw: np.ndarray) -> np.ndarray:
    """Stable softmax of un-normalised log weights."""
    m = float(np.max(logw))
    if not np.isfinite(m):
        return np.full(logw.shape, 1.0 / logw.size, dtype=np.float64)
    e = np.exp(logw - m)
    s = float(e.sum())
    if not np.isfinite(s) or s <= 0.0:
        return np.full(logw.shape, 1.0 / logw.size, dtype=np.float64)
    return e / s


def _systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Deterministic-given-rng systematic resampling indices."""
    p = int(weights.shape[0])
    positions = (rng.random() + np.arange(p, dtype=np.float64)) / p
    cum = np.cumsum(weights, dtype=np.float64)
    if cum.size:
        cum[-1] = 1.0
    idx = np.searchsorted(cum, positions, side="left")
    return np.clip(idx, 0, p - 1).astype(np.int64)


class ParticleFilter:
    """Particle filter implementing ``ParticleFilterAPI`` plus optional extras."""

    def __init__(
        self,
        terrain: Terrain,
        kernel,
        sensor,
        ignition_xy: tuple[int, int],
        n_particles: int = 300,
        seed: int = 0,
        *,
        wind_fn: Callable[[int], WindField] | None = None,
        burn_mean_steps: float = 8.0,
        burn_cv: float = 0.25,
        wind_jitter_deg: float = 12.0,
        kernel_log_sigma: float = 0.25,
        loglik_temper: float = 0.5,
        max_step_loglik: float = 25.0,
        resample_ess_frac: float = 0.5,
        rejuvenate_ess_frac: float = 0.05,
        rejuvenate_scale: float = 0.25,
        forecast_dir_jitter_deg: float | None = None,
        stale_after_steps: int | None = None,
        stale_dir_sigma_deg: float = 0.0,
        stale_speed_sigma: float = 0.0,
        shift_prob: float = 0.0,
    ) -> None:
        n = int(N)
        self.n_particles = int(n_particles)
        if self.n_particles < 1:
            raise ValueError("n_particles must be >= 1")
        self.seed = int(seed)
        self.kernel = kernel
        self.sensor = sensor
        self.wind_fn = wind_fn

        ix, iy = int(ignition_xy[0]), int(ignition_xy[1])
        if not (0 <= ix < n and 0 <= iy < n):
            raise ValueError(f"ignition_xy {(ix, iy)} outside {n}x{n} grid")
        self.ignition_xy = (ix, iy)

        self.elevation = np.asarray(terrain.elevation_m, dtype=np.float32)
        self.fuel_density = np.asarray(terrain.fuel_density, dtype=np.float32)
        self.fuel_moisture = np.asarray(terrain.fuel_moisture, dtype=np.float32)
        self.burnable = np.asarray(terrain.burnable, dtype=bool)
        for name, arr in (
            ("elevation_m", self.elevation),
            ("fuel_density", self.fuel_density),
            ("fuel_moisture", self.fuel_moisture),
            ("burnable", self.burnable),
        ):
            if arr.shape != (n, n):
                raise ValueError(f"terrain.{name} has shape {arr.shape}, expected {(n, n)}")

        self.burn_mean_steps = float(burn_mean_steps)
        self.burn_cv = float(burn_cv)
        self.wind_jitter_deg = float(wind_jitter_deg)
        self.kernel_log_sigma = float(kernel_log_sigma)
        self.loglik_temper = float(loglik_temper)
        self.max_step_loglik = float(max_step_loglik)
        self.resample_ess_frac = float(resample_ess_frac)
        self.rejuvenate_ess_frac = float(rejuvenate_ess_frac)
        self.rejuvenate_scale = float(rejuvenate_scale)
        self.forecast_dir_jitter_deg = (
            float(wind_jitter_deg) if forecast_dir_jitter_deg is None
            else float(forecast_dir_jitter_deg)
        )
        # Staleness-widened per-particle wind (OFF by default).
        self.stale_after_steps = None if stale_after_steps is None else int(stale_after_steps)
        self.stale_dir_sigma_deg = max(0.0, float(stale_dir_sigma_deg))
        self.stale_speed_sigma = max(0.0, float(stale_speed_sigma))
        self.shift_prob = float(np.clip(float(shift_prob), 0.0, 1.0))
        self._stale_on = self.stale_after_steps is not None

        # Flat terrain arrays and per-neighbour geometry precomputed once.
        self._n = n
        self._n2 = n * n
        self._fuel_flat = self.fuel_density.reshape(-1)
        self._moist_flat = self.fuel_moisture.reshape(-1)
        self._burnable_flat = self.burnable.reshape(-1)
        elev = self.elevation.astype(np.float64)
        self._neigh: list[tuple[int, int, int, np.ndarray, np.ndarray, float, float, float]] = []
        for dy, dx in NEIGHBOURS:
            dist = float(CELL_M * np.hypot(dy, dx))
            valid = np.zeros((n, n), dtype=bool)
            slope = np.zeros((n, n), dtype=np.float32)
            if dy >= 0:
                sy, ty = slice(0, n - dy), slice(dy, n)
            else:
                sy, ty = slice(-dy, n), slice(0, n + dy)
            if dx >= 0:
                sx, tx = slice(0, n - dx), slice(dx, n)
            else:
                sx, tx = slice(-dx, n), slice(0, n + dx)
            valid[sy, sx] = True
            dz = elev[ty, tx] - elev[sy, sx]
            slope[sy, sx] = np.degrees(np.arctan(dz / dist)).astype(np.float32)
            self._neigh.append((
                dy, dx, dy * n + dx,
                valid.reshape(-1).copy(),
                slope.reshape(-1),
                (dx * CELL_M) / dist,
                (dy * CELL_M) / dist,
                dist,
            ))

    # ------------------------------------------------------------------ wind
    def _fallback_wind(
        self, weather_available: pd.DataFrame | None, step: int, cutoff: int
    ) -> WindField:
        """Constant domain-mean wind from the latest usable weather packet.

        Used only if no ``wind_fn`` was supplied.  The lead normally wires
        ``fireline.data.blackout.wind_field`` through ``wind_fn``.
        """
        speed_mean = 0.0
        from_mean = 270.0
        if (
            weather_available is not None
            and len(weather_available) > 0
            and {"event_step", "available_step", "wind_speed_ms", "wind_from_deg"}.issubset(
                weather_available.columns
            )
        ):
            df = weather_available
            mask = (df["available_step"] <= cutoff) & (df["event_step"] <= step)
            sub = df.loc[mask, ["event_step", "station_id", "wind_speed_ms", "wind_from_deg"]]
            sp = pd.to_numeric(sub["wind_speed_ms"], errors="coerce")
            fr = pd.to_numeric(sub["wind_from_deg"], errors="coerce")
            ok = np.isfinite(sp) & np.isfinite(fr) & (sp >= 0) & (fr >= 0) & (fr < 360)
            sub = sub.loc[ok].copy()
            if len(sub) > 0:
                sub["wind_speed_ms"] = sp.loc[ok].to_numpy()
                sub["wind_from_deg"] = fr.loc[ok].to_numpy()
                # Latest event_step per station.
                sub = sub.sort_values("event_step").groupby("station_id", as_index=False).tail(1)
                speed_mean = float(sub["wind_speed_ms"].mean())
                ang = np.radians(sub["wind_from_deg"].to_numpy(dtype=np.float64))
                from_mean = float(np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360.0)
        n = int(N)
        return WindField(
            speed_ms=np.full((n, n), speed_mean, dtype=np.float32),
            from_deg=np.full((n, n), from_mean, dtype=np.float32),
        )

    def _get_wind(self, step: int, weather_available: pd.DataFrame | None, cutoff: int) -> WindField:
        if self.wind_fn is not None:
            wf = self.wind_fn(int(step))
            speed = np.asarray(wf.speed_ms, dtype=np.float32)
            frm = np.asarray(wf.from_deg, dtype=np.float32)
        else:
            wf = self._fallback_wind(weather_available, int(step), int(cutoff))
            speed = np.asarray(wf.speed_ms, dtype=np.float32)
            frm = np.asarray(wf.from_deg, dtype=np.float32)
        shape = (int(N), int(N))
        if speed.shape != shape:
            speed = np.broadcast_to(speed, shape).astype(np.float32)
        if frm.shape != shape:
            frm = np.broadcast_to(frm, shape).astype(np.float32)
        speed = np.nan_to_num(speed, nan=0.0, posinf=0.0, neginf=0.0)
        speed = np.clip(speed, 0.0, None).astype(np.float32)
        frm = np.nan_to_num(frm, nan=0.0, posinf=0.0, neginf=0.0)
        return WindField(speed_ms=speed, from_deg=frm)

    # ------------------------------------------------------------ staleness
    @staticmethod
    def _staleness_per_step(weather_available: pd.DataFrame | None, cutoff: int) -> list[int]:
        """Staleness at wind steps 0..cutoff.

        At step ``s`` staleness is ``s - max(event_step <= s)`` among the weather
        rows already available by ``cutoff`` (hard rule: ``available_step <= cutoff``).
        If no eligible weather row exists, the latest known event is treated as step 0.
        """
        cutoff = int(cutoff)
        events = np.empty(0, dtype=np.int64)
        if (
            weather_available is not None
            and len(weather_available) > 0
            and "event_step" in weather_available.columns
        ):
            ev = pd.to_numeric(weather_available["event_step"], errors="coerce").to_numpy(
                dtype=np.float64
            )
            ok = np.isfinite(ev) & (ev >= 0.0) & (ev <= cutoff)
            if "available_step" in weather_available.columns:
                av = pd.to_numeric(
                    weather_available["available_step"], errors="coerce"
                ).to_numpy(dtype=np.float64)
                ok &= np.isfinite(av) & (av <= cutoff)
            if ok.any():
                events = np.unique(np.rint(ev[ok]).astype(np.int64))
        out: list[int] = []
        latest = 0
        j = 0
        for s in range(cutoff + 1):
            while j < events.size and events[j] <= s:
                latest = int(events[j])
                j += 1
            out.append(max(0, int(s) - latest))
        return out

    def _redraw_stale_wind(
        self, rng: np.random.Generator, p_count: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fresh persistent per-particle wind deviation for one stale episode."""
        offset = rng.normal(0.0, self.stale_dir_sigma_deg, size=p_count).astype(np.float64)
        shift = rng.random(p_count) < self.shift_prob
        if shift.any():
            rotation = rng.uniform(-180.0, 180.0, size=p_count)
            offset = np.where(shift, offset + rotation, offset)
        speed_mult = rng.lognormal(0.0, self.stale_speed_sigma, size=p_count).astype(np.float64)
        speed_mult = np.where(np.isfinite(speed_mult) & (speed_mult > 0.0), speed_mult, 1.0)
        return offset, speed_mult, shift

    # ------------------------------------------------------------ transition
    def _transition(
        self,
        states: np.ndarray,
        burn_age: np.ndarray,
        burn_duration: np.ndarray,
        wind: WindField,
        wind_offset_deg: np.ndarray,
        kernel_mult: np.ndarray,
        rng: np.random.Generator,
        wind_speed_mult: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """One 10-minute spread step for every particle."""
        n = self._n
        n2 = self._n2
        p_count = states.shape[0]
        from_rad = np.radians(wind.from_deg.astype(np.float64))
        speed = wind.speed_ms.astype(np.float64)
        # Blowing-TO vector in (east, north) components, flattened.
        base_east = (-speed * np.sin(from_rad)).reshape(-1)
        base_north = (-speed * np.cos(from_rad)).reshape(-1)
        if wind_speed_mult is not None:
            speed_mult_p = np.asarray(wind_speed_mult, dtype=np.float64).reshape(-1)

        off_rad = np.radians(wind_offset_deg.astype(np.float64))
        cos_off = np.cos(off_rad)
        sin_off = np.sin(off_rad)

        states_flat = states.reshape(-1)
        # All currently burning (particle, cell) entries, in one pass.
        all_burn = np.flatnonzero(states_flat == BURNING)
        log_surv: np.ndarray | None = None

        if all_burn.size:
            p_burn = all_burn // n2
            cell_burn = all_burn - p_burn * n2
            fuel_flat = self._fuel_flat
            moist_flat = self._moist_flat
            burnable_flat = self._burnable_flat
            for (dy, dx, offset, valid_flat, slope_flat, ux, uy, dist) in self._neigh:
                inb = valid_flat[cell_burn]
                if not inb.any():
                    continue
                tgt_cell = cell_burn + offset
                tgt_safe = np.where(inb, tgt_cell, 0)
                global_t = p_burn * n2 + tgt_safe
                mask = (
                    inb
                    & (states_flat[global_t] == UNBURNT)
                    & burnable_flat[tgt_safe]
                )
                if not mask.any():
                    continue
                p_idx = p_burn[mask]
                src_cell = cell_burn[mask]
                tgt_cell = tgt_safe[mask]

                wind_off_c = cos_off[p_idx]
                wind_off_s = sin_off[p_idx]
                east_t = base_east[tgt_cell]
                north_t = base_north[tgt_cell]
                if wind_speed_mult is not None:
                    sm = speed_mult_p[p_idx]
                    east_t = east_t * sm
                    north_t = north_t * sm
                # Rotate blowing-TO vector clockwise by per-particle jitter.
                w_east = east_t * wind_off_c + north_t * wind_off_s
                w_north = north_t * wind_off_c - east_t * wind_off_s
                wind_toward = w_east * ux + w_north * uy

                p_ign = np.asarray(
                    self.kernel.p_ignite(
                        fuel_flat[tgt_cell],
                        moist_flat[tgt_cell],
                        slope_flat[src_cell],
                        wind_toward,
                        np.full(wind_toward.shape, dist, dtype=np.float64),
                    ),
                    dtype=np.float64,
                ).reshape(-1)
                p_ign = np.nan_to_num(p_ign, nan=0.0, posinf=1.0, neginf=0.0)
                p_ign = np.clip(p_ign, 0.0, 1.0) * kernel_mult[p_idx]
                p_ign = np.clip(p_ign, 0.0, 1.0 - 1e-6)

                if log_surv is None:
                    log_surv = np.zeros(p_count * n2, dtype=np.float32)
                # Unique (particle, target) pairs per neighbour -> direct += is safe.
                log_surv[global_t[mask]] += np.log1p(-p_ign).astype(np.float32)

        old_state = states
        next_age = burn_age + (old_state != UNBURNT).astype(np.int16)
        next_states = old_state.copy()

        if all_burn.size:
            next_age_flat = next_age.reshape(-1)
            # Burning cells whose age reaches the per-particle duration expire.
            expired = all_burn[
                next_age_flat[all_burn].astype(np.int32)
                >= burn_duration[p_burn].astype(np.int32)
            ]
            if expired.size:
                next_states.reshape(-1)[expired] = BURNT

        if log_surv is not None:
            nz = np.flatnonzero(log_surv != 0.0)
            if nz.size:
                p_any = np.clip(-np.expm1(log_surv[nz].astype(np.float64)), 0.0, 1.0)
                ignited = nz[rng.random(nz.size) < p_any]
                if ignited.size:
                    next_states_flat = next_states.reshape(-1)
                    next_states_flat[ignited] = BURNING
                    next_age.reshape(-1)[ignited] = 0

        return next_states.astype(np.uint8), next_age.astype(np.int16)

    # ------------------------------------------------------------------- run
    @staticmethod
    def _assert_available(df: pd.DataFrame | None, cutoff: int, label: str) -> None:
        if df is None or len(df) == 0:
            return
        assert "available_step" in df.columns, f"{label} packets missing available_step column"
        av = pd.to_numeric(df["available_step"], errors="coerce")
        if av.isna().any():
            raise AssertionError(f"{label} packets contain invalid available_step")
        max_av = int(av.max())
        assert max_av <= cutoff, (
            f"{label} packet with available_step={max_av} exceeds cutoff={cutoff}"
        )

    def run(
        self,
        thermal_available: pd.DataFrame,
        weather_available: pd.DataFrame,
        cutoff: int,
    ) -> Posterior:
        cutoff = int(cutoff)
        self._assert_available(thermal_available, cutoff, "thermal")
        self._assert_available(weather_available, cutoff, "weather")
        staleness_per_step = self._staleness_per_step(weather_available, cutoff)

        rng = np.random.default_rng(self.seed)
        n = int(N)
        p_count = self.n_particles

        states = np.zeros((p_count, n, n), dtype=np.uint8)
        ages = np.full((p_count, n, n), -1, dtype=np.int16)
        ix, iy = self.ignition_xy
        states[:, iy, ix] = BURNING
        ages[:, iy, ix] = 0

        # Per-particle static diversity.
        if self.burn_cv > 0 and self.burn_mean_steps > 0:
            sigma2 = float(np.log1p(self.burn_cv ** 2))
            mu = float(np.log(max(self.burn_mean_steps, 1e-6)) - 0.5 * sigma2)
            draws = rng.lognormal(mu, np.sqrt(sigma2), size=p_count)
            burn_duration = np.maximum(1, np.rint(draws)).astype(np.int32)
        else:
            burn_duration = np.full(
                p_count, max(1, int(round(self.burn_mean_steps))), dtype=np.int32
            )
        wind_offset_deg = rng.normal(0.0, self.wind_jitter_deg, size=p_count).astype(np.float64)
        log_mult = rng.normal(0.0, self.kernel_log_sigma, size=p_count).astype(np.float64)
        kernel_mult = np.exp(log_mult)
        wind_speed_mult = np.ones(p_count, dtype=np.float64)
        shift_hyp = np.zeros(p_count, dtype=bool)

        # Packets (already filtered by available(); assert above enforces the rule).
        if thermal_available is not None and len(thermal_available) > 0:
            packets = thermal_available.reset_index(drop=True)
            n_pack = len(packets)
            px = pd.to_numeric(packets["x"], errors="coerce").to_numpy(dtype=np.float64)
            py = pd.to_numeric(packets["y"], errors="coerce").to_numpy(dtype=np.float64)
            ev = pd.to_numeric(packets["event_step"], errors="coerce").to_numpy(dtype=np.float64)
            ll = np.asarray(self.sensor.loglik(packets, now_step=cutoff), dtype=np.float64)
            if ll.shape != (n_pack, 3):
                raise ValueError(f"sensor.loglik returned shape {ll.shape}, expected {(n_pack, 3)}")
            ll = np.nan_to_num(ll, nan=0.0, posinf=0.0, neginf=-1e6)
            valid = (
                np.isfinite(px) & np.isfinite(py) & np.isfinite(ev)
                & (px >= 0) & (px < n) & (py >= 0) & (py < n)
                & (ev >= 0) & (ev <= cutoff)
            )
            px_i = np.where(valid, px, 0).astype(np.int64)
            py_i = np.where(valid, py, 0).astype(np.int64)
            ev_i = np.where(valid, ev, -1).astype(np.int64)
            step_to_idx: dict[int, list[int]] = {}
            for j in np.nonzero(valid)[0]:
                step_to_idx.setdefault(int(ev_i[j]), []).append(int(j))
        else:
            n_pack = 0
            px_i = py_i = ev_i = np.empty(0, dtype=np.int64)
            ll = np.empty((0, 3), dtype=np.float64)
            step_to_idx = {}

        logw = np.zeros(p_count, dtype=np.float64)
        ess_per_step: list[float] = []
        resamples = 0
        rejuvenations = 0
        weights = np.full(p_count, 1.0 / p_count, dtype=np.float64)
        stale_episode = False

        for t in range(cutoff + 1):
            if t > 0:
                wind_step = t - 1
                if self._stale_on:
                    is_stale = staleness_per_step[wind_step] > self.stale_after_steps
                    if is_stale and not stale_episode:
                        wind_offset_deg, wind_speed_mult, shift_hyp = self._redraw_stale_wind(
                            rng, p_count
                        )
                    stale_episode = is_stale
                wind = self._get_wind(wind_step, weather_available, cutoff)
                if self._stale_on:
                    states, ages = self._transition(
                        states, ages, burn_duration, wind,
                        wind_offset_deg, kernel_mult, rng,
                        wind_speed_mult=wind_speed_mult,
                    )
                else:
                    states, ages = self._transition(
                        states, ages, burn_duration, wind,
                        wind_offset_deg, kernel_mult, rng,
                    )

            idxs = step_to_idx.get(t)
            if idxs:
                delta = np.zeros(p_count, dtype=np.float64)
                for j in idxs:
                    # state per particle at the packet cell at its event_step
                    st = states[:, py_i[j], px_i[j]]
                    delta += ll[j, st]
                delta *= self.loglik_temper
                delta = np.clip(delta, -self.max_step_loglik, self.max_step_loglik)
                logw += delta

            weights = _normalise_log(logw)
            ess = float(1.0 / np.sum(weights * weights))
            ess_per_step.append(ess)

            if ess < p_count * self.resample_ess_frac:
                idx = _systematic_resample(weights, rng)
                states = states[idx]
                ages = ages[idx]
                burn_duration = burn_duration[idx]
                wind_offset_deg = wind_offset_deg[idx]
                log_mult = log_mult[idx]
                kernel_mult = kernel_mult[idx]
                wind_speed_mult = wind_speed_mult[idx]
                shift_hyp = shift_hyp[idx]
                logw[:] = 0.0
                weights = np.full(p_count, 1.0 / p_count, dtype=np.float64)
                resamples += 1
                if ess < p_count * self.rejuvenate_ess_frac:
                    scale = self.rejuvenate_scale
                    dir_sigma = self.wind_jitter_deg
                    if self._stale_on:
                        dir_sigma = max(dir_sigma, self.stale_dir_sigma_deg)
                    wind_offset_deg = wind_offset_deg + rng.normal(
                        0.0, dir_sigma * scale, size=p_count
                    )
                    log_mult = np.clip(
                        log_mult + rng.normal(0.0, self.kernel_log_sigma * scale, size=p_count),
                        -4.0, 4.0,
                    )
                    kernel_mult = np.exp(log_mult)
                    if self._stale_on and self.stale_speed_sigma > 0.0:
                        wind_speed_mult = wind_speed_mult * np.exp(
                            rng.normal(
                                0.0, self.stale_speed_sigma * scale, size=p_count
                            )
                        )
                    rejuvenations += 1

        if self._stale_on:
            is_stale = staleness_per_step[cutoff] > self.stale_after_steps
            if is_stale and not stale_episode:
                wind_offset_deg, wind_speed_mult, shift_hyp = self._redraw_stale_wind(
                    rng, p_count
                )
            stale_episode = is_stale

        final_weights = _normalise_log(logw)
        last_wind = self._get_wind(cutoff, weather_available, cutoff)
        shift_share = float(np.mean(shift_hyp.astype(np.float64))) if p_count else 0.0
        shift_share_weighted = float(np.sum(final_weights * shift_hyp.astype(np.float64)))
        mean_abs_offset = float(np.sum(final_weights * np.abs(wind_offset_deg)))

        diagnostics: dict[str, Any] = {
            "ess": ess_per_step,
            "ess_per_step": ess_per_step,
            "resamples": resamples,
            "resample_count": resamples,
            "rejuvenations": rejuvenations,
            "n_packets": n_pack,
            "cutoff": cutoff,
            "n_particles": p_count,
            "burn_duration": burn_duration.copy(),
            "burn_duration_mean": float(np.mean(burn_duration)),
            "wind_offset_deg": wind_offset_deg.copy(),
            "wind_speed_mult": wind_speed_mult.copy(),
            "shift_hypothesis": shift_hyp.copy(),
            "kernel_multiplier": kernel_mult.copy(),
            "staleness_per_step": [int(v) for v in staleness_per_step],
            "stale_shift_share": shift_share,
            "stale_shift_share_weighted": shift_share_weighted,
            "mean_abs_wind_offset_deg": mean_abs_offset,
            "last_wind": {
                "speed_ms": last_wind.speed_ms.copy(),
                "from_deg": last_wind.from_deg.copy(),
            },
            "params": {
                "burn_mean_steps": self.burn_mean_steps,
                "burn_cv": self.burn_cv,
                "wind_jitter_deg": self.wind_jitter_deg,
                "kernel_log_sigma": self.kernel_log_sigma,
                "loglik_temper": self.loglik_temper,
                "max_step_loglik": self.max_step_loglik,
                "resample_ess_frac": self.resample_ess_frac,
                "rejuvenate_ess_frac": self.rejuvenate_ess_frac,
                "stale_after_steps": self.stale_after_steps,
                "stale_dir_sigma_deg": self.stale_dir_sigma_deg,
                "stale_speed_sigma": self.stale_speed_sigma,
                "shift_prob": self.shift_prob,
            },
        }
        return Posterior(
            cutoff=cutoff,
            states=states.astype(np.uint8),
            burn_age=ages.astype(np.int16),
            weights=final_weights.astype(np.float64),
            diagnostics=diagnostics,
        )

    # -------------------------------------------------------------- forecast
    def forecast(
        self,
        post: Posterior,
        weather_available: pd.DataFrame,
        horizons: tuple[int, ...] = (3, 6),
        seed: int = 0,
    ) -> dict[str, np.ndarray]:
        horizons = tuple(int(h) for h in horizons)
        if any(h < 0 for h in horizons):
            raise ValueError("horizons must be >= 0")
        rng = np.random.default_rng(int(seed))
        n = int(N)

        states0 = np.asarray(post.states, dtype=np.uint8)
        ages = np.asarray(post.burn_age, dtype=np.int16).copy()
        p_count = states0.shape[0]
        weights = np.asarray(post.weights, dtype=np.float64).reshape(-1)
        if weights.shape[0] != p_count:
            raise ValueError("posterior weights/state particle count mismatch")
        if not np.all(np.isfinite(weights)) or weights.sum() <= 0:
            weights = np.full(p_count, 1.0 / p_count, dtype=np.float64)
        else:
            weights = weights / weights.sum()

        diag = post.diagnostics or {}
        last = diag.get("last_wind")
        if last is not None:
            wind = WindField(
                speed_ms=np.asarray(last["speed_ms"], dtype=np.float32),
                from_deg=np.asarray(last["from_deg"], dtype=np.float32),
            )
        else:
            wf = self._get_wind(int(post.cutoff), weather_available, int(post.cutoff))
            wind = WindField(
                speed_ms=np.asarray(wf.speed_ms, dtype=np.float32),
                from_deg=np.asarray(wf.from_deg, dtype=np.float32),
            )

        burn_duration = diag.get("burn_duration")
        if burn_duration is None or len(burn_duration) != p_count:
            burn_duration = np.full(
                p_count, max(1, int(round(self.burn_mean_steps))), dtype=np.int32
            )
        burn_duration = np.asarray(burn_duration, dtype=np.int32).copy()
        base_offset = diag.get("wind_offset_deg")
        if base_offset is None or len(base_offset) != p_count:
            base_offset = np.zeros(p_count, dtype=np.float64)
        base_offset = np.asarray(base_offset, dtype=np.float64).copy()
        kernel_mult = diag.get("kernel_multiplier")
        if kernel_mult is None or len(kernel_mult) != p_count:
            kernel_mult = np.ones(p_count, dtype=np.float64)
        kernel_mult = np.asarray(kernel_mult, dtype=np.float64).copy()
        wind_speed_mult = diag.get("wind_speed_mult")
        if wind_speed_mult is None or len(wind_speed_mult) != p_count:
            wind_speed_mult = np.ones(p_count, dtype=np.float64)
        wind_speed_mult = np.asarray(wind_speed_mult, dtype=np.float64).copy()
        wind_speed_mult = np.where(
            np.isfinite(wind_speed_mult) & (wind_speed_mult > 0.0), wind_speed_mult, 1.0
        )

        affected0 = states0 != UNBURNT
        p_burning = np.tensordot(
            weights, (states0 == BURNING).astype(np.float64), axes=(0, 0)
        )
        p_affected = np.tensordot(weights, affected0.astype(np.float64), axes=(0, 0))

        result: dict[str, np.ndarray] = {}
        horizons_set = set(horizons)
        new_masks: dict[int, np.ndarray] = {}
        for h in horizons:
            if h == 0:
                new_masks[0] = np.zeros((n, n), dtype=np.float64)

        states = states0.copy()
        max_h = max(horizons) if horizons else 0
        for step in range(1, max_h + 1):
            # Hold the last wind field.  Feature off: add fresh per-particle direction
            # noise as before.  Feature on: keep each particle's persistent deviation.
            if self._stale_on:
                step_offset = base_offset
                states, ages = self._transition(
                    states, ages, burn_duration, wind,
                    step_offset, kernel_mult, rng,
                    wind_speed_mult=wind_speed_mult,
                )
            else:
                step_offset = base_offset + rng.normal(
                    0.0, self.forecast_dir_jitter_deg, size=p_count
                )
                states, ages = self._transition(
                    states, ages, burn_duration, wind,
                    step_offset, kernel_mult, rng,
                )
            if step in horizons_set:
                newly = (~affected0) & (states != UNBURNT)
                new_masks[step] = np.tensordot(weights, newly.astype(np.float64), axes=(0, 0))

        burnable_f = self.burnable.astype(np.float64)
        all_maps: dict[str, np.ndarray] = {
            "p_burning_now": np.clip(p_burning * burnable_f, 0.0, 1.0),
            "p_affected_now": np.clip(p_affected * burnable_f, 0.0, 1.0),
        }
        for h in horizons:
            all_maps[f"p_new_affected_{h}"] = np.clip(new_masks[h] * burnable_f, 0.0, 1.0)

        # Contract keys (default horizons (3, 6) == TARGETS).
        for name in TARGETS:
            result[name] = all_maps[name].astype(np.float32)
        for h in horizons:
            key = f"p_new_affected_{h}"
            if key not in result:
                result[key] = all_maps[key].astype(np.float32)
        return result


# ------------------------------------------------------------ GRID-LEVEL KERNEL
def _draw_burn_steps(
    rng: np.random.Generator, n: int, mean_steps: float, cv: float = 0.25
) -> np.ndarray:
    """Draw one positive integer burn duration around ``mean_steps`` (lognormal)."""
    n = int(n)
    if n <= 0:
        return np.empty(0, dtype=np.int16)
    mean = float(mean_steps)
    if mean <= 0.0 or cv <= 0.0:
        return np.full(n, max(1, int(round(mean))), dtype=np.int16)
    sigma2 = float(np.log1p(cv * cv))
    mu = float(np.log(mean) - 0.5 * sigma2)
    draws = rng.lognormal(mu, np.sqrt(sigma2), size=n)
    return np.maximum(1, np.rint(draws)).astype(np.int16)


def kernel_step(
    grid: GridState,
    weather: Weather,
    rng: np.random.Generator,
    kernel,
    *,
    burn_mean_steps: float = 6.0,
    kernel_mult: float = 1.0,
) -> GridState:
    """Advance one 10-minute step with the fitted Blackout kernel.

    Drop-in for ``fireline.sim.engine.step``: returns a new ``GridState`` and leaves
    ``grid`` untouched.  Uses the same features/conventions as :class:`ParticleFilter`
    (target fuel/moisture, signed source->target slope, wind component toward target from
    ``weather.wind_dir_deg`` (meteorological FROM), distance 100 m / 141.42 m).

    Semantics:
      * ``state`` 0 unburnt, 1 burning, 2 burnt, 3 suppressed/firebreak (never ignites
        or spreads).
      * ``burn_steps_left`` counts down; newly ignited cells get a lognormal duration
        around ``burn_mean_steps`` (same cv as the particle filter default, 0.25).
        Existing burning cells with ``burn_steps_left <= 0`` (e.g. set by a hook/test)
        also receive a fresh duration before spreading.
      * ``grid.wetness`` in [0, 1] multiplies ignition probability by
        ``(1 - wetness)`` (``wetness=1`` blocks ignition on that cell).
      * ``kernel_mult`` scales the kernel probability (default 1.0).
    """
    g = grid.copy()
    state = g.state
    burnable = np.asarray(g.burnable, dtype=bool)
    shape = state.shape
    n_y, n_x = shape

    # Burn clocks: fresh/externally lit burning cells without a clock get a duration.
    bsl = g.burn_steps_left
    if bsl is None:
        bsl = np.zeros(shape, dtype=np.int16)
        g.burn_steps_left = bsl
    burning = state == CellState.BURNING
    fresh = burning & (bsl <= 0)
    if fresh.any():
        bsl[fresh] = _draw_burn_steps(rng, int(fresh.sum()), burn_mean_steps)

    target = (state == CellState.UNBURNT) & burnable
    new = np.zeros(shape, dtype=bool)

    if burning.any() and target.any():
        by, bx = np.nonzero(burning)
        elev = np.asarray(g.elevation_m, dtype=np.float64)
        fuel = g.fuel_density
        moist = g.fuel_moisture
        wetness = g.wetness
        if wetness is None:
            wetness = np.zeros(shape, dtype=np.float32)
        wetness = np.clip(np.asarray(wetness, dtype=np.float32), 0.0, 1.0)

        speed = max(float(weather.wind_speed_ms), 0.0)
        from_rad = np.radians(float(weather.wind_dir_deg))
        # Blowing-TO vector in (east, north) components (same as ParticleFilter).
        base_east = -speed * np.sin(from_rad)
        base_north = -speed * np.cos(from_rad)
        kmult = float(kernel_mult)

        # Gather active burning-source -> unburnt-target pairs across all 8 neighbours.
        sy_all: list[np.ndarray] = []
        sx_all: list[np.ndarray] = []
        ty_all: list[np.ndarray] = []
        tx_all: list[np.ndarray] = []
        ux_all: list[np.ndarray] = []
        uy_all: list[np.ndarray] = []
        dist_all: list[np.ndarray] = []
        for dy, dx in NEIGHBOURS:
            ty = by + dy
            tx = bx + dx
            inb = (ty >= 0) & (ty < n_y) & (tx >= 0) & (tx < n_x)
            if not inb.any():
                continue
            sy0 = by[inb]
            sx0 = bx[inb]
            ty0 = ty[inb]
            tx0 = tx[inb]
            ok = target[ty0, tx0]
            if not ok.any():
                continue
            dist = float(CELL_M * np.hypot(dy, dx))
            n_ok = int(ok.sum())
            sy_all.append(sy0[ok])
            sx_all.append(sx0[ok])
            ty_all.append(ty0[ok])
            tx_all.append(tx0[ok])
            ux_all.append(np.full(n_ok, (dx * CELL_M) / dist, dtype=np.float64))
            uy_all.append(np.full(n_ok, (dy * CELL_M) / dist, dtype=np.float64))
            dist_all.append(np.full(n_ok, dist, dtype=np.float64))

        if sy_all:
            sy = np.concatenate(sy_all)
            sx = np.concatenate(sx_all)
            ty = np.concatenate(ty_all)
            tx = np.concatenate(tx_all)
            ux = np.concatenate(ux_all)
            uy = np.concatenate(uy_all)
            dist = np.concatenate(dist_all)

            dz = elev[ty, tx] - elev[sy, sx]
            slope = np.degrees(np.arctan(dz / dist))
            wind_toward = base_east * ux + base_north * uy
            p = np.asarray(
                kernel.p_ignite(
                    fuel[ty, tx], moist[ty, tx], slope, wind_toward, dist
                ),
                dtype=np.float64,
            ).reshape(-1)
            p = np.nan_to_num(p, nan=0.0, posinf=1.0, neginf=0.0)
            p = np.clip(p, 0.0, 1.0) * kmult * (1.0 - wetness[ty, tx].astype(np.float64))
            p = np.clip(p, 0.0, 1.0 - 1e-12)
            # Multiple burning neighbours combine as p_any = 1 - prod(1 - p_k).
            log_surv = np.bincount(
                ty * n_x + tx,
                weights=np.log1p(-p),
                minlength=n_y * n_x,
            )
            cand = np.flatnonzero(log_surv != 0.0)
            if cand.size:
                prob = np.clip(-np.expm1(log_surv[cand]), 0.0, 1.0)
                hit = cand[rng.random(cand.size) < prob]
                if hit.size:
                    new[hit // n_x, hit % n_x] = True

    # Burn clocks: pre-existing burning cells tick down and expire; new ignitions start.
    bsl[burning] -= 1
    state[burning & (bsl <= 0)] = CellState.BURNT
    if new.any():
        state[new] = CellState.BURNING
        bsl[new] = _draw_burn_steps(rng, int(new.sum()), burn_mean_steps)
    return g


def kernel_run(
    grid: GridState,
    weather_list,
    n_steps: int,
    seed: int,
    kernel,
    hooks=None,
    **kw,
) -> list[np.ndarray]:
    """Run ``n_steps`` with ``kernel_step``; mirrors ``fireline.sim.engine.run``.

    Hooks run BEFORE spread each step and receive ``(t, grid, weather)``; they may mutate
    the grid in place or return a new one (``None`` is tolerated).  A weather series
    shorter than ``n_steps`` repeats its last entry.  Returns ``n_steps + 1`` int8 state
    arrays (frame 0 = initial state).
    """
    weather = list(weather_list)
    if not weather:
        raise ValueError("weather_list is empty")
    if n_steps < 0:
        raise ValueError("n_steps must be >= 0")
    if hooks is None:
        hook_list: list[Callable[..., Any]] = []
    elif callable(hooks):
        hook_list = [hooks]
    else:
        hook_list = list(hooks)

    rng = np.random.default_rng(int(seed))
    g = grid
    states = [np.array(g.state, dtype=np.int8, copy=True)]
    last = len(weather) - 1
    for t in range(int(n_steps)):
        w = weather[t if t <= last else last]
        for h in hook_list:
            out = h(t, g, w)
            g = g if out is None else out
        g = kernel_step(g, w, rng, kernel, **kw)
        states.append(np.array(g.state, dtype=np.int8, copy=True))
    return states


# --------------------------------------------------------------------- smoke
def _smoke() -> None:
    """Self-contained synthetic smoke run (no raw data needed)."""
    rng = np.random.default_rng(7)
    n = int(N)

    class _Kernel:
        def p_ignite(self, fuel_density, moisture, slope_deg, wind_toward_target_ms, distance_m):
            base = 0.055 * (0.4 + fuel_density) * (1.0 - 0.65 * moisture)
            wind = np.exp(np.clip(0.22 * wind_toward_target_ms, -6.0, 6.0))
            slope = np.exp(np.clip(0.025 * slope_deg, -3.0, 3.0))
            return np.clip(base * wind * slope, 0.0, 0.98)

    class _Sensor:
        def loglik(self, packets, now_step):
            v = packets["value"].to_numpy(dtype=np.float64)
            means = np.array([0.0, 0.85, 0.55])
            age = np.maximum(0, now_step - packets["event_step"].to_numpy(dtype=np.float64))
            sig = 0.25 + 0.02 * age
            out = np.empty((len(packets), 3), dtype=np.float64)
            for s in range(3):
                out[:, s] = -0.5 * ((v - means[s]) / sig) ** 2 - np.log(sig)
            return out

    terrain = Terrain(
        elevation_m=np.full((n, n), 1500.0, dtype=np.float32),
        slope_deg=np.zeros((n, n), dtype=np.float32),
        aspect_deg=np.zeros((n, n), dtype=np.float32),
        fuel_density=rng.uniform(0.3, 0.8, size=(n, n)).astype(np.float32),
        fuel_moisture=rng.uniform(0.1, 0.4, size=(n, n)).astype(np.float32),
        land_cover=np.zeros((n, n), dtype=np.int32),
        burnable=np.ones((n, n), dtype=bool),
    )

    def wind_fn(step: int) -> WindField:
        return WindField(
            speed_ms=np.full((n, n), 6.0, dtype=np.float32),
            from_deg=np.full((n, n), 270.0, dtype=np.float32),
        )

    pf = ParticleFilter(
        terrain, _Kernel(), _Sensor(), (31, 31),
        n_particles=120, seed=3, wind_fn=wind_fn, burn_mean_steps=8.0,
    )
    cutoff = 24
    # Build synthetic observations from a deterministic truth-like mask.
    truth_pf = ParticleFilter(
        terrain, _Kernel(), _Sensor(), (31, 31),
        n_particles=1, seed=11, wind_fn=wind_fn, burn_mean_steps=8.0,
        wind_jitter_deg=0.0, kernel_log_sigma=0.0, burn_cv=0.0,
    )
    truth_post = truth_pf.run(pd.DataFrame(), pd.DataFrame(), cutoff)
    truth_state = truth_post.states[0]
    rows = []
    for step in (6, 12, 18, 24):
        yy, xx = np.nonzero(truth_state != UNBURNT)
        if len(xx) == 0:
            continue
        pick = rng.choice(len(xx), size=min(12, len(xx)), replace=False)
        for k in pick:
            val = {0: 0.0, 1: 0.85, 2: 0.55}.get(int(truth_state[yy[k], xx[k]]), 0.0)
            val = float(np.clip(val + rng.normal(0.0, 0.12), 0.0, 1.0))
            rows.append({
                "scenario_id": "SMOKE", "packet_id": f"P{len(rows):05d}",
                "source_id": "STUB", "x": int(xx[k]), "y": int(yy[k]),
                "event_step": step, "available_step": min(cutoff, step + 1),
                "value": val, "quality_hint": 0.9,
            })
    thermal = pd.DataFrame(rows)
    import time
    t0 = time.perf_counter()
    post = pf.run(thermal, pd.DataFrame(), cutoff)
    fc = pf.forecast(post, pd.DataFrame(), (3, 6), seed=0)
    dt = time.perf_counter() - t0
    print(
        f"smoke ok: P={pf.n_particles} steps={cutoff} time={dt:.2f}s "
        f"resamples={post.diagnostics['resamples']} "
        f"affected_mass={float(fc['p_affected_now'].sum()):.0f} "
        f"new3={float(fc['p_new_affected_3'].sum()):.1f}"
    )

    # Round 2: grid-level kernel_step / kernel_run smoke.
    from fireline.contracts import CellState, FuelClass, GridState, Weather

    z = np.zeros((n, n), dtype=np.float32)
    state = np.zeros((n, n), dtype=np.int8)
    state[31, 31] = CellState.BURNING
    grid = GridState(
        elevation_m=terrain.elevation_m, slope_deg=z.copy(), aspect_deg=z.copy(),
        fuel_density=terrain.fuel_density, fuel_moisture=terrain.fuel_moisture,
        burnable=terrain.burnable, state=state, ignition_prob=z.copy(),
        fuel_class=np.where(terrain.burnable, FuelClass.GRASS, FuelClass.NONE).astype(np.int8),
        burn_steps_left=np.zeros((n, n), dtype=np.int16), wetness=z.copy(),
    )
    w = Weather(wind_speed_ms=6.0, wind_dir_deg=270.0, temp_c=25.0, rh_pct=40.0)
    t1 = time.perf_counter()
    states = kernel_run(grid, [w], 6, seed=0, kernel=_Kernel(), burn_mean_steps=6.0)
    dt_k = time.perf_counter() - t1
    aff = int(np.isin(states[-1], (CellState.BURNING, CellState.BURNT)).sum())
    print(f"kernel_run smoke ok: 6 steps affected={aff} time={dt_k:.4f}s")


if __name__ == "__main__":
    _smoke()
