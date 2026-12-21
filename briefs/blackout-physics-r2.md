# BLACKOUT / PHYSICS round 2 (read briefs/blackout-common.md; main now has data+ml+your filter merged)

Problem: containment (fireline/blackout/containment.py, lead) simulates forward with the ORIGINAL
engine (fireline.sim.engine.step, Ooty-calibrated physics.yaml), so the fire there spreads much
faster than our learned-kernel forecast and the 6 units barely matter. Containment must run on
the same dynamics as the forecast.

Add to fireline/sim/particle_filter.py (you own it):
`kernel_step(grid: GridState, weather: Weather, rng, kernel, *, burn_mean_steps=6.0,
             kernel_mult=1.0) -> GridState`
- Drop-in for fireline.sim.engine.step semantics so engine.run-style loops and
  fireline.agents.units.UnitController hooks work: states 0 unburnt / 1 burning / 2 burnt /
  3 suppressed-firebreak (never ignites, never spreads); burn_steps_left counts down
  (new ignitions get a duration drawn around burn_mean_steps); `grid.wetness` (wet_line, 0..1)
  multiplies ignition probability by (1 - wetness). Direct attack in UnitController sets
  burning -> burnt already; keep that working.
- Same features/conventions as the filter (target fuel/moisture, signed slope, wind toward
  target from Weather.wind_dir_deg FROM, distance 100/141.42), kernel = fitted
  fireline.model.blackout_ml.SpreadKernel.
- `kernel_run(grid, weather_list, n_steps, seed, kernel, hooks=..., **kw) -> list[state arrays]`
  mirroring fireline.sim.engine.run (hooks run BEFORE spread each step, receive t).
Tests (< 20 s): firebreak line stops spread; wetness slows it; deterministic; west wind pushes
east; statistically consistent with ParticleFilter.forecast on the same start state (mean
affected within a few %).
Commit on agent/physics (merge main first), HANDOFF section, stop. Do not edit fireline/blackout.
