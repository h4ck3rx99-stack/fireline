# BLACKOUT / PHYSICS worker (read briefs/blackout-common.md first)

You own ONLY fireline/sim/particle_filter.py, fireline/sim/test_particle_filter.py and a new
section in fireline/sim/HANDOFF.md.

The DATA worker (load_blackout, wind_field) and ML worker (SpreadKernel, SensorModel) work in
parallel. Don't wait: code strictly against the contract Protocols; in tests use a synthetic
Terrain + stub kernel (logistic in wind/slope) + stub sensor (e.g. Gaussian per state). When
their modules land on main the lead will tell you; then switch your smoke to the real ones.

`ParticleFilter` (contract ParticleFilterAPI), constructor also accepts
`wind_fn: Callable[[int], WindField]` (lead wires data.blackout.wind_field over the available
weather) and burn-duration parameters:
- Particles: P (default 300) copies of the 64x64 state + burn_age, all starting from the ignition
  cell BURNING at step 0.
- Transition per step: for each unburnt burnable cell, P(ignite) = 1 - prod over burning
  8-neighbours (1 - kernel.p_ignite(features)). Features exactly as historical_transitions:
  fuel_density and moisture of the TARGET cell, slope_deg signed source->target
  (atan(dz/dist)), wind_toward_target_ms = speed * cos(angle between wind-TO bearing
  (= from + 180) and the source->target bearing), distance 100 or 141.42 m. State your
  north/east convention vs y_m and test it (a west wind pushes fire east).
- Burning lasts a random per-particle duration (parameter: mean steps; expose it so the lead can
  tune on CAL01, where burning_now vs affected_now is 94/170 at step 18 ... 398/2920 at 66).
- Diversity: per-particle wind-direction jitter and a lognormal kernel multiplier.
- Observation update: packets (already filtered by available(), may arrive late) are applied at
  their event_step: log w += tempered sum of sensor.loglik(packets, now_step=cutoff)[particle
  state at that cell at that step]. Cap/temper to avoid collapse; systematic resample when
  ESS < P/2; rejuvenate if ESS collapses (e.g. perturb, or repair strongly observed cells).
  Assert inside run() that no packet has available_step > cutoff.
- Vectorise across particles (target: 300 particles x 72 steps in < 30 s; report timing).
  Deterministic given seed.
- `run()` -> Posterior with diagnostics (ESS per step, resamples). `forecast()` -> the 4 contract
  targets: p_burning_now / p_affected_now = weighted frequencies at the cutoff;
  p_new_affected_h = weighted frequency of (unaffected at cutoff AND affected by cutoff+h). Hold
  the last wind with direction noise. Non-burnable -> 0.
- Tests: deterministic; downwind spread; on a synthetic truth run with noisy sensors the filter
  beats no-assimilation on Brier; forecast in [0, 1]; new_affected only on cells unaffected at
  the cutoff; the available_step assertion fires on a late packet.
HANDOFF: design, parameters, timing, synthetic Brier filter vs no-assimilation, gaps.
