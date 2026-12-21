# BLACKOUT / PHYSICS round 3 (time-boxed ~40 min; read briefs/blackout-common.md)

Weak spot: CAL01 checkpoint 54 (after the 2nd wind shift) the filter is no better than the
baselines (AUC 0.53-0.63). Wind packets arrive up to 12 steps late, so near the cutoff the filter
propagates with stale wind and no particle follows the real fire.

In fireline/sim/particle_filter.py (you own it), add per-particle wind uncertainty that widens with
packet staleness. ALL NEW PARAMETERS DEFAULT TO OFF so existing results reproduce bit-identically:
- `stale_after_steps: int | None = None` (N). At step s, staleness = s - (latest event_step among the
  weather rows given, i.e. already available by the cutoff, with event_step <= s).
- When staleness > N at step s: each particle may (re)draw its wind deviation from a wider
  distribution: direction offset ~ N(0, stale_dir_sigma_deg) and speed multiplier
  ~ lognormal(0, stale_speed_sigma); with probability `shift_prob` per particle (drawn once per
  stale episode, not every step) a "shift" hypothesis: rotate by uniform(-180, 180).
  Params: stale_dir_sigma_deg=0, stale_speed_sigma=0, shift_prob=0.
- A particle KEEPS its drawn wind deviation (persistent) so thermal reweighting can select the
  right wind; resampling copies it; rejuvenation may perturb it slightly.
- forecast(): roll each particle forward with ITS OWN wind deviation applied to the held wind
  (instead of only fresh shared noise) when the feature is on.
- Deterministic given seed; vectorised; record in diagnostics: staleness per step, share of
  particles on a shift hypothesis at the cutoff, posterior mean |direction offset|.
Tests (< 20 s): defaults reproduce the old outputs exactly (same seed); on a synthetic run where
the true wind shifts by 120 deg and wind packets lag, the feature improves Brier of p_affected_now
vs off; deterministic. Commit on agent/physics (merge main first), HANDOFF section, stop.
Do NOT tune on CAL01/BLIND: the lead tunes with leave-one-checkpoint-out.
