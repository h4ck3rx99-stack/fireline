# BLACKOUT / ML worker (read briefs/blackout-common.md first)

You own ONLY fireline/model/blackout_ml.py, fireline/model/test_blackout_ml.py and a new section
in fireline/model/HANDOFF.md (create it if missing).

The DATA worker is writing `fireline.data.blackout.load_blackout()` in parallel. Until it lands
on main, use a small private dev loader in your tests (pct/100, drop -999/neg/NaN, dedupe
packet_id, C{y*64+x} -> x, y). Your public classes take contract types (BlackoutData, DataFrames
with THERMAL_COLS) so the lead can swap in load_blackout with no changes.

1. `SpreadKernel` (contract Protocol): fit on historical_transitions (fuel_density, moisture,
   slope_deg, wind_toward_target_ms, distance_m -> ignited_next_step; ~12k rows, base rate
   ~0.197; drop ~303 NaN cells). Compare logistic (sensible features/interactions) vs LightGBM
   with GROUP k-fold by scenario_id; pick by log loss; calibrate (isotonic/Platt, CV). Report AUC,
   log loss, Brier, reliability. `p_ignite` must be vectorised and fast (the particle filter calls
   it ~1e6-1e7 times per run): if GBM wins, also ship a fast path (lookup grid or logistic
   distillation) and state calls/sec for 1e6 inputs.
2. `SensorModel`: per source (DRONE_A, DRONE_B, SAT_A, GROUND_A), P(thermal value | cell state)
   for UNBURNT / BURNING / BURNT, learnt on CAL01 only. Truth exists only at cutoffs
   18/30/42/54/66 (BURNT = affected & not burning). Label packets by the truth state at the
   relevant checkpoint and model age-of-packet decay (older readings say less about the current
   state), or restrict to event_step near the cutoff; justify the choice. Suggested: per-source
   per-state smoothed histograms / beta densities on [0, 1] with a floor (so one bad reading can't
   zero a particle), tempered by age and a per-source reliability weight; down-weight sources that
   conflict. `loglik(packets, now_step)` -> (n, 3) per contract.
   `fit(data, exclude_cutoffs=...)` MUST never touch truth at excluded cutoffs
   (leave-one-checkpoint-out); add a test proving it (shuffling truth at the excluded cutoff gives
   identical parameters).
   Report: (a) per-source AUC for burning (expect ~0.85-0.91), conflict analysis (DRONE_A vs
   DRONE_B disagreement on the same cell/step and which is right); (b) TEST and REPORT that
   quality_hint is ~uncorrelated with correctness (Spearman of quality_hint vs |reading - truth|,
   AUC of quality_hint for "reading correct"); conclude whether to ignore or use it.
3. `Calibrator` per contract TARGETS (isotonic or Platt, clip to [1e-4, 1-1e-4]).
4. Tests < 20 s; CLI `python -m fireline.model.blackout_ml --raw <dir>` fits both models, prints
   reports, saves params to runs/blackout_models/ (CLI only).
HANDOFF: kernel metrics table, sensor per-source table, conflict finding, quality_hint verdict.
