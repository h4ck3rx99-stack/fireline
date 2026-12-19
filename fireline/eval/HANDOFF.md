# agents/ + eval/ (lead)

## Run
- `python -m fireline.eval.runner --n-seeds 30 --run mc30` (test world; `--world raw` once fireline.data lands). ~75 s for steady + wind shift.
- `python -m fireline.pipeline --raw data/raw --run real` = ingest -> train -> calibrate -> eval -> replay; missing stages are skipped and logged in runs/<run>/pipeline_log.json.
- Outputs in runs/<run>/: metrics_{steady,wind_shift}.csv, summary_*.json (mean + 95% t-CI, paired optimised-baseline diff), replay_<scenario>[_wind_shift].json, replay.json (= optimised steady, seed 0).

## Design
- agents/pathing.py: A* (8-neighbour, octile heuristic). Cost = travel_cost x (1 + slope/15) x (1 + 4 x fire proximity); burning cells, slope > unit limit and non-burnable ground (unless travel_cost < 1 = bridge/road) impassable. Air ignores terrain but never enters burning cells.
- agents/units.py: UnitController = sim hook. Orders -> A* movement at speed_cells_per_step, effects (firebreak -> state 3, wet_line -> wetness + fuel_moisture 0.95 decaying, direct_attack -> burnt; air tanker 3x3), cooldowns, capacity, auto refill at base, travel + resources logged, one Frame per step.
- agents/policies.py: GreedyPolicy (nearest burning cell, first come). OptimisedPolicy: every 3 steps or on wind change (>30 deg / >3 m/s) a 6-member, 18-step look-ahead ensemble (wind-perturbed) gives per-cell arrival probability + ETA; candidates = burning cells ranked by spread potential (direct attack) + unburnt cells ahead of the front scored p x value / (1 + 0.15 ETA) (lines; only for non-attackers unless the fire exceeds the fleet's attack capacity); Hungarian on travel/cooldown time - 6 x priority, infeasible if the unit arrives after the fire; stickiness avoids thrashing.
- agents/summary.py: situation_summary() JSON for the copilot.
- eval/simfallback.py: stand-in CA with the SimAPI signatures; get_sim() prefers fireline.sim.engine.
- config/units.yaml, config/scenario.yaml: fleet, unit types, n_steps, ignitions, dispatch delay, wind shift, no-go cells (twist levers).

## Results (test world, FALLBACK sim, 30 seeds, paired optimised - greedy, 95% CI)
steady: containment -53 min [-101, -6], travel -12.5 km [-20, -5], resources -10 [-20, -0.5], burned -16 ha [-37, +4] (n.s.)
wind shift: containment -33 min [-64, -2], travel -9 km [-14, -4], burned -6 ha [-19, +7] (n.s.)

## Gaps
- Re-run on the real physics engine + real grid after merges; re-tune OptimisedPolicy weights there.
- Units start at one base (bottom centre burnable low-slope cell).
