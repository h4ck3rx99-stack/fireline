# PHYSICS HANDOFF — `fireline/sim/` + `fireline/config/physics.yaml`

Branch `agent/physics`. Commits: `231f3a5` (engine + yaml + tests), `144987a` (fast neighbour
shifts), `5462db9` (calibration), `274b98c` (hook tolerance), plus the final handoff commit.

## What works

### `fireline/sim/engine.py` — vectorised Alexandridis-style CA (implements `contracts.SimAPI`)
- `step(grid, weather, rng, params=None) -> GridState` (new grid; the input is never mutated).
- `run(grid, weather_series, n_steps, seed, hooks=None, params=None) -> list[np.ndarray]`
  returns `n_steps + 1` int8 state arrays (frame 0 = state before the first step).
  A weather series shorter than `n_steps` repeats its last entry. `seed` → `np.random.default_rng(seed)`
  (a `Generator` per run; two runs with the same seed/grid/weather/params are bit-identical).
- **Hooks**: `hooks` is one callable or a sequence of `StepHook(t, grid, weather) -> GridState`,
  called in order every step **before** spread. `t` is the 0-based step index (minute ≈ `t*10`).
  They may mutate the grid in place and return it (returning `None` is tolerated).
- **Formula** (all constants in `fireline/config/physics.yaml`, flattened to float keys):
  ```
  p_burn = p_h * (1 + p_veg[fuel_class]) * (1 + p_den_scale*fuel_density) * p_w * p_s * f_moist
  p_w    = exp(c1*V) * exp(c2*V*(cos(theta)-1))      theta = wind(TO) vs source -> target bearing
  p_s    = exp(a * slope_angle_ij)                    slope_angle in deg = atan((elev_j-elev_i)/dist)
  f_moist= (1 - min(fuel_moisture + wetness + rain, 1)) ** moist_exp
  ```
  `wind_dir_deg` is FROM; `wind_to_deg = (wind_dir_deg+180)%360`. 8 neighbours (`NEIGHBOURS` in
  contracts), 100 m / 141 m distances. Probability that *any* burning neighbour ignites a cell is
  `1 - prod_k (1 - p_k)` with one RNG draw per cell per step. No Python loop over cells — each
  neighbour is a slice-shift (`_shift`, no `np.roll` wrap-around; outside the grid = no fire).
  Only `(state == UNBURNT) & burnable` cells can ignite; BURNT / SUPPRESSED / non-burnable never.
- **Burn duration per fuel class**: `burn_steps_{GRASS,SHRUB,TREE,CROP,WETLAND,NONE}` =
  2/3/5/2/1/0 steps (10 min each). A burning cell ignites neighbours on each of its burn steps and
  then becomes BURNT. Cells lit from outside (hooks, `testworld.ignite`, tests) with clock ≤ 0 get
  their fuel class's duration automatically on the next step.
- **Wetness / rain**: `wetness` decays ×`wetness_decay` (0.85) per step and is topped up by
  `min(rain_mm / rain_full_mm, 1)`. `wetness = 1` (e.g. after `wet_line`) or `fuel_moisture = 1`
  → `f_moist = 0` → no ignition of that cell.
- **Spotting**: OFF by default (`spotting_enabled: false`). Flag on → burning cells with wind
  ≥ `spotting_min_wind_ms` (8 m/s) throw embers 1..`spotting_max_cells` (3) cells downwind with
  `spotting_p_per_step` per burning cell per step (lateral jitter, lands only on unburnt burnable
  cells). Chainable.
- **Effect of unit actions** (via hooks, no sim changes needed): `firebreak` → `state = SUPPRESSED`
  (never burns, blocks spread completely); `direct_attack` → `state = BURNT`; `wet_line` →
  `wetness = 1` (blocks ignition ~3–4 steps as it decays; retarget to keep it wet).
- **Perf**: 64×64, 300 steps on `testworld.make_grid(0,"hills")` with 5 m/s wind: **~130–150 ms**
  (best of 3; target < 0.5 s). One `step` ≈ 0.4 ms.
- `python -m fireline.sim.engine` — smoke run (flat no-wind 300 steps, flat 12 m/s wind), < 1 s.
- Default grid at 5 m/s wind (hills, seed 0, ignition not at edge): 2 h ≈ 123 ha, 6 h ≈ 1221 ha,
  12 h ≈ 2326 ha, then the stream/reservoir stops it (~2400 ha). Not a runaway in 1 h.
- Optional `ignition_prob_weight` (default **0.0** = pure physics, ignores `ignition_prob`). When
  > 0, susceptibility is multiplied by `1 + w*(2*ignition_prob - 1)` so the ML layer can bias
  spread if the lead wants it; documented, not required.

### `fireline/config/physics.yaml`
Owned by physics. `params:` holds `p_h 0.18, c1 0.055, c2 0.14, a 0.045`, `moist_exp 1.5`,
`p_den_scale 0.6`, `slope_max_deg 45`, `rain_full_mm 4.0`, `wetness_decay 0.85`,
`ignition_prob_weight 0.0`, `p_veg.<CLASS>`, `burn_steps.<CLASS>`, `spotting.*`.
`engine.load_params(path)` merges defaults ← yaml (PyYAML if present, else a tiny built-in parser;
verified identical on the shipped file). `engine.reload_params()` drops the cache.
`params` overrides passed to `step`/`run` must use known flat keys — a typo raises `KeyError`
(deliberate). `p_h, c1, c2, a` are the calibration knobs.

### `fireline/sim/calibrate.py` — calibration from FIRMS detections (or perimeters)
- `FireEvent(name, seed_xy, observed: bool(64,64), n_detections, weather, steps, date)`.
- `events_from_fires(fires_df, grid, weather=None, steps=36, min_detections=3, obs_radius=1,
  max_events=3, gap=2, weather_for=None, weather_steps=36)` — takes canonical `FIRE_COLUMNS`
  (no raw column names here). Keeps `in_grid` rows inside the grid; groups by UTC date; clusters
  detection cells that chain within Chebyshev distance 2 (union-find); drops clusters with
  < `min_detections`; ignition = earliest detection (ties: confidence, then FRP); observed
  footprint = detection cells dilated by 1 cell, clipped to `burnable`; keeps the largest
  `max_events` clusters. `weather_for(date) -> series | None` tries to attach the event day's
  weather (best effort; falls back to `weather`, then `DEFAULT_WEATHER`, then default steps).
- `synthetic_events(...)` — when no real fires/grid exist: simulate a truth fire on
  `testworld.make_grid(0,"hills")` with `SYNTHETIC_TRUTH = {p_h 0.26, c1 0.05, c2 0.12, a 0.05}`,
  then turn it into sparse, perimeter-biased "detections" (35 % interior + all perimeter cells)
  and the same dilated-observation pipeline. Never writes physics.yaml.
- `simulate(grid, seed_xy, weather, steps, params, seed)` — burned mask from one ignition; early
  stop when nothing is burning; seed on non-burnable/outside → all False.
- `evaluate(events, grid, params, seed)` — mean IoU with common random numbers (seed + 17·k per
  event); returns per-event detail.
- `search(events, grid, start_params, seed, passes=2, grid_spec=SEARCH_GRID)` — staged coordinate
  search over `p_h (0.06..0.45)`, `c1 (0..0.13)`, `c2 (0..0.28)`, `a (0..0.12)`; deterministic;
  returns `(best, best_eval, history)`.
- `calibrate(mode="auto"|"firms"|"synthetic", raw_dir, fires_path, physics_path, out_path,
  steps=36, max_events=3, passes=2, seed=20260301, write=None)` — end-to-end; returns and writes
  the report. `write=None` → writes `physics.yaml` only for real FIRMS events; `True/False` forces.
  Writes `runs/calibration.json` (source, grid, events, history, score, start/best params, notes).
- Data discovery (`_load_real_inputs`): `data/processed/fires.csv` (canonical `FIRE_COLUMNS`) or
  `fireline.data.ingest.load_fires(raw)`; grid from `fireline.data.ingest.load_world(raw)`;
  weather from `fireline.data.ingest.load_weather(raw, start_utc=..., n_steps=...)` per event
  date when it works. Any missing piece → documented fallback to the synthetic self-check
  (`source: "synthetic_selfcheck"`, yaml untouched). Nothing here imports raw-data loaders.
- `write_param_yaml(path, updates)` — line-level update of `  p_h: …` etc. under `params:`,
  preserving comments and all other keys; inserts missing keys after `params:`; verifies by
  reloading and raises if the value did not take.
- Current self-check (no data layer yet): start IoU 0.678 → **0.939** in 43 evals / ~4 s,
  recovering `p_h 0.32, c1 0.06, c2 0.14, a 0.02` (truth 0.26/0.05/0.12/0.05; sparse detections make
  the slope term weakly identifiable). Report at `runs/calibration.json` (gitignored).

## How to run
```bash
python -m pytest -q                         # whole repo suite
python -m pytest -q fireline/sim           # physics only
python -m fireline.sim.engine               # engine smoke (< 1 s)
python -m fireline.sim.calibrate            # real FIRMS if available, else synthetic; writes runs/calibration.json
python -m fireline.sim.calibrate --synthetic --no-write
python -m fireline.sim.calibrate --steps 36 --max-events 3 --passes 2 --seed 20260301
```
From the pipeline: `from fireline.sim.calibrate import calibrate; calibrate()` (or `main([...])`).
With real burned-cell masks instead of detections: build `FireEvent`s with `observed=burned_mask`
and call `search(events, grid, ...)` directly.

## Test results (last run on this branch)
- `python -m pytest -q`: **47 passed** (~7–11 s; 9 pre-existing contract tests, 25 engine tests, 13 calibration tests).
- Engine sanity: flat+no-wind → isotropic (8 compass sectors within 1.35×, extents symmetric,
  sector counts ~equal at p_h 0.5); strong wind FROM west → east-run 20 vs west-run 1 cell at 20 steps,
  centroid dx > +6 (mirrored for wind FROM east); ramp (rises east) → upslope east extent 29 vs
  downslope 22, centroid +5.0 vs +0.2 on flat at the same seed; complete SUPPRESSED ring at
  Chebyshev radius 5 → zero cells outside burn, ring intact; `fuel_moisture = 1` → only the seed
  burns; rain ≥ 4 mm/step → wetness 1, no spread, decay 0.85/step; burn lifetimes GRASS 2, SHRUB 3,
  TREE 5, CROP 2, WETLAND 1; spotting off → nothing when `p_h=0`, on + 12 m/s → only downwind
  ignitions, none below 8 m/s; determinism same seed; hooks order/mutation/None-return; input grid
  never mutated; `validate()` passes on outputs.
- Speed test: 300 steps on hills ≈ 135 ms (best of 3), threshold 0.5 s.
- Calibration: clustering/seed/footprint correctness, sparse synthetic events, search recovers
  params (IoU > 0.7 with a 3-point grid), determinism, yaml write-back preserves comments +
  round-trips + inserts missing keys, fallback yaml parser equals PyYAML, end-to-end synthetic
  (yaml untouched), end-to-end stubbed real path (source `firms_detections`, yaml written),
  CLI `main(["--synthetic", ...])`.

## Known gaps / caveats
- **No real data has been calibrated yet**: `fireline.data.ingest` and `data/processed/fires.csv`
  did not exist in this worktree, so `runs/calibration.json` currently records
  `source: synthetic_selfcheck` and `physics.yaml` keeps the hand-set defaults. At 00:00 (or once
  the data agent lands), run `python -m fireline.sim.calibrate` with `--raw`/`--fires` if paths
  differ; it will use FIRMS clusters + the processed grid and write the fitted `p_h/c1/c2/a` back
  into `physics.yaml`. If `load_world`/`load_fires` change names, adjust `_load_real_inputs`.
- FIRMS detections are sparse points, not perimeters: calibration maximises IoU against the
  1-cell-dilated detection footprint per same-day cluster, seeded at the earliest detection. A
  cluster spanning several days is split by UTC date only; a large multi-day fire may become
  several events with the same ignition style. If true perimeters/burned masks arrive, feed them
  as `FireEvent.observed` for a real IoU.
- Per-event weather is only linked when `fireline.data.ingest.load_weather(raw, start_utc=...)`
  accepts an ISO start and returns ≥1 step; otherwise calibration uses `DEFAULT_WEATHER`
  (4 m/s from 270°, 26 °C, 35 % RH). Only one `steps` window (36 steps = 6 h) per event.
- `p_veg`, `p_den_scale`, `moist_exp`, `burn_steps`, `rain_full_mm`, `wetness_decay` are NOT fitted
  by the search (fixed, documented defaults in physics.yaml). Noise in IoU is reduced with common
  random numbers per event (one seed), not averaged over multiple sim seeds.
- Spotting is a simple constant-hazard downwind ember jump; it is disabled by default and not
  validated against real spot-fire data.
- `ignition_prob` is not used unless `ignition_prob_weight > 0` (default 0 = pure physics as
  specified in AGENTS.md).
- Calibration runtime ~4–7 s on this machine (within the 20 s smoke budget but grows with
  `--max-events`, `--steps`, `--passes`; `engine` step is ~0.4 ms so keep events × steps modest).
- The sim has no diurnal fuel-moisture model; `fuel_moisture` and `weather.rain_mm` are taken as
  given each step. Grid edge is a hard boundary (no spread from outside). Only canonical
  `FuelClass` values 0..5 are supported.
