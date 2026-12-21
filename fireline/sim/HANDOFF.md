# PHYSICS HANDOFF — `fireline/sim/` + `fireline/config/physics.yaml`

## FIRMS spread validation (`validate.py`)

`python -m fireline.sim.validate` reads canonical `data/processed/fires.csv` when
available, otherwise normalizes the local raw FIRMS files in memory. It pairs in-grid
detections from consecutive UTC dates when the timestamp gap is at most 24 hours and
the great-circle association distance is at most 1 km. It seeds the day-1 cells, uses
the real grid and 10-minute weather through the day-2 overpass, and reports cumulative
and `new_only` scores on 4x4-cell (~400 m) blocks. `new_only` removes day-1 seed blocks
from both prediction and observation. Persistence therefore predicts nothing and gets
zero for every `new_only` metric, including events with no new observed blocks.
`--smoke` runs a small synthetic interface check without reading the dataset. The full
run writes `runs/spread_validation.json` (ignored by git).

Current local dataset: **145** in-grid FIRMS detections; **17** spatial/temporal event
pairs; **15 usable** events (2 rejected because their day-1 detections mapped only to
non-burnable cells).

| Method | Cumulative mean IoU / P / R | Cumulative pooled IoU / P / R | New-only mean IoU / P / R | New-only pooled IoU / P / R |
|---|---:|---:|---:|---:|
| Physics (`physics.yaml`) | 0.265 / 0.347 / 0.804 | 0.134 / 0.139 / 0.778 | 0.083 / 0.085 / 0.317 | 0.030 / 0.031 / 0.412 |
| Wind and slope off | 0.268 / 0.337 / 0.876 | 0.128 / 0.130 / 0.889 | 0.060 / 0.061 / 0.483 | 0.042 / 0.043 / 0.706 |
| Persistence (day-1 blocks) | 0.652 / 1.000 / 0.652 | 0.622 / 1.000 / 0.622 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |

The physics variants have weak IoU and substantially overpredict blocks; their
new-only scores are especially weak. Cumulative persistence IoU includes the seed
overlap by construction; new-only persistence is zero because its prediction becomes
empty after removing those seeds. Treat these numbers as a coarse consistency check,
not perimeter validation: FIRMS points are sparse, an observed block is positive when
it contains any detection, and 15 events are a small sample. Both simulator variants
use the same seed and initial conditions per event. Rerun the table after a dataset
refresh with `python -m fireline.sim.validate`.

## Leave-one-event-out parameter calibration (`calibrate_loeo.py`)

The deterministic coordinate search uses cumulative mean IoU over the other 14
events in each fold, then scores the held-out event. The all-15 fit is also in
`runs/calibration_loeo.json`, along with exact per-fold parameters and pooled
confusion counts. The current dataset has 15 usable events. The no-wind/no-slope
baseline uses the current `p_h` with `c1=c2=a=0`. Run it with
`python -m fireline.sim.calibrate_loeo --passes 2`; it never writes `physics.yaml`.

| Evaluation | Cumulative mean IoU | Cumulative pooled IoU / P / R | New-only mean IoU | New-only pooled IoU / P / R |
|---|---:|---:|---:|---:|
| Current `physics.yaml` | 0.265 | 0.134 / 0.139 / 0.778 | 0.083 | 0.030 / 0.031 / 0.412 |
| No wind / no slope | 0.268 | 0.128 / 0.130 / 0.889 | 0.060 | 0.042 / 0.043 / 0.706 |
| LOEO held-out candidate | 0.601 | 0.571 / 0.875 / 0.622 | 0.000 | 0.000 / 0.000 / 0.000 |

The candidate clears the numeric cumulative gate (+0.335 absolute and above the
no-wind/no-slope baseline), but is **NOT APPLIED**. All held-out `new_only` IoUs
are zero: the fit has effectively learned to preserve the seed blocks without
predicting fire growth. The all-15 fitted parameters are `p_h=0.012, c1=0.25,
c2=1.15, a=0.06`.

| Fold parameter pattern | Count |
|---|---:|
| `p_h=0.012, c1=0.25, c2=1.15, a=0.06` | 14 |
| `p_h=0.012, c1=0.40, c2=0.95, a=0.03` (held out `2026-04-16_2026-04-17_015`) | 1 |

Fold stability: `p_h` was 0.012 in all 15 folds; `c1` was 0.25 in 14 and 0.40
in one; `c2` was 1.15 in 14 and 0.95 in one; `a` was 0.06 in 14 and 0.03 in
one. Testing with the candidate produced **6 failures** (four ROS-target failures
and two tests that lock the current YAML defaults). With the original YAML restored,
`python -m pytest -q` passes (**122 passed**). The shipped parameters remain
`0.028 / 0.62 / 0.85 / 0.06`.

## FIRMS data assimilation and real-event replay

`assimilation_hook(observations)` accepts 64x64 bool cell masks or sets of
`(block_row, block_col)` coordinates on the 16x16 400 m grid. Block observations
map to a deterministic center/nearest burnable cell. At each observation step, the
hook ignites observed cells that are still unburnt, marks sim-burning cells more
than one block from all observations as burnt, preserves firebreaks, and records
`grid.meta['assimilated_at']`.

`python -m fireline.sim.real_event` joins the validator's consecutive-day FIRMS
pairs into spatial event tracks and selects the track with the most overpasses,
then the largest observed block footprint. It uses actual weather and runs the
same initial state/seed with and without assimilation. The replay represents the
assimilated run; both tracks' per-overpass 400 m active-perimeter metrics are in
`runs/real_event/metrics.json`. Replay frames follow the existing JSON contract,
and `meta.observations` lists each overpass's `t` in minutes and `[x,y]` block
coordinates (grid definition in `meta.observation_grid`).

| Selected event | Overpasses | Steps | Without assimilation: mean IoU; pooled IoU / P / R | With assimilation: mean IoU; pooled IoU / P / R |
|---|---:|---:|---:|---:|
| 2026-04-15 to 2026-04-17 | 3 | 216 | 0.333; 0.111 / 1.000 / 0.111 | 0.756; 0.667 / 1.000 / 0.667 |

The run writes `runs/real_event/metrics.json` and `runs/real_event/replay.json`
(both are ignored by git). Synthetic hook/replay tests and the `--smoke` entry
points run without reading the dataset.

Branch `agent/physics`. Commits: `231f3a5` (engine + yaml + tests), `144987a` (fast neighbour
shifts), `5462db9` (calibration), `274b98c` (hook tolerance), `f1d9d0b` (lazy exports + HANDOFF),
plus the ROS-tuning commit.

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
  8/8/10/6/4/0 steps (10 min each), tuned so the default fire creeps at plausible Nilgiris rates
  (see ROS targets below). A burning cell ignites neighbours on each of its burn steps and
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
- **Perf**: 64×64, 300 steps on `testworld.make_grid(0,"hills")` with 5 m/s wind: **~130–165 ms**
  (best of 3; target < 0.5 s). One `step` ≈ 0.4 ms.
- `python -m fireline.sim.engine` — smoke run (flat no-wind 300 steps, flat 12 m/s wind), < 1 s.
- Default grid at 5 m/s wind (hills, seed 0, ignition not at edge) now burns a plausible
  trickle rather than ~2400 ha/12 h: 72 steps (12 h) gives **422 ha** at seed 0; over
  `testworld.ignite(hills, seed=s)`, seeds 0..4: 422 / 1567 / 1229 / 672 / 280 ha,
  **median 672 ha** in the target 150–800 ha band. At 2 m/s wind the spread is slower still.
- Optional `ignition_prob_weight` (default **0.0** = pure physics, ignores `ignition_prob`). When
  > 0, susceptibility is multiplied by `1 + w*(2*ignition_prob - 1)` so the ML layer can bias
  spread if the lead wants it; documented, not required.

### `fireline/config/physics.yaml` — DEFAULT parameters (re-tuned to ROS targets)
Owned by physics. `params:` holds `p_h 0.028, c1 0.62, c2 0.85, a 0.06`, `moist_exp 1.5`,
`p_den_scale 0.6`, `slope_max_deg 45`, `rain_full_mm 4.0`, `wetness_decay 0.85`,
`ignition_prob_weight 0.0`, `p_veg.<CLASS>` (NONE 0, GRASS 0.70, SHRUB 0.40, TREE 0.05,
CROP 0.30, WETLAND 0.15), `burn_steps.<CLASS>` (NONE 0, GRASS 8, SHRUB 8, TREE 10, CROP 6,
WETLAND 4), `spotting.*` (`enabled: false`, min_wind 8 m/s, max_cells 3, p_per_step 0.02).
`engine.load_params(path)` merges defaults ← yaml (PyYAML if present, else a tiny built-in parser;
verified identical on the shipped file). `engine.reload_params()` drops the cache.
`params` overrides passed to `step`/`run` must use known flat keys — a typo raises `KeyError`
(deliberate). `p_h, c1, c2, a` are the calibration knobs.

#### Chosen values and measured ROS (source `ros_targets`)
Lead feedback: the old defaults (`p_h 0.18, c1 0.055, c2 0.14, a 0.045`, grass burn 2 steps)
burned ~2400 ha of testworld hills in 12 h even at 2 m/s wind — far too fast for Nilgiris
grass/shola and made suppression meaningless. The formula is unchanged; only the DEFAULT
constants were re-tuned. The full machine-readable report is in `runs/calibration.json`
(`source: "ros_targets"`, regenerate with `python -m fireline.sim.calibrate --ros`).

Measured with the defaults (1 cell = 100 m, 1 step = 10 min, so 1 cell/step = 0.6 km/h;
1 cell = 1 ha; rates from least-squares fit of burned extent along the wind axis; no-wind and
tree/grass rates are means over seeds 0..4):

| Target | Requirement | Measured |
|---|---|---|
| Flat grass, no wind, radial | 0.1–0.2 km/h (~1 cell per 3–6 steps) | **0.176 km/h** (0.293 cells/step, **3.41 steps/cell**) |
| Flat grass, 5 m/s wind, head | 0.6–1.2 km/h (1–2 cells/step) | **0.600 km/h** (1.000 cells/step — CA ceiling) |
| Flat grass, 5 m/s wind, backing | < 0.1 km/h | **0.000 km/h** (0.0 cells/step; all seeds 0) |
| Tree fuel vs grass (no wind) | tree slower than grass | grass **0.176 km/h** vs tree **0.097 km/h** (tree head 0.98 vs grass 1.00 cells/step) |
| Hills, seeds 0..4, 5 m/s, 72 steps | median 150–800 ha | **672 ha** (by seed: 422 / 1567 / 1229 / 672 / 280 ha) |

Why these values: flat no-wind radial creep is governed by `p_h`, `(1+p_veg_GRASS)`,
`(1+p_den_scale*fuel_density)` and `f_moist`; raising grass residence to 8 steps keeps the
front non-stalling at ~0.29 cells/step instead of either dying out or jumping to ~0.4–0.5
cells/step with short burn durations. `c1 = 0.62` sets the overall wind speed-up
(`exp(c1*V)`) so the 5 m/s head fire saturates `p_burn ≈ 1` and advances the CA maximum of
1 cell/step (0.6 km/h) while the calm rate is unchanged. `c2 = 0.85` makes backing/flank
spread ~0 (backing `exp(c1*V) * exp(-2*c2*V)` ≈ 0.005), eliminating the old 0.2 km/h backing
rate. `p_veg_TREE = 0.05` (and tree burn 10 steps) makes tree fuel much slower than grass
(no-wind tree radial ~0.16 cells/step vs grass 0.29). `a = 0.06` kept from before for slope.
Note the head target sits at the lower bound because 1 cell/step is the CA maximum on a flat
grid (0.6 km/h = 0.6–1.2 km/h band edge); tests allow numerical tolerance at that edge.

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
  `testworld.make_grid(0,"hills")` with `SYNTHETIC_TRUTH = {p_h 0.034, c1 0.52, c2 0.78, a 0.07}`
  (near the new plausible regime but not the shipped defaults),
  then turn it into sparse, perimeter-biased "detections" (35 % interior + all perimeter cells)
  and the same dilated-observation pipeline. Never writes physics.yaml.
- `simulate(grid, seed_xy, weather, steps, params, seed)` — burned mask from one ignition; early
  stop when nothing is burning; seed on non-burnable/outside → all False.
- `evaluate(events, grid, params, seed)` — mean IoU with common random numbers (seed + 17·k per
  event); returns per-event detail.
- `search(events, grid, start_params, seed, passes=2, grid_spec=SEARCH_GRID)` — staged coordinate
  search over `p_h (0.012..0.08)`, `c1 (0.25..0.90)`, `c2 (0.45..1.15)`, `a (0..0.14)` (grid
  re-centred on the plausible regime; deterministic; returns `(best, best_eval, history)`).
- `measure_ros(params=None, seeds=0..4, hills_steps=72)` and
  `ros_report(physics_path, out_path, params=None)` — measure the default params against
  `ROS_TARGETS` and write `runs/calibration.json` with `source: "ros_targets"`, chosen
  `params`, `targets`, `measured` (incl. per-seed arrays) and pass/fail checks.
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
- Synthetic self-check (no data layer yet): start IoU 0.684 → **0.869** in 37 evals / ~3.9 s,
  best `p_h 0.055, c1 0.62, c2 0.80, a 0.03` (truth 0.034/0.52/0.78/0.07; sparse detections make
  the slope term weakly identifiable). Report at `runs/calibration.json` (gitignored).

## How to run
```bash
python -m pytest -q                         # whole repo suite
python -m pytest -q fireline/sim           # physics only
python -m fireline.sim.engine               # engine smoke (< 1 s)
python -m fireline.sim.calibrate            # real FIRMS if available, else synthetic; writes runs/calibration.json
python -m fireline.sim.calibrate --synthetic --no-write
python -m fireline.sim.calibrate --ros       # measure default params vs ROS targets -> runs/calibration.json
python -m fireline.sim.calibrate --steps 36 --max-events 3 --passes 2 --seed 20260301
```
From the pipeline: `from fireline.sim.calibrate import calibrate; calibrate()` (or `main([...])`).
With real burned-cell masks instead of detections: build `FireEvent`s with `observed=burned_mask`
and call `search(events, grid, ...)` directly.

## Test results (last run on this branch)
- `python -m pytest -q`: **52 passed** (~13 s; 9 pre-existing contract tests, 25 engine tests,
  13 calibration tests, 5 ROS-target tests in `fireline/sim/test_ros_targets.py`).
- ROS-target tests lock the defaults above: flat grass no-wind radial in 0.1–0.2 km/h and
  3–6 steps/cell; flat grass 5 m/s head in 0.6–1.2 km/h (>=1 cell/step) and backing < 0.1 km/h;
  tree no-wind radial and head slower than grass; hills seeds 0..4 median area 150–800 ha;
  `ros_report` writes `source: ros_targets` with `passed: true`.
- Engine sanity (params where overridden in the test are noted in `test_engine.py`):
  flat+no-wind → isotropic (8 compass sectors within 1.35×, extents symmetric, sector counts
  ~equal at `p_h 0.5`); strong wind FROM west → east-run 20 vs west-run 1 cell at 20 steps,
  centroid dx > +6 (mirrored for wind FROM east); ramp (rises east) → upslope faster than
  downslope; complete SUPPRESSED ring at Chebyshev radius 5 → zero cells outside burn, ring
  intact; `fuel_moisture = 1` → only the seed burns; rain ≥ 4 mm/step → wetness 1, no spread,
  decay 0.85/step; burn lifetimes GRASS 8, SHRUB 8, TREE 10, CROP 6, WETLAND 4; spotting off →
  nothing when `p_h=0`, on + 12 m/s → only downwind ignitions, none below 8 m/s; determinism
  same seed; hooks order/mutation/None-return; input grid never mutated; `validate()` passes.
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
  by the IoU search (fixed, documented defaults in physics.yaml; they were set by hand for the
  ROS targets above). Noise in IoU is reduced with common random numbers per event (one seed),
  not averaged over multiple sim seeds.
- ROS calibration is a sanity target, not a fit to observed perimeters: the head-fire target sits
  at the CA ceiling (1 cell/step = 0.6 km/h, the bottom of the 0.6–1.2 km/h band). If a faster
  head fire is wanted later, the CA would need sub-cell advance / longer-range spotting rather
  than more probability. Backing is ~0 cells/step on flat ground under 5 m/s wind.
- The no-wind radial and tree/grass measurements are averaged over seeds 0..4 because single-seed
  creeping-front fits are noisy (e.g. grass 0.24–0.32 cells/step across seeds).
- Spotting is a simple constant-hazard downwind ember jump; it is disabled by default and not
  validated against real spot-fire data.
- `ignition_prob` is not used unless `ignition_prob_weight > 0` (default 0 = pure physics as
  specified in AGENTS.md).
- Calibration runtime ~4–7 s on this machine; `--ros` takes ~2–3 s. Both are within the 20 s
  smoke budget but grow with `--max-events`, `--steps`, `--passes`; `engine` step is ~0.4 ms so
  keep events × steps modest. `runs/` is gitignored, so `runs/calibration.json` is generated
  locally, not committed.
- The sim has no diurnal fuel-moisture model; `fuel_moisture` and `weather.rain_mm` are taken as
  given each step. Grid edge is a hard boundary (no spread from outside). Only canonical
  `FuelClass` values 0..5 are supported.

---

## BLACKOUT particle filter (`fireline/sim/particle_filter.py`)

Implements `fireline.blackout.contract.ParticleFilterAPI` (`run()` -> `Posterior`,
`forecast()` -> four `(64, 64)` float32 target maps). Owned files: `particle_filter.py`,
`test_particle_filter.py`, this section only.

### Design
- **Spatial convention**: arrays are `[y, x]`; **`x` increases east and `y` increases north**
  (`x_m = x*100`, `y_m = y*100`). Meteorological `wind_from_deg` is converted to the blowing-TO
  vector `(-sin(from), -cos(from))` in (east, north) components; `wind_toward_target_ms` is its
  dot product with the source->target unit vector. This matches CAL01 truth drift (wind FROM
  ~190 deg / toward ~10 deg moves the affected centroid toward +y) and is locked by a test:
  wind FROM 270 pushes fire east, wind FROM 180 blows it toward +y.
- **Particles**: `P` copies of `(64, 64)` `states` uint8 + `burn_age` int16. At step 0 all
  particles have `ignition_xy=(x, y)` as `BURNING`, age 0. `burn_age` is `-1` for unburnt and
  counts steps since ignition for burning/burnt cells.
- **Per-particle diversity** (drawn from the seeded RNG at start of `run`):
  - `wind_offset_deg ~ N(0, wind_jitter_deg)`, rotating that particle's wind-TO vector;
  - `kernel_mult = exp(N(0, kernel_log_sigma))` applied to `kernel.p_ignite(...)`;
  - `burn_duration = round(lognormal(mean=burn_mean_steps, cv=burn_cv))`, clipped >= 1.
  A burning cell spreads on every step while burning, then becomes `BURNT` when its incremented
  age reaches that particle's duration.
- **Transition** (vectorised across particles): for each of 8 neighbours, burning sources look up
  their target cell; only `UNBURNT` + `burnable` targets are passed to `kernel.p_ignite` with the
  historical feature definitions: target `fuel_density` and `fuel_moisture`, signed source->target
  `slope_deg = degrees(atan((elev_t - elev_s) / dist))` (uphill positive), `wind_toward_target_ms`,
  and `distance_m` (100 or 141.42). Multiple burning neighbours combine as
  `p_any = 1 - prod(1 - p_k)` via `log1p` accumulation, with one uniform draw per candidate
  cell/particle/step. No wrap-around at grid edges.
- **Assimilation**: `run()` asserts `available_step <= cutoff` on BOTH thermal and weather inputs
  before doing anything. Thermal packets (already filtered by `available()`) are grouped by
  `event_step`; at each step `t` the stored particle states at each packet's `(y, x)` are scored
  with `sensor.loglik(packets, now_step=cutoff)` (computed once, passing the cutoff age). Log-weight
  increments are tempered (`loglik_temper`) and clipped to `±max_step_loglik` per step. Weights are
  normalised stably; `ESS` is recorded per step. Systematic resampling when `ESS < P/2`; if
  `ESS < rejuvenate_ess_frac * P` the resampled particles' model diversity parameters (wind offset,
  log kernel multiplier) are perturbed so future spread does not collapse to one trajectory.
  Late packets are still applied against the particle state at their `event_step`, not at arrival.
- **Forecast**: uses weighted cutoff states for `p_burning_now` / `p_affected_now`; rolls the
  posterior particles forward with the last held `WindField` (`wind_fn(cutoff)`) plus fresh
  per-particle direction noise and the stored durations/multipliers. For each horizon `h`,
  `p_new_affected_h` is the weighted frequency of cells that were `UNBURNT` at cutoff and are
  `BURNING`/`BURNT` at `cutoff+h` (particle-wise, so automatically 0 where `p_affected_now == 1`).
  Non-burnable cells are forced to 0; all maps clipped to `[0, 1]` float32. Results are
  deterministic given `run(seed=self.seed)` and `forecast(seed=...)`.
- **Constructor extras** (all keyword-only after the contract args):
  `wind_fn=None, burn_mean_steps=8.0, burn_cv=0.25, wind_jitter_deg=12.0,
  kernel_log_sigma=0.25, loglik_temper=0.5, max_step_loglik=25.0,
  resample_ess_frac=0.5, rejuvenate_ess_frac=0.05, rejuvenate_scale=0.25,
  forecast_dir_jitter_deg=None`.
  `wind_fn(step) -> WindField` is the lead's hook for
  `data.blackout.wind_field(weather_available, step)`; if omitted, a constant domain-mean wind
  from the latest available weather packet is used as a fallback.
- **Posterior diagnostics** include: `ess` / `ess_per_step` (list length `cutoff+1`),
  `resamples` / `resample_count`, `rejuvenations`, `n_packets`, `burn_duration`,
  `burn_duration_mean`, `wind_offset_deg`, `kernel_multiplier`, `last_wind` (held field used by
  `forecast`), and `params`.

### How to run
```bash
python -m pytest -q fireline/sim/test_particle_filter.py   # 7 passed (~2 s)
python -m fireline.sim.particle_filter                     # synthetic smoke (~0.3 s)
```

### Numbers / timing (synthetic stubs, this machine)
- `P=300`, `64x64`, `72` steps, stub logistic kernel + constant wind + **no packets**:
  `run()` **~1.9 s**, `forecast(horizons=(3,6))` **~0.24 s** (target was < 30 s).
  The fast path precomputes per-neighbour slope grids, scans burning cells once per step, and
  only calls the kernel on active source->target pairs.
- Synthetic smoke (`P=120`, 24 steps, 4 observation steps): ~0.3 s, resamples 3.
- Synthetic truth Brier test (`cutoff=18`, `P=120`, 2649 noisy thermal packets across dense
  samples, stub sensor Gaussian per state, true state deterministic):
  **filter Brier `p_affected_now` = 0.00452 vs no-assimilation prior = 0.00496** (mass 67.7 vs
  truth-affecting ~71 cells; prior mass 55.7). Also tested: deterministic repeats, west wind
  pushes east, forecast bounds/non-burnable/new-affected rule, late `available_step` assertion
  on thermal and weather, late-but-arrived packet applied, burn-duration parameter shifts
  burning vs affected.

### Known gaps / notes
- Data/ML worker modules (`fireline.data.blackout`, `fireline.model.blackout_ml`, real
  `SpreadKernel`/`SensorModel`) were not present in this worktree yet, so all tests and the smoke
  run use synthetic terrain + stub kernel/sensor per the brief. Once they land, switch the smoke
  to `load_blackout()` + fitted kernel/sensor + `wind_fn` and tune `burn_mean_steps` on CAL01
  (e.g. aim for `burning_now/affected_now` ~ 94/170 at cutoff 18 and ~398/2920 at cutoff 66).
- `burn_mean_steps` default 8 is a placeholder from the historical model; CAL01 tuning is
  expected. `burn_cv`, `wind_jitter_deg`, `kernel_log_sigma` and `loglik_temper` are likewise
  exposed tuning knobs, not yet fit to CAL01.
- Packet likelihoods are accumulated at `event_step` using states from the filtered trajectory;
  this is a retrospective update at each cutoff (only packets with `available_step <= cutoff`
  are ever read). If a real `SensorModel` produces very sharp log-likelihoods, lower
  `loglik_temper` or `max_step_loglik`; collapse triggers parameter rejuvenation only (no
  state-cell repair).
- Fallback wind (no `wind_fn`) is domain-mean constant, not spatial IDW; the lead should wire
  `wind_fn` for real runs.
- Timing scales with burning-cell count and kernel call width; with a LightGBM `SpreadKernel`
  the per-step active-pair predictions may be slower than the stub - measure on CAL01 and
  consider raising the number of samples per kernel call or lowering `n_particles` if needed.

## Round 2 — grid-level learned-kernel dynamics for containment (`kernel_step`, `kernel_run`)

### What works
- `kernel_step(grid, weather, rng, kernel, *, burn_mean_steps=6.0, kernel_mult=1.0) -> GridState`
  in `fireline/sim/particle_filter.py` is a drop-in for `fireline.sim.engine.step` semantics:
  returns a new `GridState` and leaves the input untouched. States follow the contract:
  0 unburnt, 1 burning, 2 burnt, 3 suppressed/firebreak (never ignites and never spreads).
  `burn_steps_left` counts down for burning cells; cells that expire become `BURNT`; new
  ignitions get a lognormal duration around `burn_mean_steps` (cv=0.25), while externally lit
  burning cells with `burn_steps_left <= 0` are assigned a fresh duration before spreading.
  Direct attack (which sets burning -> burnt, clock 0) stays burnt. `grid.wetness` in [0, 1]
  multiplies ignition probability by `(1 - wetness)` (`wetness=1` blocks ignition), and
  `kernel_mult` scales kernel probability.
- Spread uses the same features/conventions as the particle filter: target `fuel_density` and
  `fuel_moisture`, signed source->target slope `degrees(atan((elev_t - elev_s)/dist))` (100 /
  141.42 m), and `wind_toward_target_ms` from `weather.wind_dir_deg` (meteorological FROM;
  blowing-TO vector `(-sin(from), -cos(from))` in east/north), with 8-neighbour combination
  `p_any = 1 - prod(1 - p_k)` via log-survival accumulation. `kernel` is any object exposing
  `p_ignite(fuel_density, moisture, slope_deg, wind_toward_target_ms, distance_m)` such as the
  fitted `fireline.model.blackout_ml.SpreadKernel`.
- `kernel_run(grid, weather_list, n_steps, seed, kernel, hooks=None, **kw) -> list[int8 states]`
  mirrors `fireline.sim.engine.run`: returns `n_steps + 1` state frames, repeats the last
  weather entry if the series is shorter, and runs hooks BEFORE spread each step with
  `(t, grid, weather)` (in-place or returned grid both accepted). Verified with the real
  `fireline.agents.units.UnitController` hook (direct attack at t=0 prevents spread, event and
  resource totals recorded).
- No changes to `fireline/blackout/*`, `fireline/agents/*`, or the contract; the lead's
  containment code can switch its forward loop to `kernel_run(..., kernel=SpreadKernel)`.

### How to run
```bash
python -m pytest -q fireline/sim/test_particle_filter.py   # 13 passed (~4.3 s)
python -m fireline.sim.particle_filter                     # PF + kernel_run smoke (~0.3 s)
```
New round-2 tests cover: deterministic, pure `kernel_step`; firebreak line stops spread;
`wetness` slows spread (`0.85` cuts affected > half) and `wetness=1` blocks all ignition;
west wind pushes east; `kernel_run` hooks (incl. `UnitController` direct attack); statistical
consistency with `ParticleFilter.forecast` on the same start state.

### Numbers / timing
- Consistency test (`speed=6 m/s FROM 270`, `burn_mean_steps=6`, `burn_cv=0`, horizon 6):
  400 independent `kernel_run` seeds give mean affected **9.09** vs `ParticleFilter.forecast`
  expectation **9.07** (**0.2%** relative difference; test tolerance 6%).
- `kernel_step` on the 64x64 synthetic StubKernel grid: roughly **0.3-0.5 ms/step** depending on
  active burning-cell count (300 six-step runs ~0.6 s on this machine). Spread gathers active
  source->target pairs across all 8 neighbours and makes one kernel call per step.

### Known gaps / notes
- `kernel_step` uses the synthetic-stub timing above; real `SpreadKernel` cost (poly2 + isotonic
  path) should be measured in containment. No spotting/rain wetness decay is applied inside
  `kernel_step` (same scope as the learned-kernel forecast; wetness decay is unit-hook driven and
  rain only enters through the caller's `fuel_moisture`, as in the filter).
- Per-new-ignition burn durations in `kernel_step` are independent per cell, whereas each
  particle filter particle shares one burn duration; with `burn_cv=0` they match exactly, and
  with default cv=0.25 the mean affected stays consistent (tested). Parameter `burn_mean_steps`
  defaults to 6.0 here vs 8.0 in `ParticleFilter`; keep them aligned when integrating with the
  lead's chosen CAL01 value.
- `kernel_step` does not mutate the caller's `GridState`; hooks in `kernel_run` still receive the
  live grid and may mutate it in place (matching `engine.run`).

## Round 3 — staleness-widened per-particle wind (OFF by default)

### What works
- New keyword-only constructor params in `fireline/sim/particle_filter.py`:
  `stale_after_steps: int | None = None`, `stale_dir_sigma_deg=0.0`,
  `stale_speed_sigma=0.0`, `shift_prob=0.0`. With defaults the filter and forecast are
  **bit-identical** to round 2 (SHA-256 regression test over states, ages, weights, wind
  offsets, durations, multipliers and all four forecast maps, same seed).
- Staleness at wind step `s` = `s - latest event_step <= s` among the `weather_available`
  rows given (hard rule: only rows with `available_step <= cutoff` are considered), computed
  for `s = 0..cutoff`; if no eligible row exists the latest known event is treated as 0.
- When `staleness > stale_after_steps` at a wind step, the first step of each contiguous stale
  episode redraws every particle's persistent wind deviation:
  direction offset `~ N(0, stale_dir_sigma_deg)`, speed multiplier
  `~ lognormal(0, stale_speed_sigma)`, and with probability `shift_prob` per particle an
  independent shift hypothesis adding `uniform(-180, 180)` degrees rotation. The draw happens
  once per stale episode (not every step); particles keep the drawn deviation across
  subsequent steps and non-stale gaps.
- Resampling copies `wind_offset_deg`, `wind_speed_mult` and `shift_hypothesis`; rejuvenation
  perturbs direction by `max(wind_jitter_deg, stale_dir_sigma_deg) * rejuvenate_scale` and
  (when `stale_speed_sigma > 0`) slightly perturbs the speed multiplier by
  `lognormal(0, stale_speed_sigma * rejuvenate_scale)`.
- `forecast()`: when the feature is OFF it keeps the old path exactly (fresh per-particle
  forecast direction noise + old transition). When ON it rolls each particle forward with its
  own persistent direction offset and speed multiplier applied to the held wind (no fresh
  shared direction noise), and `_transition` scales each particle's wind vector by its speed
  multiplier.
- Posterior diagnostics now include `staleness_per_step` (length `cutoff+1`, indexed by wind
  step `s`), `stale_shift_share` (unweighted particle share on shift hypotheses at cutoff),
  `stale_shift_share_weighted`, `mean_abs_wind_offset_deg` (posterior-weighted
  `mean |offset|`), `wind_speed_mult`, `shift_hypothesis`, and the new params under `params`.

### How to run
```bash
python -m pytest -q fireline/sim/test_particle_filter.py   # 16 passed (~5.7 s)
python -m fireline.sim.particle_filter                     # PF + kernel_run smoke (~0.3 s)
```
New round-3 tests: default bit-identical digest (also with explicit neutral new params);
synthetic lagged 120-degree wind shift improves Brier of `p_affected_now` (`off=0.0365`
vs `on=0.0303`, ~17% lower) with deterministic repeat, staleness vector, shift share and
mean `|offset|` checks; forecast applies each particle's persistent direction/speed
deviation when ON.

### Known gaps / notes
- Synthetic scenario only (wind rotates FROM 270 -> 30 deg at step 15, weather packets lag
  10 steps, cutoff 24, `stale_after_steps=1`, `stale_dir_sigma_deg=25`,
  `stale_speed_sigma=0.35`, `shift_prob=0.8`, `P=300`); **no CAL01/BLIND tuning done** here.
  The lead should tune thresholds/sigmas with leave-one-checkpoint-out.
- `staleness_per_step` is computed even when the feature is off (diagnostics only); defaults
  still produce identical states/weights/maps.
- Redraw occurs on stale-episode entry (and at `s=cutoff` if a new stale episode begins at
  the held wind step). `forecast()` itself does not invent new stale episodes; it reuses the
  cutoff particles' stored deviations/speed multipliers.
- Direction offsets are stored unwrapped (a shift plus normal noise can exceed +/-180 in
  magnitude); `mean_abs_wind_offset_deg` reports the stored offset magnitude directly.
