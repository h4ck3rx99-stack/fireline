# ML worker handoff — `fireline/model/`

Branch `agent/ml`. All feature engineering for this task stays in the model
folder; no `fireline/data/` change was needed. The full-data evaluation used the
local wide WorldCover raster and cleaned FIRMS records, seed 0.

## What changed

- `yearly.py` builds cell-month examples for label years 2020–2026. A positive
  is a detection-centre 100 m cell with at least one cleaned FIRMS detection in
  that calendar month. Month is a cyclic `month_sin` / `month_cos` pair: month is
  known at forecast time and has the same meaning on positive and negative
  examples.
- New features add nearest built-up (WorldCover 50) and cropland (40) distances,
  WorldCover tree and grass fractions (`frac_wc10`, `frac_wc30`), and prior-year
  burn frequency. Fractions come from the raster's 10x10 source samples per
  100 m cell. Distances use 100 m projected cell centres.
- For label year Y, prior-year frequency is the fraction of calendar years
  2018..Y-1 with one or more detections at that cell. No detection from year Y
  enters its history feature. The feature is recomputed independently for every
  label year.
- Old and new feature sets use the same sampled cell-month rows, population
  weights, four 8x8 km spatial-block folds (80x80 cells), and fold assignments.
  All month/year records from a spatial block stay in one fold. Negative cells
  are deterministically sampled at `max(20 * positives, 512)` per month (capped
  at available negatives) and weighted back to the full cell-month population for
  fitting, calibration, prevalence, and metrics.
- `bundle.py` and `inference.py` persist and serve either estimator. The default
  training command compares both; LightGBM is selected only when its new-feature
  ROC-AUC **and** PR-AUC both exceed logistic regression.

## Full-data metrics

The two `previous pooled` rows carry forward the earlier 2018–2026 aggregate-label
reference (they are not recalculated). The year/month rows below are the new
cell-month target and weighted spatial-block CV; their much lower prevalence
makes PR-AUC values incomparable to the pooled rows. The new-feature model is
selected under the stated rule.

| Validation / features | Estimator | Prevalence | ROC-AUC | PR-AUC | Brier |
|---|---|---:|---:|---:|---:|
| Previous pooled reference | LightGBM | 0.007403 | 0.6366 | 0.01176 | 0.007335 |
| Previous pooled reference (4-feature LR) | Logistic | 0.007403 | 0.6412 | 0.01156 | 0.007340 |
| Year/month CV, old features | LightGBM | 0.000062010 | 0.6337 | 0.00009877 | 0.000062005 |
| Year/month CV, old features | Logistic | 0.000062010 | 0.6201 | 0.00009321 | 0.000062006 |
| Year/month CV, new features | **LightGBM (served)** | 0.000062010 | **0.8689** | **0.00039138** | **0.000061993** |
| Year/month CV, new features | Logistic | 0.000062010 | 0.8222 | 0.00025963 | 0.000061998 |
| Full year, month-only empirical baseline | Fold-trained monthly fire rate | 0.000062010 | 0.8339 | 0.00021823 | 0.000061999 |
| Feb-May only, new features | **LightGBM (served)** | 0.000160847 | 0.7400 | 0.00042762 | 0.000160798 |
| Feb-May only, new features | Logistic | 0.000160847 | 0.6884 | 0.00031579 | 0.000160810 |
| Full year, new features without month | LightGBM | 0.000062010 | 0.6532 | 0.00011012 | 0.000062005 |

Metrics use 127,757 weighted OOF sample rows representing 82,196,016 cell-month
exposures (5,097 positive cell-months). New features improve both ranking metrics
over the same-CV old set. On the new features LightGBM beats logistic on both
ROC-AUC and PR-AUC, so `predict()` serves LightGBM. Brier scores remain close to
the event-rate-only reference; probability skill is modest despite the ranking
gain. The old pooled scores are a context reference, not a like-for-like target.

The month-only baseline reaches 0.8339 ROC-AUC and 0.00021823 PR-AUC; served
LightGBM adds 0.035 ROC-AUC and raises PR-AUC 1.79x over it for the full year.
Within Feb-May, LightGBM ROC-AUC is 0.7400, and removing month lowers full-year
ROC-AUC to 0.6532, showing meaningful spatial/history signal alongside a strong
seasonality contribution. All these rows use the same four spatial folds and
population weights; model scores use the training pipeline's OOF isotonic
calibration, while month-only predictions are fold-trained weighted monthly
event rates. The Feb-May metrics filter those same OOF predictions to those
months; their prevalence is 0.000160847.

## Inference and temporal danger

Inference matches the 64x64 grid cells to the wide raster by lat/lon and derives
the new WorldCover and history features locally. A timestamp selects the month
and label year. Without a timestamp, the fallback uses the year after the latest
FIRMS record and April for the month. Wide-raster enrichment is applied for
every bundle, including older bundles whose feature names already exist in the
base grid frame; this keeps distance-to-water aligned to the source raster rather
than a clipped 64x64 window. The climatology scaling remains
`sigmoid(logit(p) + log(clip(danger / mean_daily_danger, 0.2, 5)))`; it preserves
probabilities below 1e-4 instead of flooring them and flattening rare-cell risk.

On 2026-04-16 at 08:00Z, the newly trained model produced a 64x64 grid ignition
mean of 0.002523 (min 0.000647, max 0.003988); the lower mean follows from the
new monthly cell-event target and is not floored to the former pooled-label
range. The spatial mean is below the former 0.01 threshold, while remaining
finite and below 0.6. The daily danger model remains time-blocked: ROC-AUC 0.8593,
PR-AUC 0.8015, Brier 0.1369, prevalence 0.3438 over 3,275 days.
`ignition_prob` is a calibrated cell-month probability, not a per-timestep
ignition rate. On this grid its absolute values are small (mean 0.002523,
range 0.000647–0.003988 for the run above); preserve them for simulation and use
a burnable-cell relative color stretch in the UI to make spatial contrast visible.

## Fire arrival map

`arrival.py` estimates cumulative burn probability at 1/3/6 hours using
`fireline.sim.engine.run`. Each run perturbs the wind direction by up to 10 degrees
and speed by up to 15 percent. With no explicit ignition cells, one starting cell
per run is sampled from `grid.ignition_prob` over burnable cells; supplied
`(row, col)` cells are fixed across runs. Expected arrival is conditional on a
cell being reached and is infinite when no run reaches it. The capped display
layer substitutes the simulated horizon for infinite arrival times.

Run `python -m fireline.model.arrival --world raw` to write the four rounded
layers under `grid_static.arrival` in `runs/arrival/arrival.json`. On the local
real 64x64 grid, 50 runs over 36 steps completed in 6.70 seconds.

## FIRMS spread check

The ROS-tuned `fireline.sim.engine` was evaluated against the same 10 of 45
available multi-day clusters as the fallback CA, with day-2 observations buffered
by 375 m:

| Simulator | Mean IoU | Mean hit rate |
|---|---:|---:|
| `fireline.sim.engine` | 0.0397 | 0.0648 |
| Fallback CA | 0.0750 | 0.0994 |

Both are weak, and the physics engine scores lower on this sparse in-grid sample.

## Run

```bash
python -m fireline.model.train
python -m pytest -q
```

Training writes the model bundle and detailed comparison table to
`runs/model_artifacts/` and `runs/model_report/`. Use `--max-cells 5000` for a
small smoke training run. No dataset values were sent to external services.

## Known limits

- The year/month table has a very low event prevalence; PR-AUC must be compared
  with its 0.000062 baseline and Brier is close to the constant event-rate score.
- The year/month sample through 2026 includes month coverage through the latest
  FIRMS detection month in that label year.
- History uses exact cell-year presence (not FRP weighting); it is safe from
  same-year leakage but may be noisy because in-grid FIRMS detections are sparse.
- SHAP is not an allowed dependency; importance output is LightGBM gain (or
  absolute standardized logistic coefficients).

---

# THE BLACKOUT / ML worker (`fireline/model/blackout_ml.py`)

Branch `agent/ml`. Owns `fireline/model/blackout_ml.py`,
`fireline/model/test_blackout_ml.py` and this section. Implements the contract
Protocols `SpreadKernel`, `SensorModel`, `Calibrator` from
`fireline/blackout/contract.py`. No new dependencies (numpy, pandas,
scikit-learn, lightgbm). All fits are deterministic (`seed=0`).

## What works

- `SpreadKernel`: logistic regression vs LightGBM on
  `historical_transitions` (11,817 rows after dropping 303 NaN-moisture rows,
  base rate 0.1973, 120 scenario groups, GroupKFold 5 by `scenario_id`).
  Selected by out-of-fold log loss. Calibration candidates (identity, Platt,
  isotonic) are compared with cross-fitted stratified 5-fold log loss; the
  winner is folded into the fast path. `p_ignite` is vectorised and fast.
- `SensorModel`: per-source smoothed histograms (20 bins on [0, 1], Dirichlet
  alpha = 1, floor 1e-4, log density) for `UNBURNT / BURNING / BURNT`, learnt
  on CAL01 only, with per-source reliability weights, age decay (`tau = 6`
  steps = 60 min, half weight at age 6) and conflict down-weighting (same
  cell/step, `|value difference| > 0.35`, scale 0.6). `loglik(packets, now_step)`
  returns `(n, 3)` finite log likelihoods; unknown sources use the pooled
  fallback histogram.
- `Calibrator`: per-target (`TARGETS`) isotonic / Platt / identity with
  stratified CV selection, clipping to `[1e-4, 1 - 1e-4]`, shape-preserving
  `apply`.
- `_dev_load_blackout` is a temporary private loader for the CLI/tests
  (`pct/100`, drop `-999`/negative/out-of-range/NaN, dedupe `packet_id`,
  `C{y*64+x} -> x, y`, km/h -> m/s). The CLI prefers
  `fireline.data.blackout.load_blackout` as soon as it is importable.

## How to run

```bash
python -m fireline.model.blackout_ml --raw C:/ootyhacks/fireline/data/raw_twist
python -m pytest fireline/model/test_blackout_ml.py -q
```

The CLI fits both models, prints the reports and saves
`runs/blackout_models/{spread_kernel.pkl, sensor_model.pkl, report.json}`
(CLI only; `runs/` is gitignored). Full CLI run: ~8.5 s. Test file: 12 tests,
~8 s (includes real-data integration when raw_twist is present).

## SpreadKernel metrics (out-of-fold, GroupKFold by scenario_id)

| Model | AUC | Log loss | Brier |
|---|---:|---:|---:|
| Logistic (5 raw features) | **0.8328** | **0.3709** | **0.1164** |
| LightGBM (400 trees, 7 leaves) | 0.8282 | 0.3752 | 0.1176 |
| Constant base rate 0.1973 | 0.5000 | 0.4966 | 0.1584 |

- Winner: **logistic** (lower CV log loss). A LightGBM `linear_tree` variant was
  also tried in development (log loss 0.3731, still worse than logistic).
- Physics-inspired interactions (`wind*slope`, `fuel*moisture`, squares, etc.)
  were tested and did not improve CV log loss over the additive 5-term model;
  the shipped logistic uses the 5 raw features.
- Raw logistic coefficients: intercept -1.1306, fuel_density +3.0836,
  moisture -5.2035, slope_deg +0.0455 /deg, wind_toward_target_ms +0.1227 /(m/s),
  distance_m -0.0089 /m.
- Calibration CV log loss: identity 0.37093, Platt 0.37101, isotonic 0.37513
  -> identity chosen (the logistic is already calibrated). Chosen OOF:
  AUC 0.8328, log loss 0.3709, Brier 0.1164.
- Reliability (10 quantile bins, predicted -> observed):
  0.010->0.008, 0.025->0.026, 0.042->0.046, 0.066->0.068, 0.098->0.101,
  0.143->0.151, 0.205->0.203, 0.291->0.261, 0.424->0.434, 0.669->0.675
  (n ~1182 per bin).
- Speed: 1,000,000 inputs in ~68 ms = **~14.6M calls/sec** on this machine
  (benchmark on random inputs, mean p 0.0606). If LightGBM wins on a future
  dataset, `p_ignite` uses a degree-2 logistic distillation fast path
  (`p_ignite_exact` keeps the exact GBM).

## SensorModel (CAL01, burnable cells, leave-one-checkpoint-out)

Per-source burning AUC on the held-out checkpoint (age 0, model fitted on the
other 4 checkpoints), pooled over cutoffs 18/30/42/54/66:

| Source | n packets | burning positives | AUC (burning) | NLL (density) | reliability weight |
|---|---:|---:|---:|---:|---:|
| DRONE_A | 505 | 46 | 0.9340 | -0.4118 | 0.928 |
| DRONE_B | 502 | 42 | 0.9027 | -0.1157 | 0.880 |
| SAT_A | 786 | 56 | 0.9107 | -0.3229 | 0.877 |
| GROUND_A | 359 | 24 | 0.9766 | -0.5796 | 0.970 |

Per-checkpoint AUC (burning): cp18 DRONE_A nan (0 burning positives in that
sample), DRONE_B 0.942, SAT_A 0.978, GROUND_A 1.000; cp30 0.979 / 0.819 /
0.958 / 0.983; cp42 0.973 / 0.989 / 0.894 / 0.969; cp54 0.912 / 0.965 /
0.941 / 0.967; cp66 0.854 / 0.942 / 0.869 / 0.984. Pooled per-source AUCs are
at or above the expected 0.85-0.91 band.

- Labels: only CAL01 packets whose `event_step` equals a checkpoint step are
  labelled (2,152 burnable packets across the 5 cutoffs; 168 burning). Packets
  at other steps cannot be labelled exactly from checkpoint-only truth, so they
  are handled at inference by the age-decay factor instead of noisy labels.
- Age decay: `w_age = age / (age + 6)`, `w_eff = reliability * (1 - w_age)`,
  `loglik = w_eff * log_density + (1 - w_eff) * log(1/3)`. Sensitivity on
  held-out cell MAP accuracy: tau=1 0.710, 3 0.709, **6 0.705**, 12 0.700,
  24 0.693, no decay 0.658. tau=6 is a compromise near the accuracy optimum
  that halves a 60-min-old reading's evidence and avoids over-trusting stale
  packets.
- Leave-one-checkpoint-out proof: `fit(data, exclude_cutoffs=(cp,))` never reads
  truth at `cp`; scrambling or zeroing that truth gives bit-identical edges,
  histograms, reliability weights and `loglik` outputs (tested on synthetic and
  real CAL01).
- Conflict down-weighting: default on, but essentially neutral on CAL01
  held-out cell log-likelihood (-3.2299 on vs -3.2270 off) and accuracy
  (0.7053 vs 0.7052); kept for robustness against contradictory packets.

## Conflict finding (CAL01, same cell and event_step)

- DRONE_A vs DRONE_B: 227 overlapping pairs over all steps; 39 strong
  disagreements (`|diff| > 0.35`, 17.2%), mean `|diff|` 0.204. Other pairs:
  40-84 pairs each, 8-17 strong disagreements, mean `|diff|` 0.18-0.25.
- At checkpoint steps where truth exists: 24 A/B pairs, 7 strong disagreements.
  On those 7, DRONE_A agrees with the burning truth 5/7, DRONE_B 3/7
  (both right 1, neither 0). DRONE_A is slightly more reliable on conflicts,
  consistent with its higher reliability weight; sample is small (7 pairs).
- Down-weighting both conflicting packets (scale 0.6) is the safe choice when
  the truth is unknown at inference.

## quality_hint verdict

Correctness = `(value > 0.5) == (state == BURNING)`, CAL01 burnable labeled
packets (n = 2,152, accuracy 0.892). Spearman is between `quality_hint` and
`|value - burning|`; AUC is `quality_hint` for "reading correct"; p is a
2,000-permutation test (seed 0).

| Group | n | Spearman rho | AUC | perm p |
|---|---:|---:|---:|---:|
| DRONE_A | 505 | -0.002 | 0.503 | 0.464 |
| DRONE_B | 502 | -0.118 | 0.639 | 0.0005 |
| SAT_A | 786 | -0.009 | 0.521 | 0.263 |
| GROUND_A | 359 | +0.120 | 0.537 | 0.282 |
| POOLED | 2152 | **-0.015** | **0.558** | 0.002 |

Verdict: **ignore `quality_hint` in the likelihood.** The pooled signal is
weak and driven entirely by DRONE_B (a small but real weak effect); 3 of 4
sources are at chance, and ground truth's positive rho is in the wrong
direction. Using `quality_hint` as a global or DRONE_B-only reliability
multiplier changed held-out accuracy by at most +0.003 while worsening
log-likelihood (e.g. -3.23 -> -3.52 for all sources, -3.29 for DRONE_B only).
`SensorModel.loglik` does not use it; it is reported as a diagnostic only.

## Known gaps

- `Calibrator` is implemented and tested but not fitted by the CLI: its `fit`
  needs raw particle-filter probability maps, which are produced downstream
  (physics/lead). The lead should fit it once on CAL01 raw predictions.
- `SensorModel` labels only exact-checkpoint packets; the other ~90% of packets
  inform the filter only through the age-decayed likelihood.
- DRONE_A has no burning positive at checkpoint 18 in CAL01, so its cp18 AUC is
  undefined (reported as nan).
- Per-source reliability weights use in-sample AUC on the included labelled
  packets (bounded to [0.2, 1.0]); they are a coarse scalar, not a learned
  reliability model.
- `quality_hint` is ignored; if a future dataset gives it strong signal, a
  per-source learned quality slope would need to be added.
- `_dev_load_blackout` is temporary and should be replaced by
  `fireline.data.blackout.load_blackout` once that lands; the CLI already
  prefers it when importable.
