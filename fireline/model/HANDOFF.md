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
