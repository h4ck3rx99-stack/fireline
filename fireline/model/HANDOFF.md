# ML worker handoff — `fireline/model/` (real data, label + scaling fixes)

Branch `agent/ml`, main merged in (ROS-tuned `fireline.sim.engine` now available).
`fireline/data` is read-only for this worker. Results are from the actual run,
seed 0, on the real wide raster and cleaned FIRMS table.

## What works

| File | Role |
|---|---|
| `loader.py` | Real wide features via `fireline.data.features.load_wide_features`; label modes `cell` (default, 100 m cell containing the detection centre), `3x3` (dilation), `375m` (old footprint); real daily table from `weather_10min.csv` + `fires.csv`; testworld fallback. |
| `ignition.py` | LightGBM spatial ignition model, **8x8 km block CV** (80x80 cells, 4 folds), negative subsampling, isotonic calibration; plus a logistic-regression baseline on fuel density, slope, elevation, and distance to water under the same CV. |
| `temporal.py` | Daily fire-danger LightGBM, **time-blocked CV**, with `mean_daily_danger` climatology for danger scaling. |
| `bundle.py` | `predict` scaling now applied in **log-odds**: `sigmoid(logit(p) + log(clip(danger/climatology, 0.2, 5)))`. |
| `spread.py` / `spread_check.py` | MC burn maps and FIRMS multi-day evaluation; the spread check scores **both** `fireline.sim.engine` and the fallback CA on the same clusters. |
| `apply.py` | Real 64x64 GridState + WeatherSeries → `predict()` → `runs/model_report/real_predict.json`. |
| `report.py`, `inference.py`, `train.py`, `test_model.py` | Side-by-side label/model metrics table, gain-importance SVG/CSV, persistence, one-command train, and model tests. |

## How to run

```bash
python -m pytest -q                    # 81 passed
python -m fireline.model.train         # both label variants + baselines + temporal, writes runs/model_artifacts + runs/model_report
python -m fireline.model.apply         # apply to real grid → runs/model_report/real_predict.json
python -m fireline.model.spread_check  # real sim vs fallback on FIRMS clusters
python -m fireline.model.train --single-label --label-mode 3x3   # choose the served variant
```

The default served model is `lightgbm[cell]` (`--label-mode 3x3` switches it).
Training both variants on the full ~1 M-cell raster takes a few minutes; smoke
use `--max-cells 5000`.

## REAL metrics — label variants and baselines side by side (seed 0, 4-fold 8x8 km spatial block CV)

| Label / model | Prevalence | Positives / Negatives | ROC-AUC | PR-AUC | Brier |
|---|---:|---:|---:|---:|---:|
| **100 m centre cell: LightGBM (served default)** | 0.007403 | 7,244 / 971,280 | 0.6366 | **0.01176** | **0.007335** |
| 100 m centre cell: logistic baseline (fuel, slope, elevation, dist-to-water) | 0.007403 | 7,244 / 971,280 | **0.6412** | 0.01156 | 0.007340 |
| 3x3 dilation: LightGBM | 0.054762 | 53,586 / 924,938 | 0.6320 | **0.08270** | **0.05114** |
| 3x3 dilation: logistic baseline (fuel, slope, elevation, dist-to-water) | 0.054762 | 53,586 / 924,938 | **0.6341** | 0.08169 | 0.05132 |
| Temporal danger (time-blocked, 3 folds) | 0.343817 | 1,126 fire days / 2,149 non-fire days | 0.8593 | 0.8015 | 0.1369 |

The full-data rerun wrote detailed metrics and feature reports under the selected
report directory; the standard `runs/model_report/` outputs refresh on the next
default training run.

**Honest reading:** the default label is the single 100 m cell containing each
detection centre. Its prevalence is 0.7403%; the requested 3x3 dilation is 5.4762%.
The old 375 m footprint label had 24.6% prevalence and is no longer the default.
The four-feature logistic baseline slightly exceeds LightGBM ROC-AUC on both
label variants. LightGBM has marginally higher PR-AUC and near-identical Brier,
so these results do not demonstrate a meaningful overall LightGBM lift. Read
PR-AUC against each label's own prevalence. Temporal scores remain largely a
seasonal signal. History features stay excluded from ignition training because
they are derived from the same detections used as labels.

## Saturation fix

Climatology `mean_daily_danger = 0.343453` (mean predicted danger over training
days). On 2026-04-16, predicted danger = 0.881423, so the factor is 2.56636,
clipped to [0.2, 5] and applied as `sigmoid(logit(p) + log(factor))`. On the
real 64x64 grid the model output mean is **0.03615** (min 0.01113, max 0.04211),
inside (0.01, 0.6); the old multiplicative scaling produced 0.936. The integration
test asserts the required range for a typical fire-season day.

## Real-grid application (2026-04-16T08:00Z, 36 steps, 8 MC seeds, real sim)

64x64 grid, 3,850 burnable cells: `ignition_prob` mean 0.03615; burn probability
mean 0.0039 @1 h, 0.0193 @3 h, 0.0429 @6 h (max 0.375); 5 vulnerability zones.
Output: `runs/model_report/real_predict.json`.

## FIRMS spread check — real sim vs fallback (same 45 clusters, top 10 evaluated)

145 in-grid detections, 7,463 total; association radius 10 cells, <=1-day gap;
day-2 cells buffered by 375 m (4 cells); 144 sim steps.

| Simulator | Mean IoU | Mean hit rate |
|---|---:|---:|
| **`fireline.sim.engine` (ROS-tuned, primary)** | **0.0397** | **0.0648** |
| `model.fallback_ca` (stand-in comparison) | 0.0750 | 0.0994 |

Both are weak — sparse in-grid FIRMS, overpass gaps, point-footprint mismatch —
and the real physics engine is *worse* here than the toy CA; this is reported
rather than hidden. These are means over 10 of the 45 found clusters, evaluated
with both simulators on the same 375 m buffered observation targets. Output:
`runs/model_report/spread_check.json`.

## Known gaps

- Spatial model weak (AUC ~0.63); the four-feature logistic baseline matches or
  slightly exceeds its ROC-AUC. No claim of operational ignition skill.
- History features (`dist_to_past_fire_m`, `hist_burn_freq`) excluded for leakage;
  re-enable only if computed strictly before the label detections.
- SHAP is not an allowed dependency; importance is a gain-based SVG ranking.
- 375 m buffering kept only as a comparison variant; the served label is the
  detection-centre cell.
- No branch switches, pushes or merges were made by this worker.
