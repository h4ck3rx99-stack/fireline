# ML worker handoff — `fireline/model/` (REAL DATA)

Branch `agent/ml`, main merged in. `fireline/data` is read-only for this worker.
The loader now uses the real wide raster, cleaned FIRMS detections and the real
10-minute weather series. Results below are from the actual run, seed 0.

## What works

| File | Role |
|---|---|
| `loader.py` | Real wide features via `fireline.data.features.load_wide_features(...)`; buffered FIRMS labels from `wide_row`/`wide_col`; real daily table built from `data/processed/weather_10min.csv` + `fires.csv`; testworld fallback retained for tests. |
| `ignition.py` | LightGBM spatial ignition model on all 978,524 wide cells, **8x8 km spatial block CV** (80x80 cells, 4 folds, 168 blocks), negative subsampling, isotonic calibration, ROC-AUC / PR-AUC / Brier / reliability curve. |
| `temporal.py` | Daily fire-danger LightGBM, **time-blocked CV** (3 contiguous expanding folds, never shuffled), danger-from-weather scaling of `ignition_prob`. |
| `spread.py` | Monte Carlo 1/3/6 h burn maps via `fireline.sim.engine.run` when available, otherwise an explicitly labelled fallback CA. |
| `apply.py` | Loads the real 64x64 GridState + WeatherSeries from `data/processed/` and runs `predict()`; writes `runs/model_report/real_predict.json`. |
| `spread_check.py` | FIRMS multi-day cluster seed/day-2 evaluation at 375 m (IoU, hit rate); writes `runs/model_report/spread_check.json`. |
| `report.py`, `bundle.py`, `inference.py`, `train.py`, `test_model.py` | Vulnerability zones, gain-importance SVG/CSV reports, persistence, `predict(grid, weather) -> RiskMaps`, one-command training, 18 model tests. |

## How to run

```bash
python -m pytest -q                    # 35 passed (17 existing + 18 model)
python -m fireline.model.train         # full real-data train, ~57 s, writes runs/model_artifacts + runs/model_report
python -m fireline.model.apply         # apply to real grid, write runs/model_report/real_predict.json
python -m fireline.model.spread_check  # FIRMS multi-day spread check
python -m fireline.model.loader        # loader smoke
python -m fireline.model.{ignition,temporal,spread,report,test_model}
```

## REAL validation metrics (seed 0, full training run)

| Model | Validation | ROC-AUC | PR-AUC | Brier | Positives |
|---|---|---:|---:|---:|---:|
| Spatial ignition (wide box) | 4-fold spatial block CV, OOF 978,524 cells, prevalence 0.246 | **0.607** | **0.315** | **0.180** (raw 0.182) | **240,296** ignited cells (738,228 negatives) |
| Temporal fire danger | 3 time-blocked folds, OOF 2,293 days | **0.859** | **0.802** | **0.137** | **1,126** fire days of 3,275 (rate 0.344) |

Full figures: `runs/model_report/metrics.json` / `metrics.csv`.

**Honest reading:** the spatial ignition model is weak. ROC-AUC 0.607 is only
moderately better than chance; PR-AUC 0.315 against a 0.246 positive rate is a
small lift, and Brier 0.180 is barely better than predicting the base rate. The
buffered 375 m label makes ~25% of wide cells positive, and FIRMS detections are
heavily clustered, so the task is noisy. The temporal model looks much stronger,
but its fire-day label is largely a seasonal signal (doy and dry-season weather);
it should not be read as a causal forecast skill. The two history features were
kept OUT of the ignition model because they are derived from the same detections
used as labels (target leakage); enabling them would inflate these numbers.

Negatives were subsampled at `neg_per_pos=12`; with 240k positives that keeps
essentially all 738k negatives. Predictions are isotonic-calibrated on the
out-of-block folds (representative prevalence), so no extra prior correction is
applied.

## Real-grid application (`python -m fireline.model.apply`)

Scenario start 2026-04-16T08:00Z (a real FIRMS fire day), 36 x 10-min steps,
8 MC seeds, fallback CA. Grid 64x64, 3,850 burnable cells:
raw ignition mean 0.374; after temporal scaling (danger 0.881, factor capped at
2.5) `ignition_prob` mean 0.936 — **note the saturation**; burn probability mean
0.0025 @1 h, 0.0030 @3 h, 0.0993 @6 h (max 0.5); 5 vulnerability zones.
Output: `runs/model_report/real_predict.json`.

## FIRMS spread check (`python -m fireline.model.spread_check`)

7,463 cleaned detections, 145 inside the 64x64 grid. With a 10-cell (1 km)
association radius and <=1-day gap, **45** day-1/day-2 pairs were found; the top
10 were evaluated (seed day-1 pixels, 144 sim steps, day-2 cells buffered by
375 m / 4 cells):

| Measure | Value |
|---|---:|
| Mean IoU (simulated vs observed day-2) | **0.075** |
| Mean hit rate (observed cells reproduced by sim) | **0.099** |
| Sim source | `model.fallback_ca` (real `fireline.sim.engine` still absent) |

This is weak, as expected: only 145 in-grid detections over 2018-2026, FIRMS
overpass gaps, a 375 m point footprint on 100 m cells, and an unvalidated
fallback spread model. It is reported rather than hidden; re-run automatically
with the real physics engine once `fireline/sim/engine.py` lands.

## Data contract used (no code edits on the next dataset)

- Wide features: `fireline.data.features.load_wide_features(fires, wide_path)` at
  `data/raw/wide/wide_terrain.npz` — returns FEATURE_COLUMNS + `label`.
- Fires: `data/processed/fires.csv` — FIRE_COLUMNS plus `wide_row`/`wide_col`;
  labels are rebuilt here with a 4-cell (375 m) buffer around every detection.
- Weather: `data/processed/weather_10min.csv` aggregated to UTC days; `fire_day`
  = any detection that day. No `daily_weather.csv` is required.
- Inference: canonical GridState (history layers optionally in `grid.meta`).

## Known gaps

- Spatial model weak (AUC 0.607); no claim of operational ignition skill.
- `fireline.sim.engine` is still missing, so both MC maps and the spread check
  use the fallback CA; it switches over automatically when the sim lands.
- History features (`dist_to_past_fire_m`, `hist_burn_freq`) excluded by default
  for leakage; re-enable with `use_history_features=True` only if they are
  computed from a period strictly before the label detections.
- Temporal danger saturates `ignition_prob` on high-danger days via the 2.5 cap.
- SHAP is not an allowed dependency; importance is a gain-based SVG ranking.
- 375 m buffering is a fixed 4-cell radius; no uncertainty sweep was done.
- No branch switches, pushes or merges were made by this worker.
