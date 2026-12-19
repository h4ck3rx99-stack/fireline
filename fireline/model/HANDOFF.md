# ML worker handoff — `fireline/model/`

Branch `agent/ml`. Everything is implemented and tested against
`fireline.testworld`; the real wide-box features are not landed yet, so the
loader prefers real processed data when it appears and falls back to the
synthetic stand-in otherwise. No dataset column names appear in this folder —
only canonical `FEATURE_COLUMNS` / `FIRE_COLUMNS` from `contracts.py` and the
model-internal daily canonical names in `loader.py`.

## What works

| File | Role |
|---|---|
| `loader.py` | Switchable loader: `load_training_features`, `load_fires`, `load_daily`, `feature_frame_from_grid`. Real first, testworld fallback. |
| `ignition.py` | Spatial LightGBM classifier on FEATURE_COLUMNS, 8x8-km spatial block CV (80x80 wide cells; 16x16 for the 64x64 stand-in), negative subsampling (ratio logged), isotonic calibration, ROC-AUC / PR-AUC / Brier / reliability curve. |
| `temporal.py` | Daily fire-danger LightGBM from daily weather + FIRMS day labels, **time-blocked** (expanding, never shuffled) CV, `danger_from_weather()` and `scale_factor()` to scale `ignition_prob`. |
| `spread.py` | Monte Carlo burn probability at 1 h / 3 h / 6 h from model-weighted ignition points. Uses `fireline.sim.engine.run` when available; otherwise a self-contained Alexandridis-style fallback CA (clearly labelled in metadata). |
| `report.py` | `vulnerability = burn_prob_6h x value`, greedy non-max-suppressed top-K zones, metrics CSV/JSON, gain-importance CSVs and self-contained SVG "SHAP-style" ranking plots. |
| `bundle.py` | Saves boosters as LightGBM text + calibrated metadata via pickle; loads them back. |
| `inference.py` | `predict(grid, weather) -> RiskMaps` (the `ModelAPI` contract) with a prior-only fallback when no artifact exists. |
| `train.py`, `__init__.py` | One-command training + lazy package API. |
| `test_model.py` | 13 pytest tests covering every module. |

## How to run

```bash
python -m pytest -q                 # 22 passed (9 existing + 13 model)
python -m fireline.model.train      # trains both models, writes artifact + report, ~6 s
python -m fireline.model.loader     # smoke: loader
python -m fireline.model.ignition   # smoke: spatial model
python -m fireline.model.temporal   # smoke: temporal model
python -m fireline.model.spread     # smoke: Monte Carlo maps
python -m fireline.model.report     # smoke: report writer
python -m fireline.model.test_model # pytest for this package

# Inference (replays use this):
from fireline.model import predict
risk = predict(grid, weather_series)   # RiskMaps: ignition_prob, burn_prob_1h/3h/6h,
                                       # vulnerability, top_zones
```

Outputs: `runs/model_artifacts/{bundle.pkl,ignition_lgb.txt,temporal_lgb.txt}`
and `runs/model_report/{metrics.csv,metrics.json,summary.md,*importance.csv,
*importance.svg}` (all under ignored `runs/`).

## Validation metrics (synthetic stand-in, seed 0, full training run)

| Model | Validation scheme | ROC-AUC | PR-AUC | Brier |
|---|---|---:|---:|---:|
| Spatial ignition | 4-fold spatial block CV, OOF 4096 cells, prevalence 0.062 | 0.605 | 0.088 | 0.057 (raw 0.060) |
| Temporal danger | 3 contiguous time blocks, OOF 2173 days, fire-day rate 0.083 | 0.842 | 0.238 | 0.067 |

Negatives subsampled at `neg_per_pos=12` (full data neg/pos ≈ 14.7 on the
stand-in); the exact ratio is logged in `metrics.json -> spatial_ignition.neg_ratio_log`.
`predict` sanity check on `make_grid(0)`: ignition mean 0.103, burn prob mean
0.040 @1 h → 0.825 @6 h, 5 top zones.

**These numbers are on synthetic data, not a claim about real FIRMS skill.**

## Re-running on the new dataset (no code edits)

`train()` calls the loader, which checks, in order:

1. `fireline.data.features.load_wide_features()` (or `data/processed/wide_features.csv`) for the per-cell FEATURE_COLUMNS table;
2. `data/processed/fires.csv` for canonical FIRMS detections (uses `wide_row` / `wide_col`, 375 m footprint buffer, to build labels if the table has no `label` column);
3. `data/processed/daily_weather.csv` for the daily temporal table — needs columns `date,temp_c,rh_pct,vpd_kpa,wind_speed_ms,wind_dir_deg,rain_mm,soil_moisture,days_since_rain,doy_sin,doy_cos,fire_day`;
4. otherwise `fireline.testworld.{make_grid,make_fires,make_features}`.

`predict(grid, ...)` needs the canonical GridState. History layers, if the data
agent attaches them, go in `grid.meta["dist_to_past_fire_m"]` and
`grid.meta["hist_burn_freq"]` (both 64x64 float arrays).

## Known gaps

- **History-feature leakage:** in `testworld.make_features`, `hist_burn_freq`
  and `dist_to_past_fire_m` are derived from the same detections used as the
  label, so they were excluded by default (AUC fell from a misleading 1.000 to
  a realistic 0.605). Re-enable with `train_ignition(..., use_history_features=True)`
  when real *past-only* history is available.
- **Sim not landed:** `fireline.sim.engine` did not exist yet, so spread maps use
  the fallback CA. `spread.load_run_fn()` will switch to the real engine
  automatically once `fireline/sim/engine.py` exists; no code change needed.
- **Train/serve feature mismatch:** history features at prediction time default
  to neutral values unless supplied via `grid.meta`. They are currently excluded
  from the model, which mitigates this.
- **No SHAP dependency:** the "SHAP-style summary plot" is a gain-ranked SVG bar
  chart plus CSV, not true SHAP values (only numpy/pandas/sklearn/lightgbm allowed).
- **Spread check vs FIRMS multi-day clusters** (brief item 0, IoU / hit rate at
  375 m) is not yet implemented — it needs confirmed real clusters; the
  machinery to run it (`sim` + MC maps) is in place.
- **Temporal weather on the stand-in** is synthesized from a deterministic
  seasonal model; real daily weather from 2018 will replace it via the loader.
- `predict` uses a fixed MC seed (default 0) so replays are deterministic.

All random calls take an explicit `seed`; no branch switches, pushes or merges
were performed.
