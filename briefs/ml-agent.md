Read AGENTS.md first. You own fireline/model/. Branch: agent/ml. Input: the feature table from fireline/data/features.py (use a synthetic stand-in with the same columns until it lands).

0. Data (DECISION: NDWS/Kaggle is SKIPPED; do not download or reference it). Validate on NASA FIRMS only.
   Facts: FIRMS VIIRS (SNPP/N20/N21), box lat 11.0-11.8 lon 76.2-77.2, 2018-2026, ~13.7k detections (~70% after dedup),
   only ~271 fall inside our 6.4 km grid. Hourly weather exists only for 2024-01..2026-06. Get detections via
   fireline.data (canonical FIRE_COLUMNS in contracts.py) or fireline.testworld.make_fires until data lands.
   Two models, both FIRMS-labelled:
   a) Spatial ignition model on the 64x64 grid (step 1): label = cell has >=1 detection (any year, conf >= nominal),
      buffered by the 375 m footprint. Small positive count: say so, use class weights, report it honestly.
   b) Temporal fire-danger model: one row per day 2024-2026, target = any FIRMS detection in the wider box that day,
      features = daily weather (temp, RH, VPD, wind, rain, soil moisture, days since rain). Validate with
      time-blocked CV (train on earlier months, test on the next season), never shuffled. Its output scales
      ignition_prob for the scenario date.
   Spread check (replaces NDWS): pick FIRMS multi-day clusters inside/near the grid, seed the sim at day-1 pixels,
   compare simulated vs observed day-2 pixels at 375 m (IoU / hit rate). Report it, even if weak.
1. Ignition model: LightGBM classifier, target = cell ignited/burned in historical data. Validate with SPATIAL block cross-validation (8x8 blocks), never random splits. Report ROC-AUC, PR-AUC, Brier score, calibration curve. Calibrate probabilities (isotonic).
2. Spread-risk map: Monte Carlo — run the physics sim from model-weighted ignition points for N seeds, output per-cell probability of burning within 1/3/6 hours. Use fireline.sim.engine.run.
3. Vulnerable regions: combine burn probability x exposure (configurable value layer; default = fuel density and anything flagged as asset in the data). Output top-K zones.
4. Feature importance + SHAP-style summary plot to runs/model_report/.
5. `python -m fireline.model.train` and `predict(grid, weather) -> risk arrays`. Must retrain on a new dataset with no code edits.
Done = tests pass + HANDOFF.md with the metrics table.
