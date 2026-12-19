Read AGENTS.md first. You own fireline/model/. Branch: agent/ml. Input: the feature table from fireline/data/features.py (use a synthetic stand-in with the same columns until it lands).

0. Data: ignition labels = FIRMS VIIRS detections across the wider Nilgiris box (README_DATA.md), gridded to 100 m. Spread benchmark = Kaggle Next Day Wildfire Spread (data/raw/ndws): train a small CNN or gradient-boosted per-pixel model, report F1/IoU on its test split, and use it to check the physics sim.
1. Ignition model: LightGBM classifier, target = cell ignited/burned in historical data. Validate with SPATIAL block cross-validation (8x8 blocks), never random splits. Report ROC-AUC, PR-AUC, Brier score, calibration curve. Calibrate probabilities (isotonic).
2. Spread-risk map: Monte Carlo — run the physics sim from model-weighted ignition points for N seeds, output per-cell probability of burning within 1/3/6 hours. Use fireline.sim.engine.run.
3. Vulnerable regions: combine burn probability x exposure (configurable value layer; default = fuel density and anything flagged as asset in the data). Output top-K zones.
4. Feature importance + SHAP-style summary plot to runs/model_report/.
5. `python -m fireline.model.train` and `predict(grid, weather) -> risk arrays`. Must retrain on a new dataset with no code edits.
Done = tests pass + HANDOFF.md with the metrics table.
