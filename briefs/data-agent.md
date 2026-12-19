Read AGENTS.md first. You own fireline/data/ and fireline/config/schema.yaml. Branch: agent/data.

Real data now in data/raw (inspected by lead):
- grid_terrain_landcover.csv: 4096 rows (row, col, lat, lon, elevation_m, landcover_class = ESA WorldCover code, frac_wc* = class fractions). Clean, 2068-2423 m, 235 water cells (class 80) = natural firebreak. CRS + origin in grid_meta.json.
- weather_hourly_ooty.csv: Open-Meteo hourly 2024-01-01..2026-06-30, local time = IST (UTC+5:30), wind in km/h, plus gusts, soil moisture 0-7 cm, VPD. No gaps.
- firms/<3 folders>/fire_archive_*.csv + fire_nrt_*.csv (SNPP, NOAA-20, NOAA-21). Archive and NRT overlap; NRT has no `type` column and version "2.0NRT"; times UTC (acq_time HHMM); confidence l/n/h. Wide box lat 11.0-11.8 lon 76.2-77.2. Dedup across files and satellites, keep in_grid flag.
- NDWS/Kaggle: SKIPPED, ignore any reference to it.
Use fireline.testworld for synthetic data in tests and match fireline.contracts (GridState, Weather, FIRE_COLUMNS, FEATURE_COLUMNS) exactly.

Task: turn whatever is in data/raw/ into canonical GridState + Weather series. Our own data is described in README_DATA.md (DEM, WorldCover, Open-Meteo, FIRMS) including the known messiness you must fix and log.
1. EDA script `data/profile.py`: for every file print shape, dtypes, % missing, duplicate rows, unit hints (°F vs °C, km/h vs m/s, % vs 0–1, feet vs metres), coordinate ranges. Save to runs/profile.md.
2. `config/schema.yaml`: maps raw columns to canonical names, with unit and transform per column. All column names live ONLY here.
3. `data/clean.py`: drop exact duplicates, resolve near-duplicate timestamps (mean), unit normalisation, clip impossible values, impute (spatial: nearest-neighbour/IDW; temporal: interpolate then ffill). Log every fix with counts to runs/cleaning_report.json — judges score this.
4. `data/grid.py`: rasterise to 64x64 at 100 m (regrid if source differs), derive slope + aspect from elevation (numpy gradient), wind u/v, resample weather to 10-min steps.
5. `data/features.py`: per-cell feature table for the ML agent (elevation, slope, aspect sin/cos, fuel, moisture, dryness index, wind alignment with upslope, distance to past fires, historical burn frequency).
6. One entry point: `python -m fireline.data.ingest --raw data/raw --out data/processed`. It must work on a dataset with renamed columns by editing schema.yaml only. Prove it with a test that renames columns.
Done = tests pass + HANDOFF.md.
