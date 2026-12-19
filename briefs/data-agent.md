Read AGENTS.md first. You own fireline/data/ and fireline/config/schema.yaml. Branch: agent/data.

Task: turn whatever is in data/raw/ into canonical GridState + Weather series. Our own data is described in README_DATA.md (DEM, WorldCover, Open-Meteo, FIRMS, NDWS) including the known messiness you must fix and log.
1. EDA script `data/profile.py`: for every file print shape, dtypes, % missing, duplicate rows, unit hints (°F vs °C, km/h vs m/s, % vs 0–1, feet vs metres), coordinate ranges. Save to runs/profile.md.
2. `config/schema.yaml`: maps raw columns to canonical names, with unit and transform per column. All column names live ONLY here.
3. `data/clean.py`: drop exact duplicates, resolve near-duplicate timestamps (mean), unit normalisation, clip impossible values, impute (spatial: nearest-neighbour/IDW; temporal: interpolate then ffill). Log every fix with counts to runs/cleaning_report.json — judges score this.
4. `data/grid.py`: rasterise to 64x64 at 100 m (regrid if source differs), derive slope + aspect from elevation (numpy gradient), wind u/v, resample weather to 10-min steps.
5. `data/features.py`: per-cell feature table for the ML agent (elevation, slope, aspect sin/cos, fuel, moisture, dryness index, wind alignment with upslope, distance to past fires, historical burn frequency).
6. One entry point: `python -m fireline.data.ingest --raw data/raw --out data/processed`. It must work on a dataset with renamed columns by editing schema.yaml only. Prove it with a test that renames columns.
Done = tests pass + HANDOFF.md.
