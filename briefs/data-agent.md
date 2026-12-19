Read AGENTS.md first. You own fireline/data/ and fireline/config/schema.yaml. Branch: agent/data.

Real data now in data/raw (inspected by lead):
- grid_terrain_landcover.csv: 4096 rows (row, col, lat, lon, elevation_m, landcover_class = ESA WorldCover code, frac_wc* = class fractions). Clean, 2068-2423 m, 235 water cells (class 80) = natural firebreak. CRS + origin in grid_meta.json.
- weather_hourly_ooty.csv: Open-Meteo hourly 2024-01-01..2026-06-30, local time = IST (UTC+5:30), wind in km/h, plus gusts, soil moisture 0-7 cm, VPD. No gaps.
- firms/<3 folders>/fire_archive_*.csv + fire_nrt_*.csv (SNPP, NOAA-20, NOAA-21). Archive and NRT overlap; NRT has no `type` column and version "2.0NRT"; times UTC (acq_time HHMM); confidence l/n/h. Wide box lat 11.0-11.8 lon 76.2-77.2. Dedup across files and satellites, keep in_grid flag.
- NDWS/Kaggle: SKIPPED, ignore any reference to it.
Use fireline.testworld for synthetic data in tests and match fireline.contracts (GridState, Weather, FIRE_COLUMNS, FEATURE_COLUMNS) exactly.

## Priority 0 (lead decisions, do these FIRST; other workers depend on them)
A. Wide-area terrain for ML training. Write `fireline/data/fetch_wide.py` (reuse fetch_data.py logic: same UTM 43N EPSG:32643, rasterio reproject) for the FULL FIRMS box lat 11.0-11.8, lon 76.2-77.2 at 100 m (~890 x 1090 cells).
   - Copernicus DEM GLO-30: the box spans two 1x1 deg tiles (N11_E076 and N11_E077); mosaic them. Bilinear; fill voids (nodata/<=0) by nearest neighbour and log the count.
   - ESA WorldCover 2021 v200 tile N09E075 covers the box; per 100 m cell keep dominant class + class fractions (as fetch_data.py does).
   - Output `data/raw/wide/wide_terrain.npz` (elevation_m, landcover_class, frac_*, lat, lon, transform, crs) + `data/raw/wide/wide_meta.json`. Add `data/raw/wide/*.npz` to .gitignore if > 50 MB (commit the meta + the fetch script either way).
   - The 64x64 sim grid stays as it is (data/raw/grid_terrain_landcover.csv) and is the simulation area. The wide raster is ONLY for training the ignition model; give the ML agent a loader `load_wide_features(...) -> DataFrame` with the same FEATURE_COLUMNS (row/col index the wide raster) so the same model applies to the 64x64 grid.
B. Weather from 2018. Re-fetch Open-Meteo hourly from 2018-01-01 to the latest available date (same variables, km/h, Asia/Kolkata) into data/raw/weather_hourly_ooty.csv (replace it; record the old range in the cleaning report). Optional: daily weather at a coarse 0.2 deg lattice over the wide box -> data/raw/wide/weather_daily_lattice.csv, if quick.
C. FIRMS cleaning (log EVERY count in runs/cleaning_report.json: raw per file, after each step):
   1. load all 6 CSVs, harmonise columns (NRT has no `type`, version "2.0NRT"), parse acq_date+acq_time (HHMM, UTC) -> time_utc;
   2. drop exact duplicates; 3. dedupe archive vs NRT (prefer archive);
   4. dedupe across satellites: same place within 375 m AND same overpass/day (same UTC date and |dt| <= 90 min) -> keep one (highest confidence, then highest FRP), record which satellites saw it;
   5. drop low-confidence (`l`) detections; 6. optionally drop `type` != 0 (non-vegetation: volcano/static/offshore) and log it.
   Output canonical FIRE_COLUMNS table to data/processed/fires.csv, with in_grid / row / col for the 64x64 grid AND wide_row / wide_col for the wide raster.
Network is ON in your sandbox for the fetches. rasterio/pyproj/requests are allowed ONLY in fetch scripts (never imported by the offline pipeline).

Task: turn whatever is in data/raw/ into canonical GridState + Weather series. Our own data is described in README_DATA.md (DEM, WorldCover, Open-Meteo, FIRMS) including the known messiness you must fix and log.
1. EDA script `data/profile.py`: for every file print shape, dtypes, % missing, duplicate rows, unit hints (°F vs °C, km/h vs m/s, % vs 0–1, feet vs metres), coordinate ranges. Save to runs/profile.md.
2. `config/schema.yaml`: maps raw columns to canonical names, with unit and transform per column. All column names live ONLY here.
3. `data/clean.py`: drop exact duplicates, resolve near-duplicate timestamps (mean), unit normalisation, clip impossible values, impute (spatial: nearest-neighbour/IDW; temporal: interpolate then ffill). Log every fix with counts to runs/cleaning_report.json — judges score this.
4. `data/grid.py`: rasterise to 64x64 at 100 m (regrid if source differs), derive slope + aspect from elevation (numpy gradient), wind u/v, resample weather to 10-min steps.
5. `data/features.py`: per-cell feature table for the ML agent (elevation, slope, aspect sin/cos, fuel, moisture, dryness index, wind alignment with upslope, distance to past fires, historical burn frequency).
6. One entry point: `python -m fireline.data.ingest --raw data/raw --out data/processed`. It must work on a dataset with renamed columns by editing schema.yaml only. Prove it with a test that renames columns.
Done = tests pass + HANDOFF.md.
