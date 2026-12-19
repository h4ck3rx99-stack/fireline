# Data worker handoff

## Delivered

- `fireline/config/schema.yaml` maps the raw terrain, weather, and FIRMS columns and records units and transforms. The file is JSON syntax within the YAML format so the offline pipeline reads it with the Python standard library.
- `fetch_wide.py` fetches both Copernicus DEM tiles and the ESA WorldCover tile, reprojects to EPSG:32643 at 100 m, fills invalid DEM cells with nearest neighbours, and saves `data/raw/wide/wide_terrain.npz` plus its metadata. Current raster: 892 x 1,097 cells; 3,902 DEM voids filled; compressed NPZ is about 9 MB.
- `fetch_weather.py` refreshed the Open-Meteo hourly file from 2018-01-01 through 2026-12-19. It records the old and new ranges in `runs/cleaning_report.json`.
- `clean.py` converts all six FIRMS exports to the shared fire columns, prefers archive records over matching NRT records, clusters cross-satellite detections within 375 m and 90 minutes, filters low confidence and non-vegetation detections, and records counts for every stage. Current raw count: 13,718; canonical output: 7,463 rows, of which 145 map to the 64 x 64 simulation grid.
- `grid.py` loads the canonical 64 x 64 `GridState`, derives slope/aspect, estimates dead-fuel moisture from Simard (1968) EMC normalized by 30% extinction moisture, and offers the all-year Feb-Apr 12:00-16:00 IST median or an explicit `at_utc` condition. Rain in the preceding 24 hours blends moisture toward saturation at 10 mm; aspect adjusts sloped cells by up to ±10%, with water held at 1.0. It normalizes units and timestamps, resamples hourly weather to ten-minute steps, and emits wind u/v components.
- `features.py` builds the shared `FEATURE_COLUMNS` for the simulation grid, carries `soil_moisture` as its own extra feature, and exposes `load_wide_features(...)` for the wide training raster.
- `ingest.py` writes `data/processed/grid.npz`, `weather_10min.csv`, `fires.csv`, and `features.csv`. The real-data run produced 471,595 weather steps and 4,096 grid feature rows.
- `clean.py` applies canonical-column transforms from `schema.yaml` consistently to weather, terrain, and FIRMS data. Supported conversions include Fahrenheit/Kelvin, percent/fraction, common wind units, generic multiply/divide factors, clipping, wrapping, integer rounding, trimming, and nonnegative enforcement. Unknown transform names fail with the table and column in the error. Weather time is localized using the schema timezone (Asia/Kolkata by default) and then converted to UTC; suspicious post-conversion temperature or wind ranges are reported as unit warnings.
- Terrain duplicate rows are removed or aggregated per cell (numeric mean, landcover mode), then reindexed to the complete 64 x 64 lattice. Missing elevation uses inverse-distance weighting of up to eight valid neighbours; landcover and fractions use nearest-neighbour fill; missing lat/lon are fitted from the row/column geometry. Inputs with more than 30% missing cells or field values fail with a coverage error. The cleaning report records removed rows, imputed cells, and field-level counts.
- Terrain fractions can use an explicit canonical-to-raw `fraction_columns` mapping, including unrelated raw header names. `fractions_prefix` remains as a fallback for datasets without that mapping.
- Every cleaning report records the transform, row count, and changed-value count per canonical column. The latest real-data report is in `runs/cleaning_report.json`.
- Simulation library calls (`load_world`, `load_weather`, and cleaners by default) do not write reports. The ingest pipeline owns report updates; writes use same-directory temporary files plus atomic replacement, and missing or malformed reports are treated as empty.
- `profile.py` writes per-file shape, dtypes, missingness, duplicate counts, min/median/max and a unit hint for every numeric column, plus likely schema table and canonical-column matches based on header similarity and value ranges, to `runs/profile.md`.

## Run

Fetch network sources when needed:

```powershell
python -m fireline.data.fetch_wide
python -m fireline.data.fetch_weather
```

Run the offline pipeline on the current raw files:

```powershell
python -m fireline.data.ingest --raw data/raw --out data/processed
python -m fireline.data.profile --raw data/raw --out runs/profile.md
```

The pipeline only requires the project’s NumPy, pandas, and scikit-learn dependencies. The fetch scripts additionally require requests, rasterio, and pyproj. Use each fetch script’s `--smoke` option for a no-network smoke run.

## Verification

- `FIRELINE_OFFLINE=1 python -m pytest -q`: **192 passed** (run through `uv` with Python 3.12 because this worktree has no standalone `python` command; upstream FastAPI and scikit-learn deprecation warnings).
- `fireline/data` tests: **20 passed**, including concurrent world loads during atomic report rewrites and missing/invalid report handling.
- Real-data ingest completed successfully.
- `tools/make_fake_twist.py --dst data/raw_twist` rehearsal ingested successfully with a temporary schema generated from `RENAMES.json`: 410 terrain cells imputed and 184 duplicate terrain rows removed; elevation MAE against the clean grid was 0.53 m, and ten-minute weather temperature MAE was 0.037 C.
- Real-data cleaning report lists transforms and counts for each of 16 terrain, 9 weather, and 9 FIRMS canonical columns.
- The end-to-end test renames terrain, weather, and FIRMS headers and passes the renamed schema file, without changing pipeline code.
- Ingest, profile, and fetcher smoke entry points completed successfully.
- Current real-data default fuel moisture is 0.259 median (0.233-0.285 across burnable cells), from median Feb-Apr 12:00-16:00 IST conditions (20.7°C, 41% RH, 0 mm 24-hour rain). The former all-year volumetric soil-moisture median remains a separate feature (0.373).

## Known gaps and assumptions

- Weather and soil moisture are a single Ooty point series; soil moisture remains separate from physical fuel moisture. The wide feature loader defaults both moisture features to 0.3 unless a caller supplies values.
- `load_wide_features` builds the training table in memory. The one-command ingest writes the 64 x 64 feature table but does not materialize the roughly million-row wide table to disk.
- Archive/NRT same-satellite matches use the same UTC date and minute plus coordinates rounded to four decimal places; cross-satellite matches use the specified 375 m / 90-minute rule.
- NRT rows have no type field and default to type 0 so they remain eligible; archive rows with nonzero type are removed and counted.
- The optional coarse wide-area daily weather lattice was not fetched.
