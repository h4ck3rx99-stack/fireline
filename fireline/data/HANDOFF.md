# Data worker handoff

## Delivered

- `fireline/config/schema.yaml` maps the raw terrain, weather, and FIRMS columns and records units and transforms. The file is JSON syntax within the YAML format so the offline pipeline reads it with the Python standard library.
- `fetch_wide.py` fetches both Copernicus DEM tiles and the ESA WorldCover tile, reprojects to EPSG:32643 at 100 m, fills invalid DEM cells with nearest neighbours, and saves `data/raw/wide/wide_terrain.npz` plus its metadata. Current raster: 892 x 1,097 cells; 3,902 DEM voids filled; compressed NPZ is about 9 MB.
- `fetch_weather.py` refreshed the Open-Meteo hourly file from 2018-01-01 through 2026-12-19. It records the old and new ranges in `runs/cleaning_report.json`.
- `clean.py` converts all six FIRMS exports to the shared fire columns, prefers archive records over matching NRT records, clusters cross-satellite detections within 375 m and 90 minutes, filters low confidence and non-vegetation detections, and records counts for every stage. Current raw count: 13,718; canonical output: 7,463 rows, of which 145 map to the 64 x 64 simulation grid.
- `grid.py` loads the canonical 64 x 64 `GridState`, derives slope/aspect, estimates dead-fuel moisture from Simard (1968) EMC normalized by 30% extinction moisture, and offers the all-year Feb-Apr 12:00-16:00 IST median or an explicit `at_utc` condition. Rain in the preceding 24 hours blends moisture toward saturation at 10 mm; aspect adjusts sloped cells by up to ±10%, with water held at 1.0. It normalizes units and timestamps, resamples hourly weather to ten-minute steps, and emits wind u/v components.
- `features.py` builds the shared `FEATURE_COLUMNS` for the simulation grid, carries `soil_moisture` as its own extra feature, and exposes `load_wide_features(...)` for the wide training raster.
- `ingest.py` writes `data/processed/grid.npz`, `weather_10min.csv`, `fires.csv`, and `features.csv`. The real-data run produced 471,595 weather steps and 4,096 grid feature rows.
- `profile.py` writes per-file shape, dtypes, missingness, duplicate counts, unit hints, and coordinate ranges to `runs/profile.md`.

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

- `python -m pytest -q`: **19 passed** (run through `uv` with Python 3.12 because this worktree has no standalone `python` command).
- Real-data ingest completed successfully.
- The end-to-end test renames terrain, weather, and FIRMS headers and passes the renamed schema file, without changing pipeline code.
- Ingest, profile, and fetcher smoke entry points completed successfully.
- Current real-data default fuel moisture is 0.259 median (0.233-0.285 across burnable cells), from median Feb-Apr 12:00-16:00 IST conditions (20.7°C, 41% RH, 0 mm 24-hour rain). The former all-year volumetric soil-moisture median remains a separate feature (0.373).

## Known gaps and assumptions

- Weather and soil moisture are a single Ooty point series; soil moisture remains separate from physical fuel moisture. The wide feature loader defaults both moisture features to 0.3 unless a caller supplies values.
- `load_wide_features` builds the training table in memory. The one-command ingest writes the 64 x 64 feature table but does not materialize the roughly million-row wide table to disk.
- Archive/NRT same-satellite matches use the same UTC date and minute plus coordinates rounded to four decimal places; cross-satellite matches use the specified 375 m / 90-minute rule.
- NRT rows have no type field and default to type 0 so they remain eligible; archive rows with nonzero type are removed and counted.
- The optional coarse wide-area daily weather lattice was not fetched.
