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

## THE BLACKOUT — data worker handoff

### Delivered

- `blackout.py` loads the local release into the contract dataclasses and canonical packet columns. It accepts absolute paths and does not write reports from library calls.
- Terrain duplicates resolve by averaging numeric measurements and taking the most common land cover (ties follow `LAND_COVER` order). Elevation converts to metres before aggregation; fuel gaps use the median of valid cells in the same land-cover class. Slope and downslope aspect are derived from the 100 m elevation grid. The recorded coordinates are `x_m=x*100`, `y_m=y*100` (origin-aligned), not `+50` cell-centre coordinates.
- Packet duplicates resolve to one row per ID. Exact duplicates keep the first row; conflicting thermal IDs use highest `quality_hint`, weather IDs use the most complete row, with input order as tie-breaker. The real release has no conflicting packet-ID groups.
- Weather speeds convert from km/h to m/s. Invalid wind bearings become NaN; weather fields that are absent or invalid remain NaN. Humidity above 100% is clipped. Thermal percentages convert to fractions, invalid readings are dropped, and valid values above 1 are clipped.
- `wind_field` chooses each station's latest event by the requested step from the supplied rows, interpolates values with inverse-square-distance weighting, and averages directions as vectors. It caches by input frame and step. Climatology is used when no usable packet value exists for a field; the stated assumption is a 12:00 local scenario start, advancing ten minutes per step.
- CLI: `python -m fireline.data.blackout --raw <dir>` prints the report and writes `runs/blackout_cleaning_report.json`.

### Cleaning counts from the local release

| Input / fix | Count |
| --- | ---: |
| Terrain duplicate rows removed (exact / conflicting groups) | 90 (90 / 0) |
| Terrain elevations converted from feet to metres | 186 |
| Terrain `fuel_density=-999` occurrences; unique cells imputed | 71; 70 |
| Terrain missing `fuel_moisture` occurrences; unique cells imputed | 134; 130 |
| Terrain rock cells set non-burnable | 206 |
| Terrain coordinate rows matching `x_m=x*100`, `y_m=y*100` | 4,186 / 4,186 |
| Thermal duplicate rows removed (exact / conflicting groups) | 1,354 (1,354 / 0) |
| Thermal percentage readings converted to fractions | 27,162 |
| Thermal dropped: `-999` / other negative / NaN | 2,049 / 356 / 1,923 |
| Thermal values above 1 clipped | 684 |
| Thermal retained rows | 54,851 |
| Weather duplicate rows removed (exact / conflicting groups) | 171 (171 / 0) |
| Weather speeds converted from km/h to m/s | 1,972 |
| Weather `-999`: speed / direction / temperature / humidity | 52 / 57 / 56 / 61 |
| Weather invalid directions set NaN (outside `[0,360)`) | 129 |
| Weather negative speed / humidity set NaN | 44 / 40 |
| Weather humidity above 100% clipped | 55 |
| Weather rows retained | 3,916 |
| Climatology duplicate rows removed (exact / conflicting groups) | 35 (35 / 0) |
| Climatology speeds converted from km/h to m/s / missing speeds retained as NaN | 815 / 75 |
| Historical transition rows dropped for NaN | 303 |
| CAL01 truth rows / resources loaded | 20,480 / 6 |

### Packet latency and wind shifts

Latency is `available_step - event_step` in ten-minute steps. Thermal packet latency over all four sources: p50 2, p90 6, p99 12, max 12 (n=60,533). Weather packet latency over all stations: p50 1, p90 5, p99 12, max 12 (n=4,087). Per-source thermal p50/p90/max: DRONE_A 2/6/12, DRONE_B 2/6/12, GROUND_A 2/6/12, SAT_A 2/6/12.

Weather station latency is listed as `p50/p90/max` steps for each station:

```text
S00 2/8/12; S01 1/5/12; S02 2/8/12; S03 1/8/12; S04 1/5/12; S05 1/7.1/12; S06 2/5/12; S07 1/5/12; S08 1/8/12; S09 1/5/12; S10 2/6.2/12; S11 2/5/12; S12 2/8/12; S13 1/5/8; S14 1/7.9/12; S15 1/5/8
S16 2/5/8; S17 1/3.8/12; S18 1/3/12; S19 1/5/12; S20 1/8/12; S21 2/8/12; S22 1/5/12; S23 1/5/12; S24 1/7.2/12; S25 1/3.9/8; S26 2/8/12; S27 1/5/8; S28 1/2/12; S29 1/5/12; S30 1/5/12; S31 2/5.6/12
S32 1/8/12; S33 1/5/12; S34 2/5/12; S35 1/3/12; S36 1/6.2/12; S37 2/5/8; S38 2/5/12; S39 1/5/12; S40 1/5/12; S41 1/5/12; S42 1/3/12; S43 1/8/12; S44 0.5/8/12; S45 1.5/6.5/12; S46 2/6.5/12; S47 1/5/12
S48 1/8/8; S49 1/5/8; S50 1/8/12; S51 1/8/12; S52 1/5/8; S53 1/5/12; S54 1/8/12; S55 1/8/12; S56 1/5/12; S57 2/8/12; S58 1/5.9/12; S59 1/6.8/12; S60 1/5.3/12; S61 2/8/12; S62 1/5/12; S63 1/3/12
```

Wind-shift brackets use the circular mean of each station's latest **arrived** packet direction, sampled at six-step intervals; bearings are meteorological “from” directions:

| Scenario | First shift | Second shift |
| --- | --- | --- |
| CAL01 | steps 18–30: about 73° ENE to 165° SSE | steps 42–54: about 194° SSW to 31° NNE |
| BLIND01 | steps 24–30: about 80° E to 208° SSW | steps 48–54: about 246° WSW to 158° SSE |
| BLIND02 | steps 18–30: about 80° E to 338° NNW | steps 42–48: about 335° NNW to 182° S |

### Verification and gaps

- `pytest -q fireline/data/test_blackout.py`: **9 passed in 8.12 s**. Tests cover canonical columns, conversions/dedupe counts including deterministic conflict resolution, terrain fill and rock mask, cell IDs, loader no-write behavior, every real checkpoint's `available()` cutoff, a future-packet poison/deletion equality check, circular wind averaging, and climatology fallback.
- CLI against the local raw bundle completed in **under 20 s** and wrote `runs/blackout_cleaning_report.json`.
- The packet release has zero conflicting duplicate-ID groups, so quality/completeness conflict tie-breaks are implemented but not exercised by real rows. The 12:00 scenario start is an explicit fallback assumption because the tabular bundle does not specify a start clock hour.
