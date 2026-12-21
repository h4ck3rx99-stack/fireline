# BLACKOUT / DATA worker (read briefs/blackout-common.md first)

You own ONLY fireline/data/blackout.py, fireline/data/test_blackout.py and a new section in
fireline/data/HANDOFF.md.

1. `load_blackout(raw_dir="data/raw_twist") -> BlackoutData` (contract dataclasses; exact column
   names THERMAL_COLS / WEATHER_COLS). Accept absolute paths. Fix and COUNT every issue in
   `cleaning_report` (one key per fix, with counts):
   - terrain.csv: 4186 rows for 4096 cells (90 duplicate rows: decide how to resolve conflicting
     dupes and report); 186 elevations in ft -> m; fuel_density -999 x71, fuel_moisture NaN x134 ->
     impute (e.g. neighbour median within the same land_cover); land_cover forest/grass/shrub/rock
     -> int index into contract LAND_COVER, rock non-burnable. slope_deg / aspect_deg from
     elevation (100 m). Check whether x_m = x*100 or x*100+50 and say so.
   - thermal_packets.csv: fraction vs pct (pct/100); 1,354 duplicate packet_ids (report exact vs
     conflicting); -999 / negative / NaN values (drop, count each); values > 1 after normalising
     (clip or drop; document). Keep quality_hint as is. x, y from cell_id.
   - weather_packets.csv: km/h vs m/s -> m/s; wind_from_deg outside [0, 360) (e.g. 400) -> NaN;
     NaNs; duplicates. humidity_pct -> rh_pct. core_reference/weather.csv -> climatology, same
     cleaning.
   - calibration_truth.csv -> truth with x, y; scenario_catalog ignition cell -> ignition_xy;
     resources.csv -> list[Resource]; historical_transitions.csv: drop/report NaN rows.
   Library loads must NOT write files (we had a concurrency bug). Only the CLI writes
   runs/blackout_cleaning_report.json.
2. `wind_field(weather_available, step) -> WindField`: per station take its latest packet with
   event_step <= step among the rows given (caller already applied available()); skip NaN fields
   per variable; IDW (power 2) onto the 64x64 cell centres; average directions as vectors. If no
   packet yet, fall back to climatology for that hour (state the assumed scenario start hour) or a
   documented default. Must be fast (called ~80 times per particle-filter run; cache per step).
3. NO-LEAKAGE TEST: a test that fails if any packet with available_step > cutoff can reach a
   consumer: (a) `available()` on the real data at every checkpoint returns no later packets for
   both thermal and weather; (b) `wind_field` built from available(weather, s, c) is identical
   when all later packets are deleted vs. replaced with garbage values (poison test).
4. Other tests: unit conversions, dedupe counts, no -999/NaN left in terrain, rock not burnable,
   wind direction wraparound (350 deg & 10 deg -> ~0 deg), cell-id mapping.
   CLI: `python -m fireline.data.blackout --raw <dir>` prints the report and writes the JSON.
5. HANDOFF: the cleaning counts table; per-scenario timing and directions of the 2 wind shifts
   seen in packets (e.g. BLIND02 ~72 -> ~316 -> ~171 deg); latency distribution per source.
