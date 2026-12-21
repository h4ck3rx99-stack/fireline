# DESIGN_HANDOFF — web/ visual redesign (agent/design)

Scope: `web/` only. No backend, API or contract changes. `npm run build` passes; `FIRELINE_OFFLINE=1 python -m pytest -q` = 120 passed.

## What changed
- Rewrote the UI as a control-room console per `briefs/design-agent.md`. Palette, 8 px grid, 12/14/20/32 px sizes, system fonts, no gradients/emoji, fire glow is the only shadow.
- Tabs (hash-routed, addressable): `#live`, `#compare`, `#results`, `#quality`. Optional hash params for demos/screenshots: `?t=<frame>&scenario=<id>&weather=steady|wind_shift&risk=1&play=1`.
- Top bar (48 px): brand, scenario select (incl. wind-shift variants), seed, play/pause, speed, scrubber with `T+hh:mm` clock, live/offline dot. Space and arrow keys still work.
- **Live**: square map as large as the viewport allows (height-limited), right rail with 2x2 metric cards (delta vs greedy), Units, Copilot (SITREP + timestamp, what-if input). No page scroll at 1920x1080 or 1366x768.
- **Map** (`src/map.js`): grayscale hillshade, 50 m contours (marching squares), water muted blue, burning #FF6A1A with glow, burnt #2A2522, firebreak #3FD0E0, amber risk overlay, white outlined unit glyphs per type, 6-step trails, cooldown ring, wind arrow + speed, 1 km scale bar, compact legend.
- **Compare**: greedy vs optimised, synced playback, steady/wind-shift toggle, headline computed from `/results` (paired mean / greedy mean, 95% CI); no hard-coded numbers.
- **Results**: SVG grouped bars with CI whiskers (steady vs wind shift, 4 metrics) + full table with paired deltas.
- **Data quality**: cards (rows in, duplicates removed, unit fixes, imputed values) computed from `cleaning_report.json`, per-source table, Adaption before/after score panel.
- **Scenario panel (Live rail, collapsed by default, `src/scenario.js`)**: wind speed/direction, wind-shift step (+ shift direction; shift speed fixed at 9 m/s), unit counts per type, 'Add ignition' toggle (click map cells; pending ignitions drawn as orange rings; click again to remove), Run -> `POST /simulate {scenario, seed, overrides, save:true}` with the active run's scenario and seed. Override keys sent: `wind_speed_ms, wind_dir_deg, shift_at_step, shift_dir_deg, shift_speed_ms, ignitions, unit_counts`. The returned replay loads into Live with a 'WHAT-IF RUN' map label, 'what-if' metric subtitle, deltas vs the stored run, a 'What-if run' entry in the scenario select, and a 'Back to stored run' button. When open the panel overlays the bottom of the rail (covers Copilot and part of Units) so Live never scrolls. Demo hash params: `scn=1, ign=x,y;x,y, ws=, wd=, ss=, run=1`.
- Removed: the old Controls tab (superseded by the panel above), side drawer copilot, old charts/renderer. `build.mjs` ENTRY_ORDER updated (only build-file change). `api.js` and `format.js` untouched (format.js now unused by new code but still bundled).

## Screenshots (`runs/screens/`)
`live.png` (1920x1080), `live-1366.png` (1366x768), `live-scenario-open.png` (panel open, 2 pending ignitions), `live-whatif.png` (what-if result), `compare.png`, `compare-wind-shift.png`, `results.png`, `quality.png` (all 1920x1080).

## Known gaps / for the lead
0. Scenario panel: no 'matched pair' rerun (`/simulate/pair`) and no temperature/RH/horizon inputs; each Run saves a replay under `runs/` via the API. Risk overlay zeros and Adaption score are being fixed by the lead (backend).
1. **Risk overlay shows nothing on real data**: `frames[].risk` and `grid_static.ignition_prob` are all 0 in `runs/real/*`. The toggle disables itself with a note when a replay has no risk values. Overlay code is implemented but untested against non-zero data. Backend issue, not fixed here.
2. **Adaption scores**: `/adaption/quality` returned `status: not_started`, so the before/after bars were not seen with real values; the panel shows an honest "no scores yet" message. The score-bar branch is untested against live data (assumes score_before/score_after, 0-1 or 0-100).
3. **Unit status is derived**: replay has no cooldown/task field. Status comes from the action stream (move -> moving, firebreak/direct_attack -> working, refill, idle within 3 steps of an action -> cooldown). Unit progress bar = activity share so far (cooldown: cooldown remaining). Task text is derived from the action.
4. **Wind** comes from `meta.replans[].wind` (latest at or before the frame); no per-frame weather in the replay. Falls back to another loaded replay of the same weather mode.
5. Built-up areas cannot be distinguished: `fuel_class` has only water/non-burnable (0), so only water is tinted blue.
6. Live metric cards show final metrics of the seed replay (burned ha etc.), with live affected-area in the map overlay. Single-seed cards can differ from the 30-seed headline (stated on Compare).
7. At 1366x768 the SITREP box is height-capped and scrolls internally.
8. Wind-shift optimised replay for seed 0 genuinely has the same metrics as steady (106 ha); not a UI bug.


# Round 2: scenario builder (agent/design)

Scope: `web/` plus `fireline/api/` (validation, upload, batch). No edits to contracts.py, sim/, model/, data/, agents/, eval/.

## What already worked (round 1) vs what was built
Round 1 had wind, shift, unit counts, click-to-ignite and Run in a small rail panel. That panel was replaced by the full left drawer below.

## Left drawer on Live ("Scenario builder" button under the map; `web/src/builder.js`)
- **Ignition**: click cells to add/remove (non-burnable cells refused), "Random by risk" (samples `grid_static.ignition_prob`), Clear. With none set the risk model places the ignition (backend default). User ignitions now REPLACE the random one.
- **Weather**: wind 0-60 km/h, draggable direction dial (+ numeric), RH %, temperature, optional wind shift at T+X min (direction, km/h). Converted to m/s for the API.
- **Resources**: count per type, cooldown multiplier 0.25-4, drag unit start positions (fan around the base on first use; Reset positions).
- **Map tools**: draw no-go polygon (click vertices; Enter/double-click/Finish), draw pre-cut firebreak line; chips to delete. Overlays drawn on the map.
- **Strategy**: None / Greedy / Optimised / All three. **Run live preview**: `POST /simulate/batch` (5 seeds), labelled "live preview, 5 seeds; official results use 30"; seed 0 replay plays automatically, a small table gives 5-seed means per strategy (click a row to view that strategy). Metric cards compare against the greedy run of the same batch.
- **Presets**: "Wenlock grassland, afternoon wind" (grass cell, 25 km/h from 250, RH 22, 31 C), "Night, low wind", "Wind shift to NE" (shift at T+240). **Save JSON / Load JSON / Reset**.
- **Copilot**: `POST /copilot/context` now carries the scenario overrides while a what-if is active (`scenario` field, surfaced in the context summary warnings).
- **Upload CSV** (terrain or weather): optional `canonical=column` mapping lines; sent to `POST /data/upload`; success card or the backend's clear error (missing columns, file columns listed).
- Layout: at >=1500 px wide the drawer sits left of the map, rail stays. Below that the rail is hidden while the drawer is open (drawer fills the space). Live with the drawer closed still fits 1366x768 with no scroll.
- Hooks left for later backend work: "Arrival-time overlay" checkbox appears when `grid_static.arrival` exists (banded white tint, minutes assumed); "Real event replay" scenario option appears when a `real_event` run exists. `meta.observations` is not rendered yet.
- Debug hook: `window.__fl` exposes state for scripted tests.

## Backend (fireline/api/)
- `validate.py`: strict validation for every `/simulate`, `/simulate/pair`, `/simulate/batch` input; unknown keys, wrong types, NaN/bool, out-of-range numbers, cells out of the 64x64 bounds, polygon/line/vertex/ignition counts, unit caps (12 per type, 30 total), unit_starts ids vs counts, seeds 0..100000, batch seeds 1..5 -> HTTP 422. Server rasterises polygons and lines.
- `simulator.py`: new overrides `no_go_polygons`, `precut_lines` (initial SUPPRESSED cells), `cooldown_mult`, `unit_starts`, `rh_pct`/`temp_c` (already mapped to Weather), `ignitions` replacing the default. Implemented via `_run_scenario`, a mirror of `eval.runner.run_one` (same sim, policies, metrics) because run_one cannot take start positions or cooldown scaling and eval/ is off limits. Run ids now include the new keys (no collisions). Non-burnable-only ignitions -> 422.
- `/simulate/batch`: strategies x seeds in a lazily created process pool (warm: all three strategies x 5 seeds ~6 s; first call after server start ~40 s, so the pool is pre-warmed in the background at startup). Results are identical to single `/simulate` runs.
- `upload.py` + `POST /data/upload` (JSON body `{kind, filename, content, mapping}`): runs `fireline.data.clean` in a temp dir with a temp schema copy; never touches `data/processed`, `data/raw` or `fireline/config/schema.yaml` (tests assert this). FIRMS upload not supported in the live builder.
- `/simulate` invalid scenario now returns 422 (was 400); the old test was updated.
- Tests: `fireline/api/test_scenario_builder.py` (40+ bad-input cases, rasterisers, applied overrides, batch, upload isolation, determinism).

## Screenshots (runs/screens/)
`live.png`, `live-1366.png`, `builder-open.png` (no-go, pre-cut line, ignition, preset), `builder-1366.png`, `builder-run.png` (wind-shift preset result + 3-strategy table), `builder-run-tools.png` (tools + run + upload error), `builder-tools.png`, `builder-upload-error.png`, plus the round 1 tab shots.

## Known gaps
- Upload only validates and cleans in a temp dir; it does not feed the uploaded data into the simulation (no safe non-overwriting path exists without editing data/). Weather/terrain only.
- Unit start drag works on a fan layout; units default to one shared base when no start is set.
- Cooldown multiplier rounds integer cooldowns, so x0.25-0.5 can round some types to 0.
- Batch runs are in-process on the server (process pool); the first run after a fresh server start can take ~40 s if the pre-warm has not finished.
- Arrival overlay unit/format assumed (minutes, null = never); untested against real backend data.

# Round 2b: forecast layers + real-event mode (agent/design)

## Forecast layers (Live, "Forecast" select under the map)
Off / Arrival time (1 / 3 / 6 h) / Burn probability 1 h / 3 h / 6 h, from `grid_static.arrival` (`arrival_min`, `p_burn_1h|3h|6h`, `n_runs`, `horizon_min`). Single violet-blue hue drawn under the fire (never competes with burning orange): arrival shows three alpha bands with isochrone outlines (cells at or beyond `horizon_min` are untinted), probability uses alpha = p. A small legend appears top-left of the map. The select disables itself (with a tooltip) when `arrival` is missing or has an `error`. Hash param `layer=arrival|p1|p3|p6` for screenshots; `runid=<run id>` opens any run.
Tested against a locally generated replay (`runs/arrtest`, from the eval runner on the test world); runs/real had no arrival layers at the time.

## Real event (scenario select: "Real event replay"; also `#live?scenario=real_event`)
- Loads `runs/real_event/replay.json` (listed by `/runs` as `real_event`) and plays it. Observed FIRMS blocks (`meta.observations`, 16x16 grid, 400 m blocks) are drawn as white outlined squares for every overpass already reached; the latest overpass is bold, earlier ones dashed and faint.
- Metric cards: mean IoU with assimilation (delta vs without, green), IoU without, overpass count with pooled IoUs, burned area. The Units panel becomes an "Overpasses" table (time, detections, IoU without/with, rows light up as passed).
- Source of the numbers: new read-only `GET /runs/{run_id}/metrics` in `fireline/api/app.py` (serves `runs/<id>/metrics.json`, 400 on bad ids, 404 if absent); falls back to `meta.comparison` in the replay. Test added in `test_scenario_builder.py`.
- The real-event replay has no units or wind, so the wind box is hidden and the legend moves to the right.

## Screenshots (runs/screens/)
`layer-arrival.png`, `layer-burnprob.png`, `real-event.png` (1920x1080), `real-event-1366.png`, `live.png`.

## Gaps
- Arrival-layer colours/legend not yet seen on real-run data (only the test world).
- Real-event map is fixed at the 64x64 grid, so the small event sits in one corner; no zoom.
- Per-overpass squares use the API's block coordinates exactly as given (x,y in blocks); assumed x=col, y=row.

# Copilot source badge (agent/design)
SITREP header and assistant replies show a secondary-text badge from the response `source`: online -> "Adaption online", offline_commander -> "offline commander (Adaption-trained)", cache -> "cached", template -> "offline template"; missing/unknown -> no badge. The SITREP timestamp now uses the frame and run captured when the request starts (with a "what-if" tag for what-if replays), not whatever frame is playing when the reply arrives. `copilot-source.png` was captured with the sitrep response patched in the browser to carry `source: offline_commander` (the backend did not emit the field yet).

# BLACKOUT: dashboard tab + API (agent/design)

> Round 2 changes are in the section at the end of this block (north-up fix, packet declutter, real-data screenshots).

## What works
- `GET /blackout/scenarios` and `GET /blackout/{scenario_id}` (`fireline/api/blackout_routes.py`, mounted in `app.py`). Reads `outputs/blackout/dashboard_<id>.json`; if a scenario has no real file, falls back to the synthetic fixture in `runs/blackout_fixture/` (response carries `fixture: true`, UI shows a SYNTHETIC FIXTURE tag). Id is regex-whitelisted (`[A-Za-z0-9_]{1,32}`) and must match a listed file, so no path traversal; 400 bad id, 404 unknown, 500 unreadable. Tests: `fireline/api/test_blackout_routes.py`.
- New **Blackout** tab (`web/src/blackout.js`, hash `#blackout?id=BLIND01&cp=2&layer=p_affected_now&plan=optimised&packets=1&units=1`): scenario picker, checkpoint slider/buttons (18/30/42/54/66), map layer select (terrain only, burning now, affected now, uncertainty, forecast +30, forecast +60), toggles for observed packets and units, plan overlay (off / optimised / greedy / both).
- Observed packets: shape per source (circle Drone A, square Drone B, diamond Satellite A, triangle Ground A; Okabe-Ito colours), opacity = trust weight, dashed outer ring = stale (age >= 6 steps), orange outline = hot reading (value >= 0.5), hollow dashed = dropped (weight 0). Hover tooltip shows source, value, age, trust.
- Ramps: viridis for probabilities, violet for uncertainty (scaled 0 to 0.5, the max of a std of a 0/1 state); legend with ticks and units. Rock cells hatched.
- Side panel: domain wind arrow + speed + from-direction; packets by source (total / used / distrusted <0.3 / dropped / stale); CAL01 score table (Brier, log loss, AUC; targets x cutoffs, current checkpoint highlighted); containment greedy vs optimised with % change (green = better); the plan's actions at the checkpoint.
- No new npm deps, no CDN, no tiles; font sizes 12/14/20/32.

## Run
`python web/scripts/blackout_fixture.py` (writes `runs/blackout_fixture/dashboard_{CAL01,BLIND01,BLIND02}.json`, deterministic, schema = `DASHBOARD_SCHEMA`), then `cd web && npm run build` and `FIRELINE_OFFLINE=1 python -m fireline.api --serve --port 8010`, open `#blackout`. Real files in `outputs/blackout/` override fixtures per scenario automatically.

## Screenshots (runs/screens/)
`blackout-affected`, `blackout-burning`, `blackout-uncertainty`, `blackout-forecast30`, `blackout-forecast60`, `blackout-cal01` (1920x1080), `blackout-1366` (1366x768). All use the synthetic fixture (made-up numbers).

## Gaps
- Built against the fixture only; the lead's real JSON may differ in details (e.g. `scores` cutoff keys assumed to be strings like "18"; `containment` keys rendered generically, known ones get labels and a good/bad direction; `age_steps`/`weight` assumed present on every packet).
- At 1366x768 the right rail scrolls (scores and containment sit below the fold); the map shrinks to leave room for the toolbar.
- No playback, only discrete checkpoints. Plan overlay draws unit-to-target lines, not paths. Packet value is shown via the hot outline and tooltip only.
- Fixture packets/forecasts are illustrative; do not read the visuals as results.

## Blackout round 2 (agent/design)
- **North-up fix:** model convention is x east, y north, so a cell (x, y) is drawn at screen row 63-y for every layer: probability and uncertainty cells, hillshade (light direction kept screen-NW), rock hatch, packets, units, plan lines, ignition crosshair. Hover shows the true (x, y) (packets, plus a cell readout with the layer value when no packet is near). Small "N" arrow at the top of the map; wind arrow unchanged. Real data now draws U3 (C4032) top-left and U1 (C0000) bottom-left.
- **Test:** `fireline/api/test_blackout_routes.py::test_map_is_north_up` runs `web/scripts/blackout_orient_check.mjs` (loads `blackout.js` in a node vm) and asserts (x=10, y=60) lands in the top half, (0,0) at the bottom, ignition at row 63-31, and the latest-per-cell rule. Skips if node is missing.
- **Packet clutter:** default is the latest packet per cell (smallest `age_steps`, tie to highest trust weight), markers about 0.4 cell wide, no stale rings. New toggle "All packets, last hour" (age <= 6 steps, rings back on; hash `pall=1`). A line under the source table says "showing N of M"; the table always counts all packets. Real data: BLIND01 step 42 shows 899 of 1174.
- Containment: `contained` is labelled "Contained (0 to 1)" and treated as higher-is-better.
- **Screenshots (real data, runs/screens/):** `blackout-real-affected`, `-allpackets`, `-burning`, `-forecast30`, `-forecast60`, `-uncertainty`, `-cal01` (1920x1080), `-1366` (1366x768).
- **Gaps:** even latest-per-cell leaves ~900 markers (sampling covers most cells); the fire is readable but the map stays busy, use the Observed packets toggle for a clean view. The real BLIND01 plan arrays are empty at the checkpoints I looked at ("No actions at this checkpoint"), so the plan overlay shows nothing there. `containment_by_cutoff` and `containment_dynamics` in the real JSON are not shown.
