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
