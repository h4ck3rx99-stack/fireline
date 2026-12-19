# HANDOFF — `web/` (Frontend Worker)

## What works
Offline-only operations console built with zero external runtime or build dependencies (pure ES modules bundled to `web/dist/` by `node scripts/build.mjs`, Canvas 2D for the 64×64 grid, inline SVG for all charts & wind compass). No CDN links, no web fonts, no map tiles.

All 5 required screens are implemented:
1. **Live Replay** (`web/src/screens/liveReplay.js`, `web/src/gridRenderer.js`):
   - 64×64 Canvas 2D with Horn's hillshade from `grid_static.elevation_m`, water/non-burnable shading, subtle fuel tint toggle, optional gridlines.
   - Fire states colored with one ember-orange accent (`#f97316`) for active burning, dark ash for burnt, cool steel-teal (`#4ea8c4`) for firebreak/suppressed.
   - Risk heatmap toggle (uses latest frame `risk` or `grid_static.ignition_prob`).
   - Distinct unit silhouettes (`ground_crew`, `engine`, `dozer`, `air_tanker`), movement trails across frames, and action rings (`wet_line`, `firebreak`, `direct_attack`, `refill`).
   - Timeline scrubber (with in-place DOM sync so dragging/playback never loses focus), wind-shift tick marker, play/pause/step/reset, speed (`0.5×–8×`), keyboard shortcuts (`Space`, `←`, `→`).
   - Live wind compass HUD (with active shift highlight), telemetry KPIs, burned-area trajectory sparkline, unit roster, and cell hover inspector.
   - `Add Ignition` mode lets users click a grid cell to jump straight into Controls with that coordinate pre-added.
2. **Side-by-Side** (`web/src/screens/sideBySide.js`):
   - `baseline_greedy` vs `optimised` from identical seed, synced playback scrubber/controls, in-place frame sync.
   - Metric cards under each panel: burned area (ha), containment time (min), resources used, total travel (km), with percentage deltas on the optimised side.
3. **Results** (`web/src/screens/results.js`, `web/src/charts.js`):
   - Pure SVG Monte Carlo grouped bar charts with `mean ± 95% CI` error bars across `no_intervention`, `baseline_greedy`, and `optimised`.
   - Summary table and dedicated Wind-Shift Adaptability comparison charts (`baseline_greedy` vs `optimised`).
   - Shows a clear fallback badge while displaying API preview data until `runs/eval_summary.json` exists.
4. **Controls** (`web/src/screens/controls.js`):
   - Scenario selector, seed, wind speed/direction, temperature, RH, horizon steps, mid-run wind shift toggle/step/direction/speed.
   - Click-on-grid ignition placement and removal chips.
   - Unit fleet steppers (`ground_crew`, `engine`, `dozer`, `air_tanker`).
   - `Rerun Simulation` (`POST /simulate`) jumps to Live Replay with the new run; `Rerun Matched Pair` (`POST /simulate/pair`) opens Side-by-Side.
5. **Data Quality** (`web/src/screens/dataQuality.js`):
   - Fetches and renders `runs/cleaning_report.json` via `GET /cleaning-report` (scalar KPI cards + structured nested tables + Raw JSON toggle).
   - Graceful pending state when the file hasn't been generated yet, plus a local JSON file picker for inspecting reports manually.

Design: dark, calm operations-console palette (`#0b1016` / `#121922`), single ember-orange accent reserved for fire, tabular monospace numbers, and projector-readable type scale.

## How to build & run
```bash
# 1. Build offline bundle (no npm install required; zero external deps)
cd web
npm run build
cd ..

# 2. Serve API + built UI on http://127.0.0.1:8000
python -m fireline.api --serve --host 127.0.0.1 --port 8000
```
`web/scripts/build.mjs` also enforces offline purity by failing the build if any CDN, Google Fonts, or external map-tile URL appears in source files.

## Test results
- `cd web && npm run build`: `fireline-web offline build ok -> web/dist/ (app.js 87.6 KB, app.css 15.1 KB, index.html 0.6 KB)`.
- `node --check web/dist/assets/app.js`: passed (exit 0).
- External URL audit across `web/dist/assets/app.js`, `app.css`, and `index.html`: `false` for all three.
- `python -m pytest -q`: `18 passed in 2.68s` (includes FastAPI static UI serving test).

## Known gaps
- Visual rendering has been verified via syntax check, offline URL audit, and FastAPI static-serving tests; a manual browser pass at projector resolution is recommended after starting `python -m fireline.api --serve`.
- `web/dist/` is gitignored per `.gitignore`, so run `npm run build` inside `web/` on fresh clones before serving.
- `web/src/main.js` uses same-origin relative API paths (`/health`, `/runs`, `/simulate`, etc.), so serve the built UI via FastAPI (`python -m fireline.api --serve`).
- Adaption AI copilot chat panel is not included here (owned by the adaption agent / separate layer).
