Read AGENTS.md first. Contracts: fireline/contracts.py (replay_to_json is the UI contract); synthetic data and a fake replay: `python -m fireline.testworld` -> runs/testworld/replay*.json. You own web/ and fireline/api/. Branch: agent/frontend.

Offline only: no CDN links, no map tiles, no web fonts from the internet. Bundle everything (Vite + React or plain TS is fine; canvas for the grid).
Screens:
1. Live replay: 64x64 canvas, hillshade from elevation as the base, fire states coloured, risk heatmap toggle, unit icons with movement trails and action markers (wet line, firebreak), timeline scrubber, play/pause/speed.
2. Side-by-side: baseline vs optimised from the same seed, synced playback, metric cards under each (burned ha, containment time, resources, travel km).
3. Results: Monte Carlo bar charts with 95% CI, and the wind-shift adaptability scenario.
4. Controls: change wind speed/direction mid-run, add an ignition by clicking a cell, change number of units, then rerun via the API.
5. Data quality panel: render runs/cleaning_report.json.
API (FastAPI): GET /runs, GET /runs/{id}/replay, POST /simulate {scenario, seed, overrides}. Until the backend lands, generate a fake replay.json with the exact contract from AGENTS.md.
Design: dark, calm, operations-console look; one accent colour for fire. Readable at projector distance.
Done = `npm run build` works offline + HANDOFF.md.
