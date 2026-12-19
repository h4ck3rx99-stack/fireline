Round 2 / DESIGN worker (Claude): scenario builder. Own web/ AND fireline/api/ (server-side validation + upload endpoint). Do not edit contracts.py, sim/, model/, data/, agents/, eval/.
First check which controls already work (your Scenario panel: wind, shift, units, click-to-ignite, Run). Only build what's missing. Left drawer on Live:
- Ignition: click cells to add/remove (default = risk-model placement); "random by risk" button.
- Weather: wind speed 0-60 km/h, direction dial, RH %, temperature; optional wind shift at T+X min.
- Resources: count per unit type, cooldown multiplier, drag unit start positions.
- Map tools: draw a no-go polygon, draw a pre-cut firebreak line.
- Strategy: none / greedy / optimised / all three.
- Run: POST /simulate with overrides, 5 seeds live, labelled "live preview, 5 seeds; official results use 30", then play.
- Save/load scenario JSON; 3 presets: "Wenlock grassland, afternoon wind", "Night, low wind", "Wind shift to NE".
- Copilot receives the current scenario overrides (pass them in the copilot context request).
- Upload CSV -> same schema.yaml ingest path as the twist (fireline.data.ingest with a schema), clear error message if mapping fails; never overwrite data/processed or fireline/config/schema.yaml (use a temp dir per upload).
Backend (fireline/api/): validate ALL /simulate inputs server-side (ranges, types, cell bounds, polygon sizes, unit counts caps, seeds <= 5 live) so bad input returns 422, never crashes; map overrides onto fireline.eval.runner (no_go_cells, pre-cut firebreak = initial SUPPRESSED cells, cooldown multiplier, unit start positions, RH/temp -> Weather). Add pytest tests for /simulate with overrides incl. bad inputs.
Later toggles (only when the backend lands; leave hooks): arrival-time overlay (grid_static.arrival), real-event replay mode (runs/real_event/replay.json with meta.observations).
Style rules from briefs/design-agent.md still apply. Keep FIRELINE_OFFLINE=1 python -m pytest -q and npm run build green. Screenshots to runs/screens/. DESIGN_HANDOFF.md, commit small steps, stop.
