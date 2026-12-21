# BLACKOUT / DESIGN worker (read briefs/blackout-common.md first)

You own web/ plus a NEW router file fireline/api/blackout_routes.py (+ its test) and the minimal
mount lines in fireline/api/app.py. Read web/DESIGN_HANDOFF.md and the contract's
DASHBOARD_SCHEMA.

The backend will write outputs/blackout/dashboard_<scenario>.json (CAL01, BLIND01, BLIND02)
following DASHBOARD_SCHEMA: terrain, units, per checkpoint (cutoff 18/30/42/54/66) the observed
thermal packets (source, value, age, trust weight), domain wind, the 4 probability grids
(p_burning_now, p_affected_now, p_new_affected_3 = next 30 min, p_new_affected_6 = next 60 min),
an uncertainty grid, optimised vs greedy containment plans; CAL01 scores; containment metrics.
They don't exist yet: write a deterministic synthetic fixture generator (web/scripts or a test
fixture) emitting schema-valid JSON for all 3 scenarios, and build against it.

1. API: GET /blackout/scenarios (lists available dashboard files) and GET /blackout/{scenario_id}
   (serves the JSON; clean 404; whitelist-validate scenario_id, no path traversal). Offline.
   Tests with FastAPI TestClient; FIRELINE_OFFLINE=1 python -m pytest -q fireline/api green.
2. A "Blackout" tab/mode in the existing UI (existing design system/components; no CDN, no map
   tiles, offline): scenario picker + checkpoint scrubber; layer toggles: observed packets (dots
   by source, opacity = trust, ring when stale), reconstructed state (p_burning_now /
   p_affected_now), uncertainty, forecast +30 / +60 min (newly affected); units and plan overlay
   (optimised vs greedy); side panel with wind arrow, packet counts per source incl.
   dropped/distrusted, and for CAL01 the score table (Brier / log loss / AUC per target per
   checkpoint). Clear legends and units; colour-blind-safe ramps; readable on a projector.
3. Build with the existing web build (no new npm deps). Screenshot each layer with the fixture
   into runs/screens/blackout-*.png (same headless approach as previous rounds) and review them.
HANDOFF section in web/DESIGN_HANDOFF.md: what works, how to run, screenshots, gaps.
