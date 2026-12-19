Read AGENTS.md first. You are the DESIGN worker. You own web/ ONLY. Branch: agent/design.

Hard rules
- Visual only: no changes to the API (fireline/api/), the replay.json contract (fireline/contracts.py), or any backend/Python file. If the UI needs data the API does not give, tell the lead; do not change the backend.
- Build stays offline: no CDN, no web fonts, no new npm dependencies that need the network at runtime. `cd web && npm run build` must pass.
- Target done by 23:40. Commit in small steps on your branch (no push, no merge, no branch switch).
- The running dashboard is served by the lead at http://127.0.0.1:8000 from the MAIN repo (not your worktree). To preview your build, run your own server from this worktree on port 8010:
  `python -m fireline.api --serve --host 127.0.0.1 --port 8010` (after `cd web && npm run build`). The API reads runs/ relative to the cwd; copy ../fireline/runs/real into runs/real in your worktree for real data (runs/ is gitignored).

Direction: wildfire operations console. Calm, dense, serious. Control room, not startup landing page.

Layout
- Top bar (48px): "FIRELINE · Nilgiris Sector 1" left; scenario select, seed, play/pause, speed, timeline scrubber with clock (T+hh:mm) center; live/offline status dot right.
- Main: 64x64 map is the hero, square, ~65% width, as large as the viewport allows. Right rail (~35%): Live metrics, Units, Copilot panels.
- Tabs: Live | Compare | Results | Data quality. No scrolling on Live at 1920x1080 or 1366x768.

Map
- Base: grayscale hillshade from elevation + faint 50 m contours. Water muted blue, built-up dark grey.
- Burning = #FF6A1A with soft glow, burnt = #2A2522, firebreak/wet line = cyan #3FD0E0. Unburnt fuel: no colour, let hillshade show.
- Risk overlay toggle: single-hue transparent -> amber, never competing with burning orange.
- Units: distinct small glyphs per type, white with dark outline, faint trail of last 6 steps, small cooldown ring when cooling down.
- Wind arrow + speed in a corner, 1 km scale bar (10 cells), compact legend bottom-left.

Panels
- Metric cards: big tabular numbers (font-variant-numeric: tabular-nums), label above, delta vs greedy below in green/red: burned ha, containment time, resources used, travel km.
- Units panel: one row per unit: icon, name, status (moving/working/cooldown/refill), task, small progress bar.
- Copilot: latest SITREP, timestamp, what-if input at bottom.

Other tabs
- Compare: greedy vs optimised side by side, synced playback, metric cards under each, headline strip on top: "-34% burned area, -104 min containment (30 seeds, 95% CI)" (compute from the results summary, do not hard-code).
- Results: grouped bars with CI whiskers for steady wind and wind shift, table below.
- Data quality: cleaning report as cards (rows in, duplicates removed, unit fixes, imputed values) + Adaption quality scores before/after.

Style
- Background #0E1116, panels #161B22, borders #262C36 1px, radius 8px, 12-16px padding, 8px grid.
- Text #E6E8EB, secondary #8B949E. One accent: fire orange. Green #3FB950 / red #F85149 only for deltas.
- System font stack, sizes 12/14/20/32 only. No gradients, no shadows except the fire glow, no emoji. Nothing under 12px; projector-readable.

Done
- `npm run build` passes, `python -m pytest -q` passes (FIRELINE_OFFLINE=1).
- Screenshot every tab at 1920x1080 (and Live at 1366x768) into runs/screens/ with headless Chrome or Edge, e.g.
  `"C:/Program Files/Google/Chrome/Application/chrome.exe" --headless=new --disable-gpu --window-size=1920,1080 --screenshot=runs/screens/live.png "http://127.0.0.1:8010/#live"`
  (add hash routing for tabs if needed so each tab is addressable). Look at each screenshot yourself and fix what looks wrong.
- Write web/DESIGN_HANDOFF.md: what changed, screenshots list, known gaps. Commit, then stop.
