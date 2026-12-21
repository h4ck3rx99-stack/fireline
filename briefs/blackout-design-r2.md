# BLACKOUT / DESIGN round 2 (read briefs/blackout-common.md). Real outputs now exist in
outputs/blackout/ (fixture: false). Screens with real data: runs/screens/blackout-real-*.png (main repo).

1. ORIENTATION BUG: the model convention is x east, y NORTH (y_m = y*100 increases north;
   physics HANDOFF). The Blackout map draws row y=0 at the TOP, so the map is upside-down
   (south up): U1 at C0000=(0,0) appears top-left, U3 at C4032=(0,63) bottom-left. Draw
   y = N-1-row so north is up, for EVERY layer: probability cells, terrain, packets, units, plan
   lines, ignition crosshair, hover/tooltip coordinates (show the true (x, y)). The wind arrow
   is already north-up meteorological; keep it. Add a small "N" arrow on the map. Add a test or a
   fixture check: a packet at (x=10, y=60) must render in the top half.
2. PACKET CLUTTER: with real data ~1,150 packets in the last hour cover the map. Default to
   "latest packet per cell" (max event_step; ties -> highest weight), smaller markers (about
   half a cell), and a toggle "all packets in last hour". Keep the per-source table counting all.
3. Rebuild (npm run build), retake runs/screens/blackout-real-*.png from the real outputs
   (server: FIRELINE_OFFLINE=1 python -m fireline.api --serve --port 8010; do NOT use 8000),
   review them, update your HANDOFF section, commit on agent/design (merge main first), stop.
