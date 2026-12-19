Read AGENTS.md first. You own fireline/sim/ and fireline/config/physics.yaml. Branch: agent/physics.

Task: vectorised numpy cellular automaton, as specified in AGENTS.md "Physics model".
- `sim/engine.py`: `step(grid: GridState, weather: Weather, rng) -> GridState` and `run(grid, weather_series, n_steps, seed, hooks=None)`. `hooks` is a callback each step so the units layer can modify the grid before spread. No Python loops over cells; use array shifts for the 8 neighbours.
- Burn duration per fuel class, spotting off by default (flag to enable short-range spotting with strong wind).
- Signatures are fixed in fireline/contracts.py (SimAPI, StepHook); build and test on fireline.testworld.make_grid(kind="flat"|"ramp"|"hills").
- `sim/calibrate.py`: historical fires = FIRMS detections (no perimeters; NDWS is skipped). If fire perimeters/burned cells exist, grid-search p_h, c1, c2, a to maximise IoU between simulated and real burned area. Write best params to physics.yaml and the score to runs/calibration.json.
- Sanity tests: flat terrain + no wind -> roughly circular spread; strong east wind -> elongated to the east; upslope spreads faster than downslope; firebreak ring (state 3) stops the fire; fully wet fuel -> no spread.
- Speed target: 64x64, 300 steps, under 0.5 s.
Done = tests pass + HANDOFF.md.
