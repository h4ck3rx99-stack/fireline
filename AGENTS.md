# FIRELINE — shared brief for every agent (read this first)

Ooty Hacks 2026, Mission 01. Wildfire simulation + containment decision support.
Hard constraints: 64x64 grid, 100 m/cell, 10-min timestep, runs fully offline, software only.
A NEW DATASET ARRIVES AT 00:00 (the twist). Everything must re-run on it with one command.

## Golden rules
1. Stay inside the folder you own (see OWNERSHIP). Touch `fireline/contracts.py` only if you are the lead.
2. Code against the interfaces in `fireline/contracts.py`. Never hard-code a dataset column name outside `fireline/data/`.
3. Every module ships with a pytest file and a `__main__` smoke run that finishes in < 20 s.
4. Deterministic: every random call takes a `seed`. Baseline and optimised runs use identical seeds and initial conditions.
5. numpy + pandas + scikit-learn + lightgbm only (plus fastapi/uvicorn for serving). No new deps without asking the lead.
6. Small commits on your own branch (`agent/<name>`). When done, write `HANDOFF.md` in your folder: what works, how to run, known gaps. Then stop.
7. Do not paste the dataset into prompts or external services. Read it from `data/raw/` locally.

## Layout
```
fireline/
  contracts.py        # LEAD ONLY — dataclasses + function signatures
  config/schema.yaml  # column mapping: dataset columns -> canonical names (the twist lever)
  data/               # OWNER: data agent      ingest, clean, grid, features
  model/              # OWNER: ml agent        ignition + spread-risk model, validation
  sim/                # OWNER: physics agent   cellular-automaton fire spread
  agents/             # OWNER: lead            units, pathing, task allocation, optimiser
  eval/               # OWNER: lead            baseline vs optimised, Monte Carlo, metrics
  api/                # OWNER: frontend agent  FastAPI serving replay JSON
  copilot/ adaption/  # OWNER: adaption agent  Adaption AI copilot + Adaptive Data (MANDATORY, judged)
web/                  # OWNER: frontend agent  offline UI (no CDN, no map tiles)
data/raw/  data/processed/  runs/
```

## Canonical grid (what every module consumes)
`GridState` arrays, all shape (64, 64), float32:
elevation_m, slope_deg, aspect_deg, fuel_density (0–1), fuel_moisture (0–1),
burnable (bool), state (0 unburnt, 1 burning, 2 burnt, 3 suppressed/firebreak), ignition_prob (0–1).
`Weather` per timestep: wind_speed_ms, wind_dir_deg (direction wind blows FROM), temp_c, rh_pct, rain_mm.

## Physics model (sim/)
Alexandridis-style CA, 8 neighbours. For burning cell i -> unburnt neighbour j:
p_burn = p_h * (1 + p_veg) * (1 + p_den) * p_w * p_s * f_moist
- p_w = exp(c1*V) * exp(c2*V*(cos(theta)-1)), theta = angle between wind (blowing TO) and i->j
- p_s = exp(a * slope_angle_ij), slope from elevation difference / distance (100 m or 141 m diagonal)
- f_moist decreases with fuel_moisture and rain; burning lasts k steps then -> burnt
Parameters live in `config/physics.yaml` and are calibrated against historical fire data if provided.

## Units (agents/)
Unit types (configurable): ground_crew, engine, dozer, air_tanker.
Each has: speed_cells_per_step, capacity, action_cost, cooldown_steps, can_enter_slope_max.
Actions: move, wet_line (cell -> lower ignition), firebreak (cell -> state 3), direct_attack (burning -> burnt early), refill.
Units never enter burning cells. Travel distance is logged per unit.

## Evaluation (eval/)
Scenarios: no_intervention, baseline_greedy (nearest fire, first come), optimised.
Metrics: burned_area_ha, containment_time_min, resources_used, total_travel_km, cells_saved_high_risk.
N >= 30 Monte Carlo seeds each; report mean ± 95% CI. Plus a mid-run wind-shift scenario for adaptability.

## Adaption AI (mandatory for judging)
Online layer only: the copilot (SITREPs, explanations, what-if via our sim as a tool) and Adaptive Data quality scores.
The core sim, model and optimiser must run with Wi-Fi off. Adaption calls are cached and fall back gracefully.

## Output contract to the UI
`runs/<run_id>/replay.json`: {meta, grid_static{...}, frames:[{t, state, units:[{id,type,x,y,action}], risk}], metrics}
