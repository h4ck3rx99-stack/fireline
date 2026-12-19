# HANDOFF — `fireline/api/` (Frontend Worker)

## What works
- FastAPI server (`fireline/api/app.py`, `create_app()` + default `app`, v0.2.0):
  - `GET /health` — runtime status, `sim_backend` (`eval_runner`), `copilot_mounted`, `adaption_mounted`, `has_web_dist`, `has_cleaning_report`, `has_eval_results`, canonical scenarios, metrics, unit types.
  - `GET /runs` — discovers `runs/<id>/replay.json` and variants (`replay_<scenario>[_wind_shift].json`), prioritizing `real` runs first, then simulated runs, then `testworld`.
  - `GET /runs/{run_id}/replay` — serves exact `replay.json` with path-traversal protection (`validate_run_id`).
  - `POST /simulate` — runs the real backend via `fireline.eval.runner` (`load_world`, `load_yaml`, `unit_types_from_cfg`, `make_weather`, `run_one`) and returns exact `fireline.contracts.replay_to_json`. Saves atomically to `runs/<run_id>/replay.json` and syncs active copilot context.
  - `POST /simulate/pair` — generates matched `baseline_greedy` and `optimised` runs from identical seed and overrides.
  - `GET /results?run=real` — reads real `runs/<run>/summary_steady.json` and `runs/<run>/summary_wind_shift.json` (`scenarios -> metric -> {mean, lo, hi}`, `paired_opt_minus_base`) plus discovered `replay_<scenario>[_wind_shift].json` IDs; returns `fake: false` when real files exist. Falls back to preview data only if no real summary files exist.
  - `GET /cleaning-report` — serves `runs/cleaning_report.json` when present (graceful pending payload otherwise).
  - Mounted `fireline.copilot.api.create_router(...)`: `GET /copilot/sitrep`, `POST /copilot/ask` (grounded in `fireline.agents.summary.situation_summary` via `fireline/api/context.py`, with local simulator `scenario_runner` for wind what-ifs and offline cache/fallback).
  - `POST /copilot/context` — updates active `(run_id, frame_idx)` so SITREPs and Q&A stay grounded in the user's current replay frame.
  - Mounted `fireline.adaption.api.create_router(root=...)`: `GET /adaption/quality` (reads `runs/adaption_dataset.json`).
  - Static UI serving from `web/dist/` (`/` and `/assets/*`).
- Real simulator wrapper (`fireline/api/simulator.py`):
  - Honors `wind_speed_ms`, `wind_dir_deg`, `temp_c`, `rh_pct`, `rain_mm`, `n_steps`, `shift_at_step`, `shift_dir_deg`, `shift_speed_ms`, extra `ignitions` (`[[x, y]]`), and `unit_counts` per type.
  - Loads and caches `data/raw` grid directly (~0.36 s) when weather is fixed/overridden, avoiding the ~94 s 471k-row weather CSV parse unless `weather.source == "data"`.
  - Falls back to `world="test"` if raw load fails, and to `testworld` toy spread only if `fireline.eval.runner` imports fail.

## How to run
```bash
# 1. Generate real 30-seed eval summaries & replays (optional; API also runs live POST /simulate)
python -m fireline.pipeline --raw data/raw --run real

# 2. Fast offline smoke check (< 20 s)
python -m fireline.api

# 3. Start server (serves API + copilot + adaption + built web/dist/ UI at http://127.0.0.1:8000)
python -m fireline.api --serve --host 127.0.0.1 --port 8000
```

## Verification
- `python -m fireline.api`: `api smoke ok (eval_runner): 3 run(s), simulated 12 frames, burned=99.0 ha`.
- `python -m pytest fireline/api/test_api.py -q`: `9 passed in 7.30s`.
- Full repo `python -m pytest -q`: `104 passed, 2 skipped, 4 failed` — all 4 failures are in untouched `fireline/model/test_model.py` (`label.sum() == 0`, pre-existing on this branch without generated `data/processed/` training labels).

## Notes / integration details
- `fireline/api/context.py` calls `fireline.agents.summary.situation_summary` directly and adds compatible alias fields (`time_min`, `fire.burned_cells`, `weather.wind_dir_from_deg`, `top_risk_zones` coords, `current_assignments`, `warnings`) so `fireline.copilot.commander.template_sitrep` renders complete grounded numbers offline with zero missing fields.
- What-if runs triggered through `POST /copilot/ask` execute locally via `simulate_replay(scenario="optimised", seed=0, overrides=...)` (with `n_steps=36` default for fast turnaround).
- When `runs/real/summary_steady.json` or `runs/real/summary_wind_shift.json` are absent on a fresh clone, `GET /results` returns `fake: true` fallback until `python -m fireline.pipeline` runs.
