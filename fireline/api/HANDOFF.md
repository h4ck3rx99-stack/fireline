# HANDOFF — `fireline/api/` (Frontend Worker)

## What works
- FastAPI server (`fireline/api/app.py`, `create_app()` + default `app`):
  - `GET /health` — runtime status, available flags (`has_web_dist`, `has_cleaning_report`, `has_eval_results`), canonical scenarios, metrics, unit types.
  - `GET /runs` — discovers `runs/<id>/replay.json` and variant files such as `runs/testworld/replay_optimised.json` / `runs/testworld/replay_baseline_greedy.json` (exposed as `testworld__optimised`, `testworld__baseline_greedy`).
  - `GET /runs/{run_id}/replay` — serves exact `replay.json` with path-traversal protection (`validate_run_id`).
  - `POST /simulate` — accepts `{scenario, seed, overrides, save}` and emits a contract-compliant replay JSON built with `fireline.contracts.replay_to_json`. Saves atomically to `runs/<run_id>/replay.json`.
  - `POST /simulate/pair` — generates matched `baseline_greedy` and `optimised` runs from identical seed and overrides.
  - `GET /results` — serves `runs/eval_summary.json` / `runs/monte_carlo.json` / `runs/results.json` when present, else returns deterministic preview Monte Carlo (`N=30`) + wind-shift adaptability summary marked `"fake": true`.
  - `GET /cleaning-report` — serves `runs/cleaning_report.json` when present, else returns `{available: false, path, message}` with HTTP 200.
  - Static UI serving from `web/dist/` (`/` and `/assets/*`).
- Deterministic stand-in simulator (`fireline/api/simulator.py`):
  - Honors `wind_speed_ms`, `wind_dir_deg`, `temp_c`, `rh_pct`, `rain_mm`, `n_steps`, mid-run wind shift (`shift_at_step`, `shift_dir_deg`, `shift_speed_ms`), clicked `ignitions`, and `unit_counts`.
  - Uses `fireline.testworld` + `fireline.contracts` strictly; no dataset column names referenced.
  - Embeds per-step weather metadata inside `meta.weather` (additive meta field) so the UI wind compass reflects shifts accurately.
- Storage layer (`fireline/api/storage.py`): atomic writes, safe `run_id` regex validation.
- CLI (`fireline/api/__main__.py`): fast offline smoke check by default; `--serve` launches uvicorn.
- Tests (`fireline/api/test_api.py`): covers health, run discovery, replay contract, path traversal guard, all 3 scenarios + overrides, determinism, invalid scenario rejection, matched pair seed parity, results fallback/override, cleaning report pending/present, and static UI serving.

## How to run
```bash
# 1. Generate synthetic replay stand-in data (optional; API also creates runs via POST /simulate)
python -m fireline.testworld

# 2. Fast offline smoke check (< 20 s)
python -m fireline.api

# 3. Start server (serves both API and built web/dist/ UI at http://127.0.0.1:8000)
python -m fireline.api --serve --host 127.0.0.1 --port 8000
# or:
uvicorn fireline.api.app:app --host 127.0.0.1 --port 8000
```

## Test results
- `python -m pytest -q`: `18 passed in 2.68s` (9 contract tests + 9 API tests).
- `python -m fireline.api`: `api smoke ok: 3 run(s), simulated 18 frames, burned=62.0 ha`.

## Known gaps / integration hooks for lead
- `fireline/api/simulator.py` currently uses a deterministic `testworld`-based stand-in spread rule (`meta.backend = "api_testworld_fallback"`). Once `fireline.sim`, `fireline.agents`, and `fireline.data` are merged, swap `simulate_replay()` inside `fireline/api/simulator.py` to invoke the real CA engine and policies while keeping the response schema identical.
- `GET /results` currently falls back to synthetic preview data until `fireline.eval` writes `runs/eval_summary.json` (expected shape: `{n_seeds, metric_keys, scenarios: {scenario: {metric: {mean, ci95_low, ci95_high, ci95_half, n}}}, wind_shift: {description, shift_step, baseline_greedy, optimised}}`).
- `GET /cleaning-report` awaits `runs/cleaning_report.json` from `fireline/data/`.
