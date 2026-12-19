# Adaption and copilot handoff

## What works

- `dataset.py` builds prompt/completion rows from local `load_world("raw", "data/raw")` runs. Each trace uses `runner.run_one("optimised", ...)`; a temporary policy wrapper captures the optimizer's returned `Action` objects, and `situation_summary` supplies each prompt. Completion labels are the actual assignments and `Action.reason` strings. Raw source files are not uploaded.
- The current local dataset has 1,632 rows from 8 seeds, 3 recorded weather windows, and lean/full fleet sizes. The prompt omits assignments so labels remain in the completion. The row count can vary when the engine ends a run early.
- `dataset upload`, `estimate`, and `start` manage Adaptive Data. Estimates are appended to the root `log.txt` before launch, launches above 100 credits are withheld, and collection refreshes before/after quality and reported spend for the current run and prior runs.
- `GET /adaption/quality` returns latest quality, progress, credits, and history, so completed runs remain visible after a replacement dataset is uploaded.
- Copilot context can be supplied as canonical `situation_summary` output or as live grid/weather/unit inputs, which the route converts with `situation_summary`. Wind what-ifs call `runner.run_one("optimised", ...)` using a real simulation context. Adaption inference remains cached and falls back locally when offline.
- Set `FIRELINE_OFFLINE=1` to force offline behavior. In this mode the Adaption client does not inspect `ADAPTION_API_KEY` or read `.env`, never constructs or calls the SDK, and serves a cached response or the local template.

## How to run

Build, upload, estimate, then start:

```powershell
python -m fireline.adaption.dataset build --seeds 8 --world raw --raw data/raw --out runs/adaption_real_training.csv
python -m fireline.adaption.dataset upload --file runs/adaption_real_training.csv
python -m fireline.adaption.dataset estimate
python -m fireline.adaption.dataset start
python -m fireline.adaption.dataset collect
```

`collect` polls the current run and every preserved earlier run. Mount the copilot router with a situation provider and a simulation context provider containing `grid0`, a weather forecast, a deterministic `seed`, and optionally scenario config, unit types, fleet, and high-risk mask. Run API tests with `$env:FIRELINE_OFFLINE = '1'` in PowerShell (or `FIRELINE_OFFLINE=1` in other shells); Adaption and Copilot test directories also set this automatically through autouse fixtures.

## Adaptive Data runs and credits

- Earlier toy run `0d2f20dd-f780-4ff6-b2a7-1ce0c8d593d1` (run ID `dataset-0d2f20dd-f780-4ff6-b2a7-1ce0c8d593d1-1797688128466`) reports `running`, 1,000/1,200 rows (83%). Its evaluation endpoint reports score 9.0 to 9.3, grade A to A (3.3% improvement). Its status/evaluation APIs expose no consumed-credit field.
- Real-run dataset `58846a6c-491d-4e1f-9b13-dcd612cff6ad` was estimated at 17 credits, below the 100-credit limit, then launched as run `dataset-58846a6c-491d-4e1f-9b13-dcd612cff6ad-1797693074522`. The estimate is logged twice: standalone and launch-time. Latest status is `running`, 0/1,632 rows; evaluation is not ready and no consumed-credit field is exposed.
- The SDK has no general billing/usage resource. Dataset status/evaluation contain no charge amount; response retrieval for the logged response IDs returned 404. The API's document-preprocessing credit endpoint rejects these CSV datasets. Do not treat the estimates as charges.
- Four Responses API usage records total 0.0027865 rate-calculated credits. `log.txt` has one additional 0.00016006 inference spend without a matching usage record, and an older note records two unpriced Qwen probes. The log therefore reports known-only credits and an unknown exact remaining balance from the 1,250-credit budget.

## Verification and known gaps

- `pytest -q fireline/adaption fireline/copilot`: 16 passed, including the offline guard and shared situation summary tests.
- Smoke runs passed for the dataset builder, quality endpoint, client, commander, and copilot router. Dataset smoke uses a short real optimizer run and makes no API calls.
- Full suite under `FIRELINE_OFFLINE=1`: 120 passed.
- The real Adaptive Data run remains pending. Offline copilot responses remain available while Adaption is unavailable.
