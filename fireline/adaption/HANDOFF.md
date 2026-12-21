# Adaption and copilot handoff

## What works

- `dataset.py` builds prompt/completion rows from local `load_world("raw", "data/raw")` runs. Each trace uses `runner.run_one("optimised", ...)`; a temporary policy wrapper captures the optimizer's returned `Action` objects, and `situation_summary` supplies each prompt. Completion labels are the actual assignments and `Action.reason` strings. Raw source files are not uploaded.
- The current local dataset has 1,632 rows from 8 seeds, 3 recorded weather windows, and lean/full fleet sizes. The prompt omits assignments so labels remain in the completion. The row count can vary when the engine ends a run early.
- `dataset upload`, `estimate`, and `start` manage Adaptive Data. Estimates are appended to the root `log.txt` before launch, launches above 100 credits are withheld, and collection refreshes before/after quality and reported spend for the current run and prior runs.
- `GET /adaption/quality` refreshes status and evaluation separately for the toy and real optimiser datasets, including evaluations published while a run is still `running`. It writes both records and a UTC `cached_at` timestamp to `runs/adaption_quality_cache.json`; with `FIRELINE_OFFLINE=1` it serves that cache. If the new cache is absent, it reads the legacy manifest as an offline migration fallback.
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

- Toy dataset `13c2a1a4-267e-466f-b11f-deead5c7efd0` (`wildfire_unit_assignments`, 1,200 rows) reports `running`, 1,000/1,200 rows (83%). Its evaluation reports score 9.0 to 9.3, grade A to A (3.3% improvement).
- Real optimiser dataset `75328751-9854-4c0b-a7fc-55711aedd64d` has 1,632 rows and reports `running`, 0/1,632. Its evaluation is pending.
- The refreshed cache at `runs/adaption_quality_cache.json` was written at `2026-12-19T17:55:37.522600+00:00`; it contains both platform records. The dashboard's legacy scalar fields select the first dataset with an evaluation, while `datasets` exposes both records.
- The SDK has no general billing/usage resource. Dataset status/evaluation contain no charge amount; response retrieval for the logged response IDs returned 404. The API's document-preprocessing credit endpoint rejects these CSV datasets. Do not treat estimates as charges.

## Verification and known gaps

- `pytest -q fireline/adaption fireline/copilot`: 16 passed, including the offline guard and shared situation summary tests.
- Smoke runs passed for the dataset builder, quality endpoint, client, commander, and copilot router. Dataset smoke uses a short real optimizer run and makes no API calls.
- Full suite under `FIRELINE_OFFLINE=1`: 128 passed.
- The real Adaptive Data run remains pending. Offline copilot responses remain available while Adaption is unavailable.

## Round 2: local commander and raw dataset retry

- `LocalCommander` lazily loads Transformers + PEFT, prefers CUDA when present, and falls back to CPU. It uses `Qwen/Qwen3.5-2B` by default; set `FIRELINE_COMMANDER_BASE_MODEL` to override it and `FIRELINE_COMMANDER_LORA_DIR` to point at the Adaption LoRA (default `runs/commander_lora`). Model/tokenizer loading is local-only.
- **Update (submission):** the local commander is OFF by default and opt-in via `FIRELINE_COMMANDER=1`. Its JSON never reaches SITREP or answer text, so with it off the order below is online, cached, template.
- Copilot generation returns `source` as `online`, `offline_commander`, `cache`, or `template`; the API also returns `source_label="offline commander (Adaption-trained)"` for the local model. The order is online Adaption, local LoRA, cached response, then template. Set `FIRELINE_OFFLINE=1` to avoid all network calls and `.env` reads and try the local LoRA first.
- The human-launched AutoScientist run `987b0723-bb5e-4f39-9d5d-e0de13410440` succeeded on dataset `0542f6da-4994-4f3d-83f8-dfdd04598679`: Qwen/Qwen3.5-2B, LoRA rank 32/alpha 64, 3 SFT epochs, learning rate 1e-4, no augmentation. **The platform best win rate was 0.245 (exactly 0.2454), below the 0.7 target.** The human reported a 0-credit voucher charge. The adapter is in the ignored `runs/commander_lora/` folder; its adapter configuration points to `togethercomputer/Qwen3.5-2B` and targets the attention/MLP projection modules. No new paid job was started.
- Qwen3.5-2B base weights were downloaded to the ignored `fireline/copilot/base_model/` folder. The local runtime was verified with Transformers 5.27.1, PEFT 0.22.0, torch 2.9.1+cu128, and the RTX 5050 in bfloat16. The model loads through `AutoModelForImageTextToText` for its conditional-generation architecture, then `PeftModel`; tokenizer and model loads are local-only. The CUDA runtime warns that optional fused Mamba kernels are absent and uses reference PyTorch kernels.
- JSON plan outputs are accepted only when they parse as an object with an `assignments` list; each assignment must include a unit, action, two-number target, reason, and a unit present in the situation. Malformed or unusable JSON returns no local answer, so the gateway continues to cache and then template. The 50 evaluation outputs were all valid/usable, so there were no evaluation-time fallback rows; invalid JSON rejection is covered by tests.
- `evaluate_local_commander.py --run --count 50` evaluated fresh optimiser traces built with seeds 1000-1001. The recorded training dataset uses seeds 0-7; overlap was zero. Commander: valid JSON 100% (50/50), exact per-unit action+target agreement 94.0% (188/200 decisions), mean generation latency 4,133.58 ms. Template baseline: valid JSON 0%, agreement 92.5% (185/200), mean latency 0.034 ms. Only 15 optimiser assignments occurred across four of the 50 situations, so the all-unit agreement is dominated by no-action decisions. Model+adapter load time was 21.88 seconds. These are a small held-out check, not a broad performance claim.
- The first retry upload (`2b9d8a1f-5eba-4db9-98f5-048c47f01009`) used the SDK default processing mode and reported `awaiting_input`; no adapt/train endpoint was called. A corrected raw-mode upload of the existing local 1,632-row optimiser CSV (`processing_mode="raw"`, prompt/completion column mapping) created dataset `9a2d09fe-561c-4d6a-af84-6a8beab0baf2`. It reached `succeeded` with 1,632/1,632 rows at the first five-minute status poll. Raw mode did not launch Adapt.
- For raw dataset `9a2d09fe-561c-4d6a-af84-6a8beab0baf2`, Adapt `estimate=True` returned 17 credits and that estimate is in root `log.txt`. The lead approved run `dataset-87a58b74-c54e-4f52-b680-186a3c02ccb1-1797707477617`; the human later reported it finished, but the latest platform quality read returned `running` with no evaluation scores, so this worktree has no final platform scores to publish for it. The refreshed quality endpoint includes the dataset. AutoScientist `recommend_hyperparams` returned a zero-augmentation LoRA plan in `autoscientist_plan.json`; the human launched a separate run listed above. No additional run was launched here.
- Full offline suite after local commander integration: `FIRELINE_OFFLINE=1 uv run ... python -m pytest -q`: 149 passed, 1 skipped, 13 warnings in 106.53 seconds. The skipped test requires a test-specific checkpoint/GPU environment. `FIRELINE_OFFLINE=1` is the exact environment variable for offline API tests.
