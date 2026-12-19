# Adaption and copilot handoff

## What works

- `fireline/adaption/client.py` is the only SDK boundary. It loads `ADAPTION_API_KEY` from the process or local `.env`, keeps the key out of output, estimates and logs Adaptive Data jobs before launch, caches Responses API output in `runs/adaption_cache/`, and uses local fallbacks when the service is unavailable.
- `fireline/adaption/dataset.py` builds deterministic prompt/plan rows from seeded `fireline.testworld` traces, uploads them, estimates before adapting, refuses estimates above 100 credits, prevents duplicate launches, waits for completion, and collects before/after quality scores.
- `fireline/adaption/api.py` provides `GET /adaption/quality` for the Data Quality panel.
- `fireline/copilot/commander.py` builds situation summaries from shared contracts, generates six-line SITREPs and assignment explanations, and grounds wind what-ifs in the injected local simulator callback.
- `fireline/copilot/api.py` provides `GET /copilot/sitrep` and `POST /copilot/ask`. The API owner must mount both routers and pass its live context, local `run_scenario(overrides)`, and current metrics callbacks.
- Gemma 4 31B produced an online SITREP successfully, and that response was served again from disk with SDK access disabled. Qwen 3.5 397B returned incomplete responses at the tested output caps, so Gemma is the default. Set `FIRELINE_ADAPTION_MODEL` to override it.

## Run

With Python and the allowed dependencies installed (`pip install adaption fastapi`):

```powershell
python -m fireline.adaption.dataset build --rows 1200 --seed 0
python -m fireline.adaption.dataset upload
python -m fireline.adaption.dataset estimate
python -m fireline.adaption.dataset start
python -m fireline.adaption.dataset wait --timeout 1800
```

`start` repeats the estimate, logs it, and launches only when it is at most 100 credits. It refuses to start a second run when the manifest already records one. Use `python -m fireline.adaption.dataset collect` to poll status and evaluation without waiting.

Mount the routers in the serving app:

```python
app.include_router(create_quality_router())
app.include_router(create_copilot_router(commander, context_provider,
                                         scenario_runner, metrics_provider))
```

## Adaptive Data run and credits

- Uploaded 1,200 synthetic rows from 25 seeded `testworld` proxy runs. No raw fire dataset was uploaded. The source labels explicitly identify the toy replay and placeholder policy.
- Adaptive Data run `dataset-0d2f20dd-f780-4ff6-b2a7-1ce0c8d593d1-1797688128466` was launched after a 12-credit estimate. The last poll reported `running`, 0% progress (0/1,200 rows); run `wait` or `collect` to get evaluation scores.
- The SDK's documented status model omits final consumed credits. The client also checks unmodeled raw status fields and logs a final amount if the service returns one. At the last poll, no actual-charge field was available; the 12-credit estimate is recorded in `log.txt` twice (standalone estimate and launch-time re-estimate).
- Responses API calls do not offer `estimate=True`. Their token counts are logged in `runs/adaption_usage.json`, with credits derived from Adaption's published model token rates. Two early Qwen probes occurred before usage persistence was fixed; `log.txt` records that their exact usage is unavailable.

## Verification and gaps

- `uv run --no-project --offline --with pytest --with numpy --with pandas --with fastapi python -m pytest -q`: 22 passed. The command was rerun after adding the progress fields to the quality response.
- Local `__main__` smoke runs passed for the client, dataset builder, quality endpoint, commander, and copilot routes.
- The current generated examples are only a bootstrap. Regenerate them from production physics and optimiser runs when those modules are available, then estimate a new adaptation before launch.
- AutoScientist/LoRA distillation remains the optional stretch goal. It needs its own estimate and must stay below the brief's 500-credit training cap.
