Read AGENTS.md first. Contracts: fireline/contracts.py (replay_to_json is the UI contract); synthetic data and a fake replay: `python -m fireline.testworld` -> runs/testworld/replay*.json. You own fireline/copilot/ and fireline/adaption/. Branch: agent/adaption.
Adaption use is MANDATORY and judged. It must be meaningful, visible in the UI, and must not break the offline core.

Setup: `pip install adaption` (SDK >= 0.16.0), key in env `ADAPTION_API_KEY` (Settings > API keys). Never commit the key.
Every call goes through `fireline/adaption/client.py`, which: estimates credits first where the API allows it, logs credits used to runs/adaption_usage.json, caches responses to runs/adaption_cache/, and returns a cached or template fallback when offline. The simulation must never wait on Adaption.

## 1. Incident Commander copilot (must ship)
`fireline/copilot/commander.py`, Adaption Responses API (`client.responses.create(model=..., instructions=..., input=...)`, try `qwen3.5-397b`).
- Input: a compact JSON situation summary built by us (fire perimeter size and growth rate, wind, top-5 risk zones, unit positions/status/cooldowns, the optimiser's current assignments and their scores).
- Output: a 6-line SITREP + one-sentence reason for each unit assignment, plus warnings ("wind shift in 30 min puts zone C at risk").
- What-if: the user types "what if wind turns north-east at 40 km/h?"; the copilot calls OUR simulator via a tool (`run_scenario(overrides)` -> metrics), then compares it with the current plan. Explanations come from real sim numbers, never invented ones.
- UI: a side panel in the replay screen (frontend agent consumes GET /copilot/sitrep and POST /copilot/ask).

## 2. Adaptive Data on our data (must ship)
- If the provided datasets have text fields (incident notes, cause descriptions, reports), upload them (`client.datasets.upload_file`), adapt them, and use the cleaned text as features (cause category, etc.).
- Build a dataset from our own runs: prompt = situation summary JSON, completion = the optimiser's plan + rationale. Generate 1–3k rows from Monte Carlo runs. Upload it, adapt it, then pull `client.datasets.get_evaluation(dataset_id)` scores before and after and show them in the Data Quality panel.

## 3. Distilled offline commander (stretch, start early because training takes time)
Train with AutoScientist on the dataset from step 2, using a small base model (Qwen 3.5 0.8B or Gemma 3 4B). Download the LoRA checkpoint (`client.autoscientist...download`), load it locally with transformers + peft on the laptop GPU, and use it as the offline fallback for the copilot. Pitch: "the commander was trained by our own simulator, through Adaption, and runs with no internet."
At the twist: regenerate the dataset on the new data and re-adapt = the platform literally adapts.

Always run `estimate=True` before any adapt or train job and report the credits to the lead before launching. Budget: 1,250 credits TOTAL (solo entry). Keep 400 in reserve for the twist. Ask the lead before any job estimated above 100 credits. Only start AutoScientist if its estimate is under 500.
Done = copilot works online + cached fallback works with Wi-Fi off + HANDOFF.md with the credits spent.
