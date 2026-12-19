# Midnight twist playbook

Goal: new dataset in, full results out, in under 30 minutes.

## Rehearse before midnight (23:00–23:45)
1. Make a "fake twist": copy your dataset, rename every column, change units on two of them (°C -> °F, m/s -> km/h), drop 10% of rows, duplicate 5%, shuffle row order.
2. Run the one-command pipeline on it. Fix whatever breaks. Time it.

## At 00:00
1. Drop files in data/raw_twist/. Run `python -m fireline.data.profile --raw data/raw_twist`.
2. Lead (Claude) edits config/schema.yaml only. If a new kind of variable appears (e.g. a new layer such as roads, water bodies, assets, a new unit type), add it as an optional layer: roads/water -> lower travel cost or natural firebreaks; assets -> raise priority in the value layer.
3. `python -m fireline.pipeline --raw data/raw_twist --run twist` (ingest -> train -> calibrate -> eval -> replay).
4. Regenerate the comparison table and screenshots. Note in the docs what changed and how the system adapted.

## If the twist is a rule change, not data
New constraint (fewer units, longer cooldowns, a no-go zone, a wind shift) -> it must be a config value in config/units.yaml or config/scenario.yaml, never code. Show before/after on the same seed.
