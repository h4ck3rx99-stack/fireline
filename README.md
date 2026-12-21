# FIRELINE

Wildfire simulation and containment decision support (Ooty Hacks 2026, Mission 01), plus the
12th-hour bonus mission **THE BLACKOUT**: reconstructing and forecasting the fire from unreliable,
late and conflicting sensors.

Everything core runs **fully offline** on a 64 x 64 grid (100 m cells, 10-minute steps). The
online Adaption AI layer (copilot + Adaptive Data scores) is optional and falls back gracefully.

Full method: [docs/TECHNICAL.md](docs/TECHNICAL.md). All numbers: [docs/RESULTS.md](docs/RESULTS.md).

## Setup (offline after install)

```bash
python -m venv .venv && . .venv/Scripts/activate      # Windows Git Bash; use bin/activate elsewhere
pip install -r requirements.txt
cd web && npm run build && cd ..                        # needs Node.js; offline UI build, no CDN
```

**Data.** The main-mission inputs are in the repo under `data/raw/` (sources: README_DATA.md). The
Blackout release is not redistributed: copy the organisers' files into `data/raw_twist/`, keeping
the `core_reference/` subfolder. Running the pipelines sends no data anywhere. The Adaption work
below did use online services: we uploaded training rows derived from our simulator and optimiser
runs, and the online copilot sends situation summaries. `FIRELINE_OFFLINE=1` turns that off.

## One command per mission

```bash
# Main mission: ingest -> train ignition model -> calibrate -> 30-seed evaluation -> replay
python -m fireline.pipeline --raw data/raw --run real

# THE BLACKOUT: clean -> fit kernel + sensor models -> particle filter -> forecast ->
# calibrate (leave-one-checkpoint-out on CAL01) -> BLIND predictions -> containment -> dashboard
python -m fireline.blackout --raw data/raw_twist          # ~19 min on our laptop
python -m fireline.blackout.sanity                          # front vs wind, +90 deg rotation, calibration
```

Blackout deliverables: `outputs/blackout/predictions_BLIND01.csv`, `predictions_BLIND02.csv`
(`scenario_id, cutoff_step, cell_id, p_burning_now, p_affected_now, p_new_affected_3,
p_new_affected_6`), CAL01 scores, containment tables and dashboard JSON.

## Dashboard

```bash
FIRELINE_OFFLINE=1 python -m fireline.api --serve --host 127.0.0.1 --port 8000
```

In PowerShell, set `$env:FIRELINE_OFFLINE = "1"` first. In a fresh clone the Blackout tab works
straight away from the committed `outputs/blackout/`; run the main pipeline once to fill the Live,
Compare and Results tabs (`runs/` is not committed).

Open http://127.0.0.1:8000. Tabs: Live, Compare, Results, Data quality, **Blackout** (observed
packets, reconstructed state, uncertainty, +30/+60 min forecasts, containment plans, CAL01 scores).

## Tests

```bash
FIRELINE_OFFLINE=1 python -m pytest -q
```

Includes the Blackout hard-rule test: every packet that arrives after a cutoff is poisoned, and the
predictions must not change. It needs `data/raw_twist/` and is skipped without it.

## Headline results (details and caveats in docs/RESULTS.md)

- **Main mission (30 seeds, paired):** the optimiser burns 26% less than greedy dispatch in steady
  wind (-104 ha [-177, -32]) and 26% less under a mid-run wind shift (-203 ha [-368, -39]).
- **Blackout forecasts (CAL01, leave-one-checkpoint-out):** the particle filter beats both
  baselines (latest reading; our original simulator without assimilation) on Brier and log loss
  for all four targets on average. **Weak spot:** checkpoint 54, where
  the filter loses the fire on CAL01 and is no better than the baselines. BLIND does not show that
  collapse, but its step-54 predictions vary by seed and are flagged low-confidence.
- **Blackout containment:** dispatching at step 0 saves 300-1,260 ha; dispatching at step 18 saves
  nothing measurable. **Time-to-dispatch matters more than dispatch strategy under uncertainty.**
  The optimiser is not better than greedy on the Blackout; we do not claim an advantage there.

## Adaption AI

- **Copilot (online):** SITREPs, explanations and what-ifs that call our simulator as a tool;
  cached and falling back to a template offline.
- **Adaptive Data:** quality scores for our training data, shown in the Data quality tab.
- **Offline commander:** a Qwen3.5-2B LoRA trained with Adaption AutoScientist (run r2, platform
  win rate 0.245) is the offline commander model. It outputs JSON assignment plans only, so by
  design its JSON never reaches the SITREP (template text is used offline) and it never decides
  unit moves; the optimiser does. It is **off by default**; `FIRELINE_COMMANDER=1` loads it (needs
  `fireline/copilot/requirements-local.txt`, the weights and ideally a GPU). A planned r3 retrain was skipped.

## Data sources and attribution

- **Active fire detections:** NASA FIRMS (VIIRS 375 m). We acknowledge the use of data from NASA's
  Fire Information for Resource Management System (FIRMS) (https://earthdata.nasa.gov/firms), part
  of NASA's Earth Science Data and Information System (ESDIS).
- **Elevation:** Copernicus DEM GLO-30. © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH
  2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved.
- **Land cover:** ESA WorldCover 10 m 2021, © ESA WorldCover project / contains modified Copernicus
  Sentinel data (2021) processed by the ESA WorldCover consortium. CC BY 4.0
  (https://creativecommons.org/licenses/by/4.0/).
- **Weather:** Weather data by Open-Meteo.com (https://open-meteo.com/). CC BY 4.0.
- **THE BLACKOUT:** the files expected in `data/raw_twist/` are the organisers' Ooty Hacks dataset.
  They are not in this repo; `outputs/blackout/` contains results derived from them.

We resampled the elevation, land-cover and weather data onto our 100 m grid and 10-minute steps,
and derived slope, aspect and fuel from them.

## Layout

```
fireline/  contracts.py  data/  model/  sim/  agents/  eval/  api/  copilot/  adaption/
           blackout/     # Blackout pipeline, scoring, baselines, containment, sanity checks
web/       offline UI        docs/  RESULTS.md TECHNICAL.md        outputs/blackout/
```
