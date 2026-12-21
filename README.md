# FIRELINE

FIRELINE simulates a wildfire on real terrain near Ooty, India, and decides where crews should go.
It learns where fires start, spreads them with a wind- and slope-driven physics model, and dispatches units.
On the main mission its optimiser burns about 26% less land than nearest-fire-first dispatch.
For the bonus mission, **THE BLACKOUT**, it rebuilds the hidden fire from late, conflicting sensors and forecasts 30 and 60 minutes ahead.
It runs fully offline, and this page says where it fails as well as where it works.

![Blackout tab: 60-minute spread forecast for BLIND02 at step 42](docs/img/blackout-tab.png)

## Results

<!-- GEN:headline -->
**Main mission**: 30 paired Monte Carlo seeds, mean ± 95% CI. `*` = paired CI excludes 0.

| Weather | Metric | No units | Greedy | Optimised | Optimised − greedy [95% CI] |
|---|---|---:|---:|---:|---:|
| Steady | Burned area (ha) | 538.5 ± 172.5 | 402.4 ± 148.3 | 298.3 ± 120.6 | -104.1 [-176.5, -31.6] * |
| Steady | Containment time (min) | 570.0 ± 79.3 | 455.0 ± 76.0 | 351.0 ± 79.2 | -104.0 [-157.8, -50.2] * |
| Steady | Resources used | 0.0 ± 0.0 | 150.4 ± 31.1 | 126.4 ± 34.4 | -24.0 [-44.2, -3.9] * |
| Steady | Travel (km) | 0.0 ± 0.0 | 44.6 ± 6.6 | 43.1 ± 9.3 | -1.5 [-7.5, +4.5] |
| Wind shift | Burned area (ha) | 1236.2 ± 204.4 | 775.0 ± 211.7 | 571.6 ± 231.4 | -203.4 [-368.3, -38.5] * |
| Wind shift | Containment time (min) | 643.3 ± 76.6 | 548.7 ± 94.7 | 429.7 ± 103.0 | -119.0 [-192.0, -46.0] * |
| Wind shift | Resources used | 0.0 ± 0.0 | 182.9 ± 37.3 | 142.8 ± 38.4 | -40.1 [-68.6, -11.6] * |
| Wind shift | Travel (km) | 0.0 ± 0.0 | 50.1 ± 7.8 | 56.2 ± 13.8 | +6.1 [-2.8, +15.1] |

**THE BLACKOUT, forecasts**: CAL01, leave-one-checkpoint-out, mean of 5 checkpoints. Lower Brier is better.

| Target | Our filter: Brier | Best baseline: Brier | Our filter: AUC | Best baseline: AUC |
|---|---:|---:|---:|---:|
| Burning now | **0.0581** | 0.1193 | **0.843** | 0.557 |
| Affected now | **0.1246** | 0.2680 | **0.950** | 0.689 |
| Newly affected, 30 min | **0.0405** | 0.0445 | **0.817** | 0.484 |
| Newly affected, 60 min | **0.0681** | 0.0817 | **0.829** | 0.484 |

**THE BLACKOUT, containment**: burned ha, 30 paired posterior samples, mean [95% CI].

| Scenario | Units sent at | No units | Greedy | Optimised | Greedy − no units | Optimised − greedy |
|---|---|---:|---:|---:|---:|---:|
| BLIND01 | step 0 | 3142 [3080, 3204] | 2140 [1644, 2637] | 1878 [1294, 2462] | -1002 [-1471, -532] | -263 [-733, +208] |
| BLIND01 | step 18 | 2834 [2767, 2901] | 2788 [2698, 2877] | 2819 [2756, 2883] | -46 [-104, +12] | +32 [-16, +79] |
| BLIND02 | step 0 | 2737 [2680, 2795] | 2198 [1858, 2538] | 2421 [2156, 2686] | -539 [-849, -230] | +223 [+12, +434] |
| BLIND02 | step 18 | 2944 [2900, 2988] | 2917 [2865, 2968] | 2928 [2883, 2974] | -27 [-67, +13] | +12 [-22, +45] |

**Where it does not work:** the optimiser has no demonstrated advantage over greedy on the Blackout, and the filter loses the fire at CAL01 checkpoint 54 (no better than the baselines there). See [Limitations](docs/TECHNICAL.md#4-limitations).
<!-- /GEN:headline -->

All numbers: [docs/RESULTS.md](docs/RESULTS.md). Method and limitations:
[docs/TECHNICAL.md](docs/TECHNICAL.md).

## Quick start

```bash
pip install -r requirements.txt && (cd web && npm run build) && FIRELINE_OFFLINE=1 python -m fireline.api --serve
```

Then open http://127.0.0.1:8000/#blackout. This needs Python 3.11 and Node.js. **Offline:** once
installed, nothing needs a network connection: no CDN, no map tiles, no API keys.

## Evidence for each criterion

The tables in this section and in Results are generated from `docs/RESULTS.md` and `docs/evidence/`
by `python tools/build_readme.py`; `--check` fails if they drift.

<!-- GEN:evidence -->
### Evaluation criteria

| Criterion | Result | Evidence |
|---|---|---|
| **Data quality & preprocessing** | FIRMS: 13,718 raw detections → 7,463 after removing 5,176 cross-satellite duplicates and 1,075 low-confidence ones. Blackout thermal: 1,354 duplicates and 4,328 invalid readings removed, 54,851 kept | [cleaning_report.json](docs/evidence/cleaning_report.json), [blackout_cleaning_report.json](docs/evidence/blackout_cleaning_report.json), [schema.yaml](fireline/config/schema.yaml) |
| **Predictive model performance & validation** | Ignition ROC-AUC 0.869 (LightGBM) vs 0.822 (logistic) under 4-fold spatial-block CV. A month-only seasonality baseline already reaches 0.834, so the gain beyond seasonality is +0.035; within Feb-May the AUC is 0.740 | [model_metrics.json](docs/evidence/model_metrics.json), [model HANDOFF](fireline/model/HANDOFF.md) |
| **Simulation logic accuracy & consistency** | Physics tests: wind, slope, moisture, firebreaks, and same seed = same run. Assimilation check on one real fire (9 detections, 3 passes): mean IoU 0.33 → 0.76, scored right after each update, so it shows the update works, **not** forecast skill. Unassisted next-day spread on 15 real events is weak: mean IoU 0.265 vs 0.652 for persistence | [test_engine.py](fireline/sim/test_engine.py), [real_event_assimilation.json](docs/evidence/real_event_assimilation.json), [physics HANDOFF](fireline/sim/HANDOFF.md) |
| **Resource allocation & coordination efficiency** | Optimised vs greedy, burned ha: -104.1 [-176.5, -31.6] steady, -203.4 [-368.3, -38.5] wind shift, while using fewer resources (-24.0 [-44.2, -3.9] and -40.1 [-68.6, -11.6]). All four are significant | [RESULTS.md](docs/RESULTS.md), [policies.py](fireline/agents/policies.py) |
| **Total burned area & containment time** | Steady: 298.3 ± 120.6 ha vs 402.4 ± 148.3 greedy; 351.0 ± 79.2 min vs 455.0 ± 76.0. Wind shift: 571.6 ± 231.4 ha vs 775.0 ± 211.7; 429.7 ± 103.0 min vs 548.7 ± 94.7 | [RESULTS.md](docs/RESULTS.md), `python -m fireline.pipeline --raw data/raw --run real` |
| **Resource consumption & unit travel distance** | Resources: -16.0% steady, -21.9% wind shift vs greedy. Travel shows no significant difference: -1.5 [-7.5, +4.5] km and +6.1 [-2.8, +15.1] km | [RESULTS.md](docs/RESULTS.md) |
| **Adaptability to changing conditions** | Mid-run wind shift: -26.2% burned vs greedy. Twist rehearsal with every column renamed, units changed and 10% of rows dropped: the first run failed and exposed two bugs; after fixing them, it re-ran in 4m17s with only `schema.yaml` edited. Blackout: two wind shifts per scenario | [RESULTS.md](docs/RESULTS.md), [make_fake_twist.py](tools/make_fake_twist.py), [log.txt](log.txt) (2026-12-19, rehearsal runs 1 and 2) |
| **Functional implementation & technical understanding** | 264 tests pass offline in a clean clone, 0 fail, 2 skipped. Known failures are documented, not hidden | [pytest_clean_clone.txt](docs/evidence/pytest_clean_clone.txt), [TECHNICAL.md](docs/TECHNICAL.md) |

### Technical requirements

| Requirement | Result | Evidence |
|---|---|---|
| **Preprocessing** | Unit conversion, de-duplication, imputation, one schema file | [fireline/data/](fireline/data) |
| **Predictive modelling** | Ignition risk (AUC 0.869); learned spread kernel for the Blackout (AUC 0.833) | [model HANDOFF](fireline/model/HANDOFF.md) |
| **Physics simulation** | Wind-, slope- and moisture-driven cellular automaton, 64 × 64, 100 m, 10 min; 300 steps in about 0.23 s | [engine.py](fireline/sim/engine.py) |
| **Multi-agent coordination** | 4 unit types with speed, capacity, cooldown and slope limits; units never enter burning cells (tested) | [units.py](fireline/agents/units.py), [test_agents_eval.py](tests/test_agents_eval.py) |
| **Optimisation** | Look-ahead re-planning: -25.9% burned vs greedy (steady) | [policies.py](fireline/agents/policies.py) |
| **Visualisation** | Offline dashboard: Live, Compare, Results, Data quality, Blackout | [web/](web), [screenshot](docs/img/compare-tab.png) |
| **Evaluation** | 30 paired seeds, 95% CIs, no-units and greedy baselines | [RESULTS.md](docs/RESULTS.md), [runner.py](fireline/eval/runner.py) |

### Blackout objectives

| Objective or rule | Result | Evidence |
|---|---|---|
| **Reconstruct the hidden wildfire state** | Burning now: Brier 0.0581; affected now: 0.1246 (best baselines 0.1193 and 0.2680). Fails at CAL01 checkpoint 54 | [particle_filter.py](fireline/sim/particle_filter.py), [RESULTS.md](docs/RESULTS.md) |
| **Detect and manage unreliable multi-source data** | Per-source reliability learned from CAL01 (burning AUC 0.903 to 0.977); evidence halves at 60 min of age; `quality_hint` tested and ignored (AUC 0.558) | [blackout_ml.py](fireline/model/blackout_ml.py), [model HANDOFF](fireline/model/HANDOFF.md) |
| **Cell-level probabilities; 30/60-min forecasts** | AUC 0.843 / 0.950 / 0.817 / 0.829 (burning / affected / 30 min / 60 min). 40,960 blind rows | [predictions_BLIND01.csv](outputs/blackout/predictions_BLIND01.csv), [predictions_BLIND02.csv](outputs/blackout/predictions_BLIND02.csv) |
| **Optimise containment under uncertainty** | Sending units at step 0 saves 1002 ha (BLIND01) and 539 ha (BLIND02) with greedy dispatch; at step 18 nothing measurable. The optimiser does not beat greedy here | [RESULTS.md](docs/RESULTS.md), [containment.json](outputs/blackout/containment.json) |
| **Rule: only packets available by the checkpoint** | Test poisons every later packet; predictions must stay bit-identical | [test_blackout.py](fireline/blackout/test_blackout.py) |
| **Rule: core runs offline** | Clean clone with the network blocked: tests, main pipeline and Blackout predictions ran; blind CSVs were byte-identical | `FIRELINE_OFFLINE=1`, [TECHNICAL.md](docs/TECHNICAL.md) |
<!-- /GEN:evidence -->

## Setup in detail

```bash
python -m venv .venv && . .venv/Scripts/activate      # Windows Git Bash; use bin/activate elsewhere
pip install -r requirements.txt
cd web && npm run build && cd ..                        # needs Node.js; offline UI build, no CDN
```

**Data.** The main-mission inputs are in the repo under `data/raw/` (sources: README_DATA.md).
`data/raw_twist/` is the organisers' synthetic Blackout benchmark. It is not included in this repo:
to rerun the Blackout, copy the released files there, keeping the `core_reference/` subfolder. Our
predictions and results from it are in `outputs/blackout/`. The pipelines send no data anywhere. The Adaption work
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
- **THE BLACKOUT:** `data/raw_twist/` is the organisers' synthetic Ooty Hacks benchmark. The files are
  not in this repo; `outputs/blackout/` contains results derived from them.

We resampled the elevation, land-cover and weather data onto our 100 m grid and 10-minute steps,
and derived slope, aspect and fuel from them.

## Layout

```
fireline/  contracts.py  data/  model/  sim/  agents/  eval/  api/  copilot/  adaption/
           blackout/     # Blackout pipeline, scoring, baselines, containment, sanity checks
web/       offline UI        docs/  RESULTS.md TECHNICAL.md        outputs/blackout/
docs/evidence/  source files behind the README tables        tools/build_readme.py
```
