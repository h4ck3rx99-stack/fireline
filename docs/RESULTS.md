## FIRELINE comparison: run `final2`

**World: `raw`**

### Steady wind (n = 30 seeds per scenario, mean ± 95% CI)

| Metric | No intervention | Greedy baseline | Optimised | Opt vs none | Opt vs greedy | Paired opt − greedy [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Burned area (ha) | 538.5 ± 172.5 | 402.4 ± 148.3 | 298.3 ± 120.6 | -44.6% | -25.9% | -104.1 [-176.5, -31.6] * |
| Containment time (min) | 570.0 ± 79.3 | 455.0 ± 76.0 | 351.0 ± 79.2 | -38.4% | -22.9% | -104.0 [-157.8, -50.2] * |
| Resources used | 0.0 ± 0.0 | 150.4 ± 31.1 | 126.4 ± 34.4 | n/a | -16.0% | -24.0 [-44.2, -3.9] * |
| Travel (km) | 0.0 ± 0.0 | 44.6 ± 6.6 | 43.1 ± 9.3 | n/a | -3.3% | -1.5 [-7.5, +4.5] |

`*` = paired 95% CI excludes 0. Resources/travel are 0 for no intervention, so % vs none is n/a.

### Mid-run wind shift (adaptability) (n = 30 seeds per scenario, mean ± 95% CI)

| Metric | No intervention | Greedy baseline | Optimised | Opt vs none | Opt vs greedy | Paired opt − greedy [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Burned area (ha) | 1236.2 ± 204.4 | 775.0 ± 211.7 | 571.6 ± 231.4 | -53.8% | -26.2% | -203.4 [-368.3, -38.5] * |
| Containment time (min) | 643.3 ± 76.6 | 548.7 ± 94.7 | 429.7 ± 103.0 | -33.2% | -21.7% | -119.0 [-192.0, -46.0] * |
| Resources used | 0.0 ± 0.0 | 182.9 ± 37.3 | 142.8 ± 38.4 | n/a | -21.9% | -40.1 [-68.6, -11.6] * |
| Travel (km) | 0.0 ± 0.0 | 50.1 ± 7.8 | 56.2 ± 13.8 | n/a | +12.3% | +6.1 [-2.8, +15.1] |

`*` = paired 95% CI excludes 0. Resources/travel are 0 for no intervention, so % vs none is n/a.

_Source: `python -m fireline.pipeline --raw data/raw --run final2` (2m32s, real Ooty grid, ROS-tuned physics, spatially varying ML ignition risk). Paired CI = same seeds, ignitions and weather for both policies. Previous run `final` (flat ignition risk) gave -34% burned / -104 min (steady)._

<!-- BLACKOUT:BEGIN -->
## THE BLACKOUT (twist): state estimation + 30/60-min forecast

CAL01 scored leave-one-checkpoint-out (sensor model and calibrator never see the scored checkpoint's truth). Burnable cells only. Hard rule enforced: only packets with available_step <= cutoff (poison test in fireline/blackout/test_blackout.py).

### CAL01 mean over 5 checkpoints (lower Brier / log loss is better)

| target | model | Brier | log loss | AUC |
|---|---|---|---|---|
| p_affected_now | filter_calibrated | 0.1246 | 0.4051 | 0.950 |
| p_affected_now | filter_calibrated_capped | 0.1246 | 0.4051 | 0.950 |
| p_affected_now | filter_stagecal_capped | 0.1286 | 0.4515 | 0.951 |
| p_affected_now | filter_raw | 0.1446 | 0.6240 | 0.951 |
| p_affected_now | baseline_b_original_sim | 0.2680 | 2.0468 | 0.689 |
| p_affected_now | baseline_a_latest_reading | 0.3877 | 1.8273 | 0.640 |
| p_burning_now | filter_calibrated | 0.0581 | 0.2132 | 0.843 |
| p_burning_now | filter_calibrated_capped | 0.0581 | 0.2132 | 0.843 |
| p_burning_now | filter_stagecal_capped | 0.0584 | 0.2275 | 0.845 |
| p_burning_now | filter_raw | 0.0620 | 0.3113 | 0.845 |
| p_burning_now | baseline_b_original_sim | 0.1193 | 0.9462 | 0.479 |
| p_burning_now | baseline_a_latest_reading | 0.2896 | 1.3676 | 0.557 |
| p_new_affected_3 | filter_stagecal_capped | 0.0403 | 0.1680 | 0.819 |
| p_new_affected_3 | filter_calibrated | 0.0405 | 0.1607 | 0.817 |
| p_new_affected_3 | filter_calibrated_capped | 0.0405 | 0.1607 | 0.817 |
| p_new_affected_3 | filter_raw | 0.0410 | 0.2060 | 0.819 |
| p_new_affected_3 | baseline_a_latest_reading | 0.0445 | 0.2005 | 0.484 |
| p_new_affected_3 | baseline_b_original_sim | 0.0591 | 0.4734 | 0.474 |
| p_new_affected_6 | filter_stagecal_capped | 0.0672 | 0.2585 | 0.831 |
| p_new_affected_6 | filter_calibrated_capped | 0.0681 | 0.2473 | 0.829 |
| p_new_affected_6 | filter_calibrated | 0.0685 | 0.2512 | 0.829 |
| p_new_affected_6 | filter_raw | 0.0701 | 0.3210 | 0.831 |
| p_new_affected_6 | baseline_a_latest_reading | 0.0817 | 0.3370 | 0.484 |
| p_new_affected_6 | baseline_b_original_sim | 0.1151 | 0.9318 | 0.463 |

**Weak checkpoints (CAL01 LOCO):** the filter is not better than the best baseline or has AUC < 0.7 at checkpoint(s) 54: 54: p_affected_now Brier 0.384 vs best baseline 0.366, AUC 0.87; 54: p_burning_now Brier 0.095 vs best baseline 0.114, AUC 0.63; 54: p_new_affected_3 Brier 0.057 vs best baseline 0.055, AUC 0.53; 54: p_new_affected_6 Brier 0.103 vs best baseline 0.100, AUC 0.56. Diagnosis for checkpoint 54 (run 3, 4 seeds x 2 burn durations): the filter loses the fire. It estimates 106-1,112 affected cells against 2,060 true, and in the worst runs 84-92% of particles hold a fire that died early. Stale wind is NOT the cause: the newest wind packet in the network is 0 steps old at every cutoff. The same test on BLIND step 54 shows essentially no dead particles and the expected affected area grows at every checkpoint, but it varies widely by seed (BLIND01 1,369-1,942 cells, BLIND02 1,006-1,754): treat BLIND step-54 predictions as low-confidence.

### CAL01 per checkpoint (filter, calibrated)

| target | cutoff | Brier | log loss | AUC | positives |
|---|---|---|---|---|---|
| p_affected_now | 18 | 0.0110 | 0.0409 | 0.997 | 170 |
| p_affected_now | 30 | 0.0288 | 0.0968 | 0.991 | 569 |
| p_affected_now | 42 | 0.0657 | 0.2149 | 0.969 | 1211 |
| p_affected_now | 54 | 0.3835 | 1.2814 | 0.869 | 2060 |
| p_affected_now | 66 | 0.1340 | 0.3916 | 0.921 | 2920 |
| p_burning_now | 18 | 0.0142 | 0.0540 | 0.989 | 94 |
| p_burning_now | 30 | 0.0343 | 0.1144 | 0.960 | 209 |
| p_burning_now | 42 | 0.0611 | 0.1993 | 0.893 | 338 |
| p_burning_now | 54 | 0.0953 | 0.4002 | 0.627 | 404 |
| p_burning_now | 66 | 0.0855 | 0.2981 | 0.745 | 398 |
| p_new_affected_3 | 18 | 0.0147 | 0.0530 | 0.982 | 73 |
| p_new_affected_3 | 30 | 0.0275 | 0.0982 | 0.925 | 127 |
| p_new_affected_3 | 42 | 0.0485 | 0.1686 | 0.870 | 229 |
| p_new_affected_3 | 54 | 0.0568 | 0.2776 | 0.533 | 226 |
| p_new_affected_3 | 66 | 0.0550 | 0.2060 | 0.773 | 242 |
| p_new_affected_6 | 18 | 0.0261 | 0.0851 | 0.984 | 172 |
| p_new_affected_6 | 30 | 0.0502 | 0.1620 | 0.917 | 275 |
| p_new_affected_6 | 42 | 0.0779 | 0.2607 | 0.872 | 415 |
| p_new_affected_6 | 54 | 0.1032 | 0.4676 | 0.557 | 422 |
| p_new_affected_6 | 66 | 0.0850 | 0.2808 | 0.813 | 409 |

### Cleaning (counts per fix)

| fix | count |
|---|---|
| terrain.x_m_origin_aligned_rows | 4186 |
| terrain.x_m_center_aligned_rows | 0 |
| terrain.y_m_origin_aligned_rows | 4186 |
| terrain.y_m_center_aligned_rows | 0 |
| terrain.elevation_ft_to_m | 186 |
| terrain.fuel_density_minus_999 | 71 |
| terrain.fuel_density_nan | 71 |
| terrain.fuel_moisture_nan | 134 |
| terrain.duplicate_rows_removed | 90 |
| terrain.duplicate_exact_rows_removed | 90 |
| terrain.duplicate_conflicting_groups | 0 |
| terrain.fuel_density_imputed_cells | 70 |
| terrain.fuel_moisture_imputed_cells | 130 |
| terrain.fuel_imputation_global_fallback_cells | 0 |
| terrain.rock_cells_non_burnable | 206 |
| thermal.duplicate_rows_removed | 1354 |
| thermal.exact_duplicate_rows_removed | 1354 |
| thermal.conflicting_duplicate_groups | 0 |
| thermal.pct_to_fraction_rows | 27162 |
| thermal.value_minus_999_dropped | 2049 |
| thermal.value_negative_dropped | 356 |
| thermal.value_nan_dropped | 1923 |
| thermal.value_above_one_clipped | 684 |
| weather.duplicate_rows_removed | 171 |
| weather.exact_duplicate_rows_removed | 171 |
| weather.conflicting_duplicate_groups | 0 |
| weather.wind_speed_ms_minus_999 | 52 |
| weather.wind_speed_ms_negative_invalid | 44 |
| weather.kmh_to_ms | 1972 |
| weather.temp_c_minus_999 | 56 |
| weather.rh_pct_minus_999 | 61 |
| weather.rh_pct_negative_invalid | 40 |
| weather.wind_from_deg_minus_999 | 57 |
| weather.wind_from_deg_out_of_range | 129 |
| weather.rh_pct_above_100_clipped | 55 |
| weather.wind_speed_ms_nan | 273 |
| weather.temp_c_nan | 248 |
| weather.rh_pct_nan | 260 |
| weather.wind_from_deg_nan | 343 |
| climatology.wind_speed_ms_minus_999 | 0 |
| climatology.wind_speed_ms_negative_invalid | 0 |
| climatology.kmh_to_ms | 815 |
| climatology.wind_from_deg_minus_999 | 0 |
| climatology.temp_c_minus_999 | 0 |
| climatology.rh_pct_minus_999 | 0 |
| climatology.wind_from_deg_out_of_range | 0 |
| climatology.rh_pct_negative_invalid | 0 |
| climatology.rh_pct_above_100_clipped | 0 |
| climatology.wind_speed_ms_nan | 75 |
| climatology.wind_from_deg_nan | 0 |
| climatology.temp_c_nan | 0 |
| climatology.rh_pct_nan | 0 |
| climatology.duplicate_rows_removed | 35 |
| climatology.exact_duplicate_rows_removed | 35 |
| climatology.conflicting_duplicate_groups | 0 |
| resources.rows_loaded | 6 |
| transitions.nan_rows_dropped | 303 |
| thermal.rows_loaded | 54851 |
| weather.rows_loaded | 3916 |
| climatology.rows_loaded | 1536 |
| truth.rows_loaded | 20480 |
| transitions.rows_loaded | 11817 |

Run: `python -m fireline.blackout --raw data/raw_twist` (19.3 min, offline).
<!-- BLACKOUT-CONTAIN:BEGIN -->
### Blackout containment (learned-kernel dynamics, 6 resources.csv units)

Units dispatched at step 0 or at step 18 (first checkpoint) from their start cells; run to step 72. n = 30 posterior samples per row; no-units / greedy / optimised share identical samples and seeds. Weather after the dispatch step is unknown (hard rule): last available wind held. Mean [95% CI].

| scenario | dispatch step | policy | burned ha | containment min | contained | travel km | resources |
|---|---|---|---|---|---|---|---|
| BLIND01 | 0 | no_intervention | 3142 [3080, 3204] | 720 [720, 720] | 0.00 | 0.0 [0.0, 0.0] | 0 |
| BLIND01 | 0 | greedy | 2140 [1644, 2637] | 554 [448, 659] | 0.27 | 66.8 [57.4, 76.2] | 59 |
| BLIND01 | 0 | optimised | 1878 [1294, 2462] | 459 [338, 580] | 0.40 | 137.2 [102.5, 171.9] | 41 |
| BLIND01 | 18 | no_intervention | 2834 [2767, 2901] | 540 [540, 540] | 0.00 | 0.0 [0.0, 0.0] | 0 |
| BLIND01 | 18 | greedy | 2788 [2698, 2877] | 540 [540, 540] | 0.00 | 64.8 [63.1, 66.5] | 65 |
| BLIND01 | 18 | optimised | 2819 [2756, 2883] | 540 [540, 540] | 0.00 | 167.5 [163.9, 171.1] | 44 |
| BLIND02 | 0 | no_intervention | 2737 [2680, 2795] | 720 [720, 720] | 0.00 | 0.0 [0.0, 0.0] | 0 |
| BLIND02 | 0 | greedy | 2198 [1858, 2538] | 634 [551, 717] | 0.13 | 78.2 [70.1, 86.3] | 70 |
| BLIND02 | 0 | optimised | 2421 [2156, 2686] | 675 [612, 739] | 0.07 | 200.8 [182.5, 219.0] | 58 |
| BLIND02 | 18 | no_intervention | 2944 [2900, 2988] | 540 [540, 540] | 0.00 | 0.0 [0.0, 0.0] | 0 |
| BLIND02 | 18 | greedy | 2917 [2865, 2968] | 540 [540, 540] | 0.00 | 65.0 [63.4, 66.6] | 66 |
| BLIND02 | 18 | optimised | 2928 [2883, 2974] | 540 [540, 540] | 0.00 | 165.1 [161.3, 169.0] | 44 |

Paired differences in burned ha (same samples), mean [95% CI]; negative = less burned:

| scenario | dispatch step | greedy - no units | optimised - no units | optimised - greedy |
|---|---|---|---|---|
| BLIND01 | 0 | -1002 [-1471, -532] | -1264 [-1815, -713] | -263 [-733, +208] |
| BLIND01 | 18 | -46 [-104, +12] | -14 [-55, +26] | +32 [-16, +79] |
| BLIND02 | 0 | -539 [-849, -230] | -316 [-558, -75] | +223 [+12, +434] |
| BLIND02 | 18 | -27 [-67, +13] | -16 [-54, +23] | +12 [-22, +45] |

**Finding: time-to-dispatch matters more than dispatch strategy under uncertainty.** BLIND01: best policy saves 1264 ha [713, 1815] dispatched at step 0 vs 46 ha (CI includes 0) at step 18; BLIND02: best policy saves 539 ha [230, 849] dispatched at step 0 vs 27 ha (CI includes 0) at step 18.

**Optimised vs greedy:** optimised is not significantly better than greedy in any scenario/dispatch step. It is significantly WORSE in BLIND02 step 0: +223 ha [+12, +434], and it travels ~2-3x further. We do not claim an optimiser advantage on the Blackout scenarios.
<!-- BLACKOUT-CONTAIN:END -->
<!-- BLACKOUT-SANITY:BEGIN -->
### Blackout sanity checks (criteria fixed before running)

**Summary.** Wind response verified (forecast-only +90 deg rotation within tolerance) at CAL01 checkpoints [18, 30, 42, 54]. Checkpoint 66 is edge-limited: the fire covers most of the grid and touches the downwind edge, so front direction there is set by the remaining fuel, not the wind; treat 66 forecasts' direction as unverified. 30/60-min calibration ECE before: 0.013/0.022 (worst well-populated bin gap 0.138/0.146); after the stage-dependent calibrator + cap: 0.013/0.024 (worst well-populated bin gap 0.109/0.150). Misses are concentrated in sparse bins.

Original tests are reported unchanged (including FAILs); variants added after diagnosis are labelled as such and sit alongside, they do not replace them.

**Front vs wind (BLIND).** Original metric: bearing from the p_affected_now centroid to the p_new_affected_6 centroid; PASS if within 60 deg of downwind; WEAK if the centroid moves < 1 cell. Added variant (local): probability-weighted mean direction from each newly-affected cell's nearest currently-affected cell (insensitive to global fire geometry); WEAK if resultant < 0.1. Edge-limited = the affected area touches the grid edge the wind blows toward. x east, y north; bearings clockwise from north.

| scenario | cutoff | wind m/s | downwind | centroid front | shift cells | diff | ORIGINAL | edge-limited | local front | local diff | local |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BLIND01 | 18 | 8.1 | 257 | 251 | 0.55 | -5 | WEAK | no | 249 | -8 | WEAK |
| BLIND01 | 30 | 4.3 | 24 | 3 | 2.40 | -21 | PASS | no | 30 | +6 | PASS |
| BLIND01 | 42 | 8.2 | 58 | 58 | 4.08 | +0 | PASS | no | 58 | -0 | PASS |
| BLIND01 | 54 | 9.0 | 341 | 6 | 3.60 | +25 | PASS | no | 28 | +47 | PASS |
| BLIND01 | 66 | 7.0 | 333 | 144 | 3.90 | +171 | FAIL | yes | 121 | +148 | FAIL |
| BLIND02 | 18 | 7.2 | 261 | 298 | 0.55 | +37 | WEAK | no | 306 | +44 | WEAK |
| BLIND02 | 30 | 8.6 | 158 | 130 | 1.61 | -28 | PASS | no | 120 | -38 | PASS |
| BLIND02 | 42 | 9.1 | 157 | 159 | 3.59 | +2 | PASS | no | 138 | -19 | PASS |
| BLIND02 | 54 | 10.5 | 3 | 357 | 6.50 | -6 | PASS | no | 21 | +18 | PASS |
| BLIND02 | 66 | 7.5 | 351 | 62 | 14.94 | +71 | FAIL | yes | 62 | +71 | FAIL |

**+90 deg wind rotation (CAL01).** ORIGINAL = every weather packet +90 deg, filter re-run, centroid metric; must rotate +90 +/- 45 deg. Added diagnostics: forecast-only (posterior fixed, only the held forecast wind +90) and the local metric.

| cutoff | base front | ORIGINAL rotation | ORIGINAL | centroid forecast-only | local full | local forecast-only |
|---|---|---|---|---|---|---|
| 18 | 244 | +102 | PASS | +102 (PASS) | +126 (WEAK) | +133 (WEAK) |
| 30 | 323 | +54 | PASS | +72 (PASS) | +61 (PASS) | +80 (PASS) |
| 42 | 21 | +80 | PASS | +76 (PASS) | +71 (PASS) | +86 (PASS) |
| 54 | 187 | +137 | FAIL | +83 (PASS) | +138 (FAIL) | +107 (WEAK) |
| 66 | 110 | +91 | PASS | -13 (FAIL) | +129 (PASS) | -12 (FAIL) |

**Calibration of the 30/60-min targets** (CAL01 LOCO, burnable cells). PASS if every bin with n >= 50 has |mean predicted - observed| <= 0.1.

ORIGINAL calibrator (before), all 5 checkpoints - p_new_affected_3, checkpoints [18, 30, 42, 54, 66]: Brier 0.0405, log loss 0.1607, AUC 0.809, ECE 0.0129, worst gap (bins n >= 50) 0.138 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 13046 | 0.005 | 0.014 |
| 0.02-0.05 | 1775 | 0.044 | 0.062 |
| 0.05-0.10 | 2062 | 0.071 | 0.080 |
| 0.10-0.20 | 2107 | 0.143 | 0.132 |
| 0.20-0.30 | 355 | 0.228 | 0.366 |
| 0.30-0.40 | 35 | 0.350 | 0.171 |
| 0.40-0.50 | 70 | 0.472 | 0.357 |

ORIGINAL calibrator (before), all 5 checkpoints - p_new_affected_6, checkpoints [18, 30, 42, 54, 66]: Brier 0.0685, log loss 0.2512, AUC 0.823, ECE 0.0223, worst gap (bins n >= 50) 0.146 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 11516 | 0.005 | 0.023 |
| 0.02-0.05 | 1003 | 0.039 | 0.055 |
| 0.05-0.10 | 1622 | 0.067 | 0.092 |
| 0.10-0.20 | 2731 | 0.139 | 0.160 |
| 0.20-0.30 | 1537 | 0.248 | 0.217 |
| 0.30-0.40 | 633 | 0.336 | 0.363 |
| 0.40-0.50 | 222 | 0.440 | 0.586 |
| 0.50-0.70 | 172 | 0.588 | 0.558 |
| 0.70-1.00 | 14 | 0.980 | 0.214 |

ORIGINAL calibrator (before), interior 30/42/54 - p_new_affected_3, checkpoints [30, 42, 54]: Brier 0.0442, log loss 0.1815, AUC 0.748, ECE 0.0164, worst gap (bins n >= 50) 0.126 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 7956 | 0.006 | 0.021 |
| 0.02-0.05 | 683 | 0.037 | 0.061 |
| 0.05-0.10 | 1203 | 0.069 | 0.054 |
| 0.10-0.20 | 1558 | 0.143 | 0.142 |
| 0.20-0.30 | 172 | 0.228 | 0.355 |
| 0.30-0.40 | 28 | 0.343 | 0.107 |
| 0.40-0.50 | 70 | 0.472 | 0.357 |

ORIGINAL calibrator (before), interior 30/42/54 - p_new_affected_6, checkpoints [30, 42, 54]: Brier 0.0771, log loss 0.2968, AUC 0.764, ECE 0.0315, worst gap (bins n >= 50) 0.067 -> **PASS**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 6956 | 0.005 | 0.036 |
| 0.02-0.05 | 887 | 0.039 | 0.062 |
| 0.05-0.10 | 846 | 0.080 | 0.136 |
| 0.10-0.20 | 1224 | 0.160 | 0.123 |
| 0.20-0.30 | 1039 | 0.248 | 0.246 |
| 0.30-0.40 | 393 | 0.325 | 0.303 |
| 0.40-0.50 | 174 | 0.438 | 0.506 |
| 0.50-0.70 | 137 | 0.602 | 0.540 |
| 0.70-1.00 | 14 | 0.980 | 0.214 |

ORIGINAL calibrator (before), EDGE 18/66 (extrapolation) - p_new_affected_3, checkpoints [18, 66]: Brier 0.0348, log loss 0.1295, AUC 0.871, ECE 0.0135, worst gap (bins n >= 50) 0.149 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 5090 | 0.004 | 0.004 |
| 0.02-0.05 | 1092 | 0.048 | 0.062 |
| 0.05-0.10 | 859 | 0.074 | 0.116 |
| 0.10-0.20 | 549 | 0.144 | 0.104 |
| 0.20-0.30 | 183 | 0.228 | 0.377 |
| 0.30-0.40 | 7 | 0.378 | 0.429 |

ORIGINAL calibrator (before), EDGE 18/66 (extrapolation) - p_new_affected_6, checkpoints [18, 66]: Brier 0.0555, log loss 0.1829, AUC 0.893, ECE 0.0274, worst gap (bins n >= 50) 0.109 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 4560 | 0.003 | 0.002 |
| 0.02-0.05 | 116 | 0.033 | 0.000 |
| 0.05-0.10 | 776 | 0.052 | 0.044 |
| 0.10-0.20 | 1507 | 0.122 | 0.189 |
| 0.20-0.30 | 498 | 0.248 | 0.157 |
| 0.30-0.40 | 240 | 0.353 | 0.463 |
| 0.40-0.50 | 48 | 0.445 | 0.875 |
| 0.50-0.70 | 35 | 0.531 | 0.629 |

Original calibrator + LOCO top-tail cap, all 5 checkpoints - p_new_affected_3, checkpoints [18, 30, 42, 54, 66]: Brier 0.0405, log loss 0.1607, AUC 0.809, ECE 0.0128, worst gap (bins n >= 50) 0.137 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 13046 | 0.005 | 0.014 |
| 0.02-0.05 | 1775 | 0.044 | 0.062 |
| 0.05-0.10 | 2062 | 0.071 | 0.080 |
| 0.10-0.20 | 2107 | 0.143 | 0.132 |
| 0.20-0.30 | 360 | 0.224 | 0.361 |
| 0.30-0.40 | 30 | 0.355 | 0.200 |
| 0.40-0.50 | 70 | 0.474 | 0.357 |

Original calibrator + LOCO top-tail cap, all 5 checkpoints - p_new_affected_6, checkpoints [18, 30, 42, 54, 66]: Brier 0.0681, log loss 0.2473, AUC 0.823, ECE 0.0220, worst gap (bins n >= 50) 0.146 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 11516 | 0.005 | 0.023 |
| 0.02-0.05 | 1003 | 0.039 | 0.055 |
| 0.05-0.10 | 1622 | 0.067 | 0.092 |
| 0.10-0.20 | 2731 | 0.139 | 0.160 |
| 0.20-0.30 | 1537 | 0.248 | 0.217 |
| 0.30-0.40 | 633 | 0.336 | 0.363 |
| 0.40-0.50 | 222 | 0.440 | 0.586 |
| 0.50-0.70 | 186 | 0.582 | 0.532 |

Original calibrator + LOCO top-tail cap, interior 30/42/54 - p_new_affected_3, checkpoints [30, 42, 54]: Brier 0.0442, log loss 0.1814, AUC 0.748, ECE 0.0162, worst gap (bins n >= 50) 0.120 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 7956 | 0.006 | 0.021 |
| 0.02-0.05 | 683 | 0.037 | 0.061 |
| 0.05-0.10 | 1203 | 0.069 | 0.054 |
| 0.10-0.20 | 1558 | 0.143 | 0.142 |
| 0.20-0.30 | 177 | 0.224 | 0.345 |
| 0.30-0.40 | 23 | 0.347 | 0.130 |
| 0.40-0.50 | 70 | 0.474 | 0.357 |

Original calibrator + LOCO top-tail cap, interior 30/42/54 - p_new_affected_6, checkpoints [30, 42, 54]: Brier 0.0766, log loss 0.2902, AUC 0.764, ECE 0.0309, worst gap (bins n >= 50) 0.082 -> **PASS**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 6956 | 0.005 | 0.036 |
| 0.02-0.05 | 887 | 0.039 | 0.062 |
| 0.05-0.10 | 846 | 0.080 | 0.136 |
| 0.10-0.20 | 1224 | 0.160 | 0.123 |
| 0.20-0.30 | 1039 | 0.248 | 0.246 |
| 0.30-0.40 | 393 | 0.325 | 0.303 |
| 0.40-0.50 | 174 | 0.438 | 0.506 |
| 0.50-0.70 | 151 | 0.592 | 0.510 |

Original calibrator + LOCO top-tail cap, EDGE 18/66 (extrapolation) - p_new_affected_3, checkpoints [18, 66]: Brier 0.0349, log loss 0.1297, AUC 0.871, ECE 0.0136, worst gap (bins n >= 50) 0.153 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 5090 | 0.004 | 0.004 |
| 0.02-0.05 | 1092 | 0.048 | 0.062 |
| 0.05-0.10 | 859 | 0.074 | 0.116 |
| 0.10-0.20 | 549 | 0.144 | 0.104 |
| 0.20-0.30 | 183 | 0.224 | 0.377 |
| 0.30-0.40 | 7 | 0.378 | 0.429 |

Original calibrator + LOCO top-tail cap, EDGE 18/66 (extrapolation) - p_new_affected_6, checkpoints [18, 66]: Brier 0.0555, log loss 0.1829, AUC 0.893, ECE 0.0273, worst gap (bins n >= 50) 0.109 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 4560 | 0.003 | 0.002 |
| 0.02-0.05 | 116 | 0.033 | 0.000 |
| 0.05-0.10 | 776 | 0.052 | 0.044 |
| 0.10-0.20 | 1507 | 0.122 | 0.189 |
| 0.20-0.30 | 498 | 0.248 | 0.157 |
| 0.30-0.40 | 240 | 0.353 | 0.463 |
| 0.40-0.50 | 48 | 0.445 | 0.875 |
| 0.50-0.70 | 35 | 0.540 | 0.629 |

Stage-dependent calibrator + LOCO top-tail cap (after), all 5 checkpoints - p_new_affected_3, checkpoints [18, 30, 42, 54, 66]: Brier 0.0403, log loss 0.1680, AUC 0.785, ECE 0.0132, worst gap (bins n >= 50) 0.109 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 11973 | 0.003 | 0.016 |
| 0.02-0.05 | 2921 | 0.029 | 0.025 |
| 0.05-0.10 | 2397 | 0.076 | 0.086 |
| 0.10-0.20 | 1615 | 0.140 | 0.155 |
| 0.20-0.30 | 440 | 0.238 | 0.300 |
| 0.30-0.40 | 36 | 0.326 | 0.333 |
| 0.40-0.50 | 68 | 0.476 | 0.368 |

Stage-dependent calibrator + LOCO top-tail cap (after), all 5 checkpoints - p_new_affected_6, checkpoints [18, 30, 42, 54, 66]: Brier 0.0672, log loss 0.2585, AUC 0.803, ECE 0.0235, worst gap (bins n >= 50) 0.150 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 10320 | 0.003 | 0.026 |
| 0.02-0.05 | 2970 | 0.030 | 0.045 |
| 0.05-0.10 | 1647 | 0.077 | 0.068 |
| 0.10-0.20 | 2380 | 0.144 | 0.186 |
| 0.20-0.30 | 1094 | 0.246 | 0.239 |
| 0.30-0.40 | 545 | 0.342 | 0.350 |
| 0.40-0.50 | 353 | 0.451 | 0.516 |
| 0.50-0.70 | 141 | 0.559 | 0.709 |

Stage-dependent calibrator + LOCO top-tail cap (after), interior 30/42/54 - p_new_affected_3, checkpoints [30, 42, 54]: Brier 0.0442, log loss 0.1965, AUC 0.705, ECE 0.0185, worst gap (bins n >= 50) 0.109 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 8597 | 0.004 | 0.023 |
| 0.02-0.05 | 994 | 0.034 | 0.055 |
| 0.05-0.10 | 693 | 0.074 | 0.098 |
| 0.10-0.20 | 949 | 0.145 | 0.146 |
| 0.20-0.30 | 333 | 0.238 | 0.258 |
| 0.30-0.40 | 36 | 0.326 | 0.333 |
| 0.40-0.50 | 68 | 0.476 | 0.368 |

Stage-dependent calibrator + LOCO top-tail cap (after), interior 30/42/54 - p_new_affected_6, checkpoints [30, 42, 54]: Brier 0.0765, log loss 0.3138, AUC 0.732, ECE 0.0329, worst gap (bins n >= 50) 0.060 -> **PASS**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 7126 | 0.004 | 0.038 |
| 0.02-0.05 | 1342 | 0.033 | 0.093 |
| 0.05-0.10 | 827 | 0.069 | 0.093 |
| 0.10-0.20 | 863 | 0.148 | 0.169 |
| 0.20-0.30 | 754 | 0.245 | 0.243 |
| 0.30-0.40 | 392 | 0.344 | 0.319 |
| 0.40-0.50 | 279 | 0.453 | 0.477 |
| 0.50-0.70 | 87 | 0.575 | 0.598 |

Stage-dependent calibrator + LOCO top-tail cap (after), EDGE 18/66 (extrapolation) - p_new_affected_3, checkpoints [18, 66]: Brier 0.0343, log loss 0.1252, AUC 0.890, ECE 0.0115, worst gap (bins n >= 50) 0.194 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 3376 | 0.001 | 0.000 |
| 0.02-0.05 | 1927 | 0.027 | 0.009 |
| 0.05-0.10 | 1704 | 0.077 | 0.082 |
| 0.10-0.20 | 666 | 0.133 | 0.168 |
| 0.20-0.30 | 107 | 0.236 | 0.430 |

Stage-dependent calibrator + LOCO top-tail cap (after), EDGE 18/66 (extrapolation) - p_new_affected_6, checkpoints [18, 66]: Brier 0.0533, log loss 0.1756, AUC 0.911, ECE 0.0271, worst gap (bins n >= 50) 0.357 -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 3194 | 0.001 | 0.000 |
| 0.02-0.05 | 1628 | 0.028 | 0.006 |
| 0.05-0.10 | 820 | 0.084 | 0.043 |
| 0.10-0.20 | 1517 | 0.141 | 0.195 |
| 0.20-0.30 | 340 | 0.246 | 0.229 |
| 0.30-0.40 | 153 | 0.336 | 0.431 |
| 0.40-0.50 | 74 | 0.443 | 0.662 |
| 0.50-0.70 | 54 | 0.532 | 0.889 |
<!-- BLACKOUT-SANITY:END -->
<!-- BLACKOUT-V3:BEGIN -->
### Optimised-v3 (bounded attempt: tuned on CAL01 only, evaluated once on BLIND)

v3 = commitment with hysteresis, posterior-value targeting with a probability threshold, travel penalty, direct attack on flanks/head by default (fireline/blackout/policy_v3.py). Tuning grid on CAL01 (10 samples, dispatch 0 and 18): {'hysteresis': (0.1, 0.4), 'p_thr': (0.02, 0.1), 'travel_w': (0.25, 0.5, 1.0, 2.0, 4.0), 'fb_mult': (0.0, 0.5), 'excl_radius': (0, 1)}. Rule: min mean burned s.t. travel <= 1.2 x greedy (CAL01 only). CAL01 greedy 2375 ha / 70.1 km; selected {'hysteresis': 0.4, 'p_thr': 0.02, 'travel_w': 4.0, 'fb_mult': 0.0, 'excl_radius': 0} -> 2199 ha / 72.8 km. BLIND evaluated ONCE, n = 30, same samples/seeds as above.

| scenario | dispatch | burned ha: greedy | current optimised | v3 | travel km: greedy | current | v3 |
|---|---|---|---|---|---|---|---|
| BLIND01 | 0 | 2140 | 1878 | 2360 | 66.8 | 137.2 | 75.6 |
| BLIND01 | 18 | 2788 | 2819 | 2821 | 64.8 | 167.5 | 78.7 |
| BLIND02 | 0 | 2198 | 2421 | 2316 | 78.2 | 200.8 | 85.7 |
| BLIND02 | 18 | 2917 | 2928 | 2906 | 65.0 | 165.1 | 77.2 |

Paired differences in burned ha (negative = v3 burns less), mean [95% CI]:

| scenario | dispatch | v3 - greedy | v3 - current optimised | v3 - no units | v3 travel - greedy travel (km) |
|---|---|---|---|---|---|
| BLIND01 | 0 | +219 [-157, +596] | +482 [+77, +886] | -782 [-1209, -356] | +8.7 [+0.9, +16.5] |
| BLIND01 | 18 | +33 [-12, +77] | +1 [-49, +51] | -13 [-70, +44] | +13.9 [+10.3, +17.5] |
| BLIND02 | 0 | +118 [-112, +349] | -104 [-238, +29] | -421 [-666, -175] | +7.5 [+2.1, +13.0] |
| BLIND02 | 18 | -11 [-58, +36] | -23 [-66, +20] | -38 [-84, +7] | +12.2 [+9.2, +15.2] |

**Verdict:** **v3 is not better than greedy** (no row where it is significantly better without a significant loss elsewhere). The honest statement above stands: no optimiser advantage claimed on the Blackout; no further iteration on BLIND results.
<!-- BLACKOUT-V3:END -->
<!-- BLACKOUT-WIND:BEGIN -->
### Staleness-widened wind (last bounded attempt on step 54): REVERTED

Each particle carries its own wind, widened when the newest wind packet is old, with an optional large-shift hypothesis. CAL01 leave-one-checkpoint-out only. Keep rule, fixed before running: step 54's mean Brier improves and no other checkpoint worsens by more than 2%. Result: step 54 0.1597 -> 0.1596, step 66 0.0899 -> 0.0919 (+2.1%), so it was reverted (off by default). It had little to act on: the newest wind packet is never more than 2 steps old. Source: `python -m fireline.blackout.tune_wind`.

| target | cutoff | Brier before | Brier after | AUC before | AUC after |
|---|---|---|---|---|---|
| p_burning_now | 18 | 0.0142 | 0.0142 | 0.989 | 0.989 |
| p_burning_now | 30 | 0.0343 | 0.0343 | 0.960 | 0.960 |
| p_burning_now | 42 | 0.0611 | 0.0611 | 0.893 | 0.893 |
| p_burning_now | 54 | 0.0953 | 0.0953 | 0.627 | 0.627 |
| p_burning_now | 66 | 0.0855 | 0.0858 | 0.745 | 0.745 |
| p_affected_now | 18 | 0.0110 | 0.0110 | 0.997 | 0.997 |
| p_affected_now | 30 | 0.0288 | 0.0288 | 0.991 | 0.991 |
| p_affected_now | 42 | 0.0657 | 0.0657 | 0.969 | 0.969 |
| p_affected_now | 54 | 0.3835 | 0.3835 | 0.869 | 0.869 |
| p_affected_now | 66 | 0.1340 | 0.1419 | 0.921 | 0.919 |
| p_new_affected_3 | 18 | 0.0148 | 0.0148 | 0.982 | 0.982 |
| p_new_affected_3 | 30 | 0.0275 | 0.0275 | 0.925 | 0.925 |
| p_new_affected_3 | 42 | 0.0484 | 0.0485 | 0.870 | 0.868 |
| p_new_affected_3 | 54 | 0.0568 | 0.0565 | 0.533 | 0.547 |
| p_new_affected_3 | 66 | 0.0550 | 0.0548 | 0.773 | 0.785 |
| p_new_affected_6 | 18 | 0.0261 | 0.0261 | 0.984 | 0.984 |
| p_new_affected_6 | 30 | 0.0502 | 0.0502 | 0.917 | 0.917 |
| p_new_affected_6 | 42 | 0.0763 | 0.0763 | 0.872 | 0.873 |
| p_new_affected_6 | 54 | 0.1032 | 0.1031 | 0.557 | 0.545 |
| p_new_affected_6 | 66 | 0.0850 | 0.0853 | 0.813 | 0.809 |
<!-- BLACKOUT-WIND:END -->
<!-- BLACKOUT:END -->
