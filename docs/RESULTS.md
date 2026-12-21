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
| p_affected_now | filter_raw | 0.1446 | 0.6240 | 0.951 |
| p_affected_now | baseline_b_original_sim | 0.2680 | 2.0468 | 0.689 |
| p_affected_now | baseline_a_latest_reading | 0.3877 | 1.8273 | 0.640 |
| p_burning_now | filter_calibrated | 0.0581 | 0.2132 | 0.843 |
| p_burning_now | filter_raw | 0.0620 | 0.3113 | 0.845 |
| p_burning_now | baseline_b_original_sim | 0.1193 | 0.9462 | 0.479 |
| p_burning_now | baseline_a_latest_reading | 0.2896 | 1.3676 | 0.557 |
| p_new_affected_3 | filter_calibrated | 0.0405 | 0.1607 | 0.817 |
| p_new_affected_3 | filter_raw | 0.0410 | 0.2060 | 0.819 |
| p_new_affected_3 | baseline_a_latest_reading | 0.0445 | 0.2005 | 0.484 |
| p_new_affected_3 | baseline_b_original_sim | 0.0591 | 0.4734 | 0.474 |
| p_new_affected_6 | filter_calibrated | 0.0685 | 0.2512 | 0.829 |
| p_new_affected_6 | filter_raw | 0.0701 | 0.3210 | 0.831 |
| p_new_affected_6 | baseline_a_latest_reading | 0.0817 | 0.3370 | 0.484 |
| p_new_affected_6 | baseline_b_original_sim | 0.1151 | 0.9318 | 0.463 |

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

### Containment on BLIND scenarios (6 resources.csv units; posterior samples; mean [95% CI])

| scenario | cutoff | policy | burned ha | containment min | travel km |
|---|---|---|---|---|---|
| BLIND01 | 18 | no_intervention | 1244 [1182, 1306] | 360 | 0.0 |
| BLIND01 | 18 | greedy | 1220 [1159, 1282] | 360 | 44.1 |
| BLIND01 | 18 | optimised | 1230 [1168, 1291] | 360 | 96.8 |
| BLIND01 | 42 | no_intervention | 2475 [2392, 2558] | 360 | 0.0 |
| BLIND01 | 42 | greedy | 2448 [2363, 2532] | 359 | 43.3 |
| BLIND01 | 42 | optimised | 2456 [2373, 2539] | 360 | 95.8 |
| BLIND02 | 18 | no_intervention | 1216 [1166, 1267] | 360 | 0.0 |
| BLIND02 | 18 | greedy | 1189 [1137, 1240] | 360 | 44.0 |
| BLIND02 | 18 | optimised | 1192 [1141, 1243] | 360 | 99.7 |
| BLIND02 | 42 | no_intervention | 2862 [2822, 2901] | 360 | 0.0 |
| BLIND02 | 42 | greedy | 2848 [2810, 2887] | 360 | 32.8 |
| BLIND02 | 42 | optimised | 2847 [2806, 2888] | 360 | 87.5 |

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

Run: `python -m fireline.blackout --raw data/raw_twist` (11.9 min, offline).
<!-- BLACKOUT-SANITY:BEGIN -->
### Blackout sanity checks (criteria fixed before running)

Front vs wind (BLIND): bearing from the p_affected_now centroid to the p_new_affected_6 centroid vs the downwind bearing of the wind available at the cutoff; PASS if within 60 deg; WEAK if the front moves < 1 cell. x east, y north; bearings clockwise from north.

| scenario | cutoff | wind m/s | downwind deg | front deg | shift cells | diff deg | result |
|---|---|---|---|---|---|---|---|
| BLIND01 | 18 | 8.1 | 257 | 251 | 0.54 | -5 | WEAK |
| BLIND01 | 30 | 4.3 | 24 | 3 | 2.41 | -21 | PASS |
| BLIND01 | 42 | 8.2 | 58 | 58 | 4.07 | +0 | PASS |
| BLIND01 | 54 | 9.0 | 341 | 6 | 3.64 | +25 | PASS |
| BLIND01 | 66 | 7.0 | 333 | 144 | 3.90 | +172 | FAIL |
| BLIND02 | 18 | 7.2 | 261 | 299 | 0.55 | +37 | WEAK |
| BLIND02 | 30 | 8.6 | 158 | 129 | 1.60 | -29 | PASS |
| BLIND02 | 42 | 9.1 | 157 | 158 | 3.65 | +2 | PASS |
| BLIND02 | 54 | 10.5 | 3 | 357 | 6.53 | -6 | PASS |
| BLIND02 | 66 | 7.5 | 351 | 62 | 14.94 | +71 | FAIL |

+90 deg wind rotation (CAL01): every weather packet's direction +90 deg; the forecast front must rotate +90 +/- 45 deg.

| cutoff | front deg | rotated front deg | rotation deg | shift cells | result |
|---|---|---|---|---|---|
| 18 | 244 | 346 | +102 | 2.05 / 2.31 | PASS |
| 30 | 323 | 17 | +54 | 5.22 / 3.08 | PASS |
| 42 | 21 | 101 | +80 | 7.15 / 5.18 | PASS |
| 54 | 187 | 324 | +137 | 9.02 / 5.83 | FAIL |
| 66 | 110 | 201 | +91 | 21.74 / 15.52 | PASS |

Calibration p_new_affected_3 (CAL01 LOCO, burnable cells, 5 checkpoints pooled): ECE 0.0129, worst gap in bins with n >= 50 = 0.138 (PASS if <= 0.1) -> **FAIL**

| bin | n | mean predicted | observed |
|---|---|---|---|
| 0.00-0.02 | 13046 | 0.005 | 0.014 |
| 0.02-0.05 | 1775 | 0.044 | 0.062 |
| 0.05-0.10 | 2062 | 0.071 | 0.080 |
| 0.10-0.20 | 2107 | 0.143 | 0.132 |
| 0.20-0.30 | 355 | 0.228 | 0.366 |
| 0.30-0.40 | 35 | 0.350 | 0.171 |
| 0.40-0.50 | 70 | 0.472 | 0.357 |

Calibration p_new_affected_6 (CAL01 LOCO, burnable cells, 5 checkpoints pooled): ECE 0.0223, worst gap in bins with n >= 50 = 0.146 (PASS if <= 0.1) -> **FAIL**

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
<!-- BLACKOUT-SANITY:END -->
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
<!-- BLACKOUT-CONTAIN:END -->
<!-- BLACKOUT:END -->
