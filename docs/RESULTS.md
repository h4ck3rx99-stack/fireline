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
